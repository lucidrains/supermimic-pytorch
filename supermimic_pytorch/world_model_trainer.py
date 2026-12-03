from __future__ import annotations
from contextlib import nullcontext
from typing import Callable

import torch
from torch import Tensor, is_tensor
from torch.nn import Module
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import CosineAnnealingLR, LRScheduler
from torch.utils._pytree import tree_leaves

from torch_einops_utils import tree_map_tensor
from torch_einops_utils.shape import size

from supermimic_pytorch.supermimic import State, default, exists

# constants

DEFAULT_BUFFER_FIELDS = ('state', 'action', 'next_state')

BUFFER_FIELD_MAP = (
    ('terminal',       'next_terminals'),
    ('contacts',       'next_contacts'),
    ('step_context',   'step_context'),
    ('contact_mask',   'contact_mask'),
    ('episode_starts', 'episode_starts')
)

# helpers

def separate_weight_decayable_params(params):
    """Exclude biases, norm gammas/scales, and other 1d parameters from weight decay."""
    wd_params, no_wd_params = [], []

    for param in params:
        if not param.requires_grad:
            continue

        param_list = no_wd_params if param.ndim < 2 else wd_params
        param_list.append(param)

    return wd_params, no_wd_params

def first_ndim(tree) -> int:
    return next(t for t in tree_leaves(tree) if is_tensor(t)).ndim

def unpack_buffer_batch(batch, reward_scale: Tensor | float | None = None):
    state0 = tree_map_tensor(lambda t: t[:, 0], batch.state)
    kw = {dst: getattr(batch, src) for src, dst in BUFFER_FIELD_MAP if hasattr(batch, src)}

    if hasattr(batch, 'sim_context'):
        sc = batch.sim_context
        kw['sim_context'] = sc[:, 0] if sc.ndim >= 3 else sc

    if hasattr(batch, 'reward'):
        kw['next_rewards'] = batch.reward / reward_scale if exists(reward_scale) else batch.reward

    return state0, batch.action, batch.next_state, kw

# world model trainer

class WorldModelTrainer(Module):
    def __init__(
        self,
        world_model: Module,
        *,
        lr: float = 3e-4,
        weight_decay: float = 1e-2,
        betas: tuple[float, float] = (0.9, 0.999),
        max_grad_norm: float | None = 1.,
        lr_end: float | None = None,
        total_steps: int | None = None,
        normalize_loss_by_horizon: bool = True,
        update_ema: bool = True,
        adam_kwargs: dict = dict(),
        optimizer: Optimizer | None = None,
        scheduler: LRScheduler | None = None,
        accelerator = None
    ):
        super().__init__()
        assert weight_decay >= 0., '`weight_decay` must be non-negative'
        assert not exists(max_grad_norm) or max_grad_norm > 0., '`max_grad_norm` must be positive'

        self.world_model = world_model
        self.max_grad_norm = max_grad_norm
        self.normalize_loss_by_horizon = normalize_loss_by_horizon
        self.update_ema = update_ema
        self.accelerator = accelerator
        self.steps = 0

        # optimizer (AdamW, decaying only >=2d weights and excluding biases & norm gammas)

        prepare_optimizer = not exists(optimizer)

        if not exists(optimizer):
            wd_params, no_wd_params = separate_weight_decayable_params(world_model.parameters())

            param_groups = [
                dict(params = params, weight_decay = wd)
                for params, wd in ((wd_params, weight_decay), (no_wd_params, 0.))
                if params
            ]

            assert len(param_groups) > 0, '`world_model` has no trainable parameters'

            optimizer = AdamW(param_groups, lr = lr, betas = betas, **adam_kwargs)

        # optional cosine lr schedule (built on unwrapped optimizer before accelerate.prepare)

        if exists(scheduler):
            assert not exists(lr_end) and not exists(total_steps), 'pass either `scheduler` or `total_steps`/`lr_end`, not both'
            self.scheduler = scheduler
            self._clamp_scheduler_steps = None
        elif exists(total_steps):
            assert total_steps >= 0, '`total_steps` must be non-negative'
            t_max = max(1, total_steps)
            self.scheduler = CosineAnnealingLR(optimizer, T_max = t_max, eta_min = default(lr_end, lr * 0.1))
            self._clamp_scheduler_steps = t_max
        else:
            assert not exists(lr_end), '`total_steps` must be provided when `lr_end` is set'
            self.scheduler = None
            self._clamp_scheduler_steps = None

        self.optimizer = accelerator.prepare(optimizer) if (exists(accelerator) and prepare_optimizer) else optimizer

    @property
    def params(self) -> list[Tensor]:
        return [p for group in self.optimizer.param_groups for p in group['params']]

    @property
    def lr(self) -> float:
        return float(self.optimizer.param_groups[0]['lr'])

    @property
    def device(self) -> torch.device:
        return self.accelerator.device if exists(self.accelerator) else next(self.world_model.parameters()).device

    def step_loss(self, loss: Tensor):
        acc, params = self.accelerator, self.params
        self.optimizer.zero_grad(set_to_none = True)

        if exists(acc):
            acc.backward(loss)

            if acc.num_processes > 1:
                with torch.no_grad():
                    for p in params:
                        if exists(p.grad):
                            p.grad.copy_(acc.reduce(p.grad, reduction = 'mean'))
        else:
            loss.backward()

        if exists(self.max_grad_norm):
            clip_fn = acc.clip_grad_norm_ if exists(acc) else clip_grad_norm_
            clip_fn(params, self.max_grad_norm)

        self.optimizer.step()

        if exists(acc) and acc.optimizer_step_was_skipped:
            return

        self.steps += 1

        if exists(self.scheduler) and (not exists(self._clamp_scheduler_steps) or self.steps <= self._clamp_scheduler_steps):
            self.scheduler.step()

        if self.update_ema and hasattr(self.world_model, 'update_ema'):
            self.world_model.update_ema()

    def forward(
        self,
        state: State,
        actions: Tensor,
        next_states: State,
        sim_context: Tensor | None = None,
        next_terminals: Tensor | None = None,
        next_rewards: Tensor | None = None,
        next_contacts: Tensor | None = None,
        *,
        return_outputs: bool = False,
        **rollout_kwargs
    ):
        world_model = self.world_model
        world_model.train()

        state_ndim, next_ndim = first_ndim(state), first_ndim(next_states)
        assert next_ndim in (state_ndim, state_ndim + 1), f'expected `next_states` ndim {state_ndim} or {state_ndim + 1}, got {next_ndim}'
        is_rollout = next_ndim == state_ndim + 1

        autocast_ctx = self.accelerator.autocast() if exists(self.accelerator) else nullcontext()

        with autocast_ctx:
            if is_rollout:
                out = world_model.rollout(
                    state, actions, next_states,
                    sim_context = sim_context,
                    next_terminals = next_terminals,
                    next_rewards = next_rewards,
                    next_contacts = next_contacts,
                    **rollout_kwargs
                )
            else:
                out = world_model(
                    state, actions, sim_context, next_states,
                    next_terminals, next_rewards, next_contacts,
                    **rollout_kwargs
                )

            loss = out[0]

            if is_rollout and self.normalize_loss_by_horizon:
                loss = loss / size(actions, 'b [t] ...')

        self.step_loss(loss)

        loss_detached = loss.detach()
        return (loss_detached, *out[1:]) if return_outputs else loss_detached

    def fit(
        self,
        buffer_or_fn: Callable | object,
        num_updates: int,
        *,
        batch_size: int | None = None,
        horizon: int | None = None,
        fields: tuple[str, ...] | None = None,
        reward_scale: Tensor | float | None = None,
        sample_kwargs: dict = dict(),
        device = None,
        **rollout_kwargs
    ) -> float:
        if num_updates <= 0:
            return 0.

        is_callable = callable(buffer_or_fn)

        if not is_callable:
            assert exists(batch_size) and exists(horizon), '`batch_size` and `horizon` required when fitting from a replay buffer'
            sample_fields = default(fields, DEFAULT_BUFFER_FIELDS)
            target_device = default(device, self.device)

        last_loss = 0.

        for _ in range(num_updates):
            if is_callable:
                batch = buffer_or_fn()
                loss = self(**batch, **rollout_kwargs) if isinstance(batch, dict) else self(*batch, **rollout_kwargs)
            else:
                batch = buffer_or_fn.sample(
                    batch_size,
                    horizon = horizon,
                    to_named_tuple = sample_fields,
                    device = target_device,
                    **sample_kwargs
                )
                state0, actions, next_states, kw = unpack_buffer_batch(batch, reward_scale = reward_scale)
                loss = self(state0, actions, next_states, **{**kw, **rollout_kwargs})

            last_loss = float(loss.item())

        return last_loss
