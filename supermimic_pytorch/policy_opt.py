from __future__ import annotations
from collections import namedtuple
from collections.abc import Sequence
from contextlib import ExitStack, nullcontext
import copy
from math import log
from typing import Callable, Literal

import torch
import torch.nn.functional as F
from torch import Tensor, as_tensor, is_tensor, stack
from torch.distributions import Normal, kl_divergence
from torch.nn import Module, Parameter
from torch.nn.utils import clip_grad_norm_, clip_grad_value_
from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import CosineAnnealingLR, LRScheduler
from torch.utils._pytree import tree_leaves, tree_map

from einops import rearrange, repeat
from discrete_continuous_embed_readout import MultiCategorical
from torch_einops_utils import frozen, masked_mean, pad_left_at_dim, temp_eval, tree_map_detach, tree_map_tensor
from x_ppo import GAE, calc_gae, hpo_actor_loss, ppo_actor_loss, spo_actor_loss

from supermimic_pytorch.supermimic import (
    BaseActor,
    Critic,
    State,
    SuperMimic,
    compact,
    default,
    exists
)
from supermimic_pytorch.world_model_trainer import WorldModelTrainer, separate_weight_decayable_params, unpack_buffer_batch
from supermimic_pytorch.popart import get_popart

# types & constants

PolicyOptMethod = Literal['hpo', 'ppo', 'spo']

ACTOR_LOSS_FNS = dict(
    hpo = hpo_actor_loss,
    ppo = ppo_actor_loss,
    spo = spo_actor_loss
)

PolicyCache = namedtuple(
    'PolicyCache',
    ('obs_cache', 'action_cache', 'actor_hidden', 'wm_embed_cache'),
    defaults = (None, None, None, None)
)
PolicyAction = namedtuple(
    'PolicyAction',
    ('action', 'env_action', 'log_prob', 'dist', 'value', 'cache'),
    defaults = (None, None)
)
PreparedInputs = namedtuple('PreparedInputs', ('obs', 'past_actions', 'actor_goals'))
PolicyRollout = namedtuple(
    'PolicyRollout',
    (
        'states', 'actions', 'env_actions', 'old_log_probs', 'old_values',
        'rewards', 'returns', 'advantages', 'episode_starts', 'start_cache',
        'next_states', 'terminated', 'contacts', 'wm_embeds', 'truncated'
    ),
    defaults = (None, None, None, None, None)
)
PolicyOptLosses = namedtuple('PolicyOptLosses', ('total', 'actor', 'critic', 'entropy'))
PolicyOptStats = namedtuple(
    'PolicyOptStats',
    (
        'actor_loss', 'critic_loss', 'entropy', 'critic_ev', 'action_std',
        'max_abs_log_ratio', 'mean_reward', 'wm_loss',
        'bptt_loss', 'bptt_cos', 'bptt_proj_frac'
    ),
    defaults = (0., 0., 0., 0.)
)

# helpers

def first_tensor(tree) -> Tensor:
    return next(t for t in tree_leaves(tree) if is_tensor(t))

def explained_variance(preds: Tensor, targets: Tensor) -> float:
    var_y = targets.var(unbiased = False).item()
    return 0. if var_y < 1e-8 else float(1. - (targets - preds).var(unbiased = False).item() / var_y)

def to_device_tree(tree, device, dtype = torch.float32, *, copy: bool = False):
    def convert(x):
        if is_tensor(x):
            return x.to(device = device, dtype = dtype if x.is_floating_point() else x.dtype, copy = copy)
        return (torch.tensor if copy else as_tensor)(x, device = device, dtype = dtype)

    return tree_map(convert, tree)

def unpack_env_step(step_out):
    if len(step_out) == 3:
        next_state, reward, done = step_out
        return next_state, reward, done, None, None
    if len(step_out) == 4:
        next_state, reward, terminated, truncated = step_out
        return next_state, reward, terminated, truncated, None
    assert len(step_out) == 5, f'step_env must return 3, 4, or 5 elements, got {len(step_out)}'
    return step_out

def unpack_history_cache(cache):
    frames = cache.inverse(cache.frames) if exists(cache.inverse) else cache.frames
    return frames, cache.valid

def optimizer_params(opt: Optimizer) -> list[Tensor]:
    return [p for group in opt.param_groups for p in group['params']]

def make_adamw(params, lr: float, weight_decay: float, betas: tuple[float, float] = (0.9, 0.999)) -> AdamW:
    wd_params, no_wd_params = separate_weight_decayable_params(params)

    param_groups = [
        dict(params = group, weight_decay = wd)
        for group, wd in ((wd_params, weight_decay), (no_wd_params, 0.))
        if group
    ]

    return AdamW(param_groups, lr = lr, betas = betas)

def iter_minibatches(num_samples: int, batch_size: int, epochs: int, device):
    for _ in range(epochs):
        perm = torch.randperm(num_samples, device = device)
        for start in range(0, num_samples, batch_size):
            yield perm[start:start + batch_size]

def slice_tree(tree, indices):
    return tree_map_tensor(lambda t: t[indices], tree)

def flatten_bt(tree):
    return tree_map_tensor(lambda t: rearrange(t, 'b t ... -> (b t) ...'), tree)

def stack_tree_seq(seq):
    return tree_map(lambda *xs: stack(xs, dim = 1) if exists(xs[0]) else None, *seq)

def slice_step(tree, step: int, step_ndim: int):
    return tree_map_tensor(lambda t: t[:, step] if t.ndim == step_ndim + 1 else t, tree)

def pack_seq(tree, seq_len: int, step_ndim: int):
    def _pack(t: Tensor):
        if t.ndim == step_ndim:
            t = repeat(t, 'b ... -> b t ...', t = seq_len)
        return rearrange(t, 'b t ... -> (b t) ...')

    return tree_map_tensor(_pack, tree)

def discrete_mode(dist: MultiCategorical) -> Tensor:
    logits = dist.logits
    if isinstance(logits, tuple):
        return stack([logit.argmax(dim = -1) for logit in logits], dim = -1)
    return logits.argmax(dim = -1)

def dist_kl(cur_dist, ref_dist) -> Tensor:
    if isinstance(cur_dist, MultiCategorical):
        return cur_dist.kl_div(MultiCategorical(tree_map_detach(ref_dist.logits)))

    if isinstance(ref_dist, Normal):
        ref_dist = Normal(ref_dist.loc.detach(), ref_dist.scale.detach())

    return kl_divergence(cur_dist, ref_dist)

def cat_trees(*trees, dim: int = 0):
    return tree_map(lambda *xs: torch.cat(xs, dim = dim) if exists(xs[0]) else None, *trees)

def unpack_wm_batch(batch):
    if isinstance(batch, dict):
        kw = dict(batch)
        return kw.pop('state'), kw.pop('actions'), kw.pop('next_states'), kw

    if hasattr(batch, 'state') and hasattr(batch, 'action') and hasattr(batch, 'next_state'):
        return unpack_buffer_batch(batch)

    assert isinstance(batch, (tuple, list)) and len(batch) in (3, 4), 'world_model_replay_fn must return a buffer batch, dict, or (state, actions, next_states[, kwargs])'
    state, actions, next_states = batch[:3]
    kw = dict(batch[3]) if len(batch) == 4 and exists(batch[3]) else dict()
    return state, actions, next_states, kw

def valid_rollout_windows(episode_starts: Tensor, horizon: int) -> Tensor:
    if horizon <= 1:
        b, t = episode_starts.shape
        return torch.cartesian_prod(
            torch.arange(b, device = episode_starts.device),
            torch.arange(t, device = episode_starts.device)
        )

    crosses = episode_starts[:, 1:].unfold(1, horizon - 1, 1).any(dim = -1)
    return (~crosses).nonzero(as_tuple = False)

def gather_windows(tree, b_idx: Tensor, t_idx: Tensor, horizon: int):
    offsets = torch.arange(horizon, device = t_idx.device)
    t_grid = rearrange(t_idx, 'n -> n 1') + offsets
    b_grid = rearrange(b_idx, 'n -> n 1').expand_as(t_grid)
    return tree_map_tensor(lambda x: x[b_grid, t_grid], tree)

def project_conflicting_grads(
    params: Sequence[Parameter],
    ref_step: Sequence[Tensor],
    *,
    eps: float = 1e-12
) -> tuple[float, bool]:
    """
    PCGrad conflict projection of descent gradients (-g) against a reference
    parameter-update step (+ref_step). When <-g, ref_step> < 0 (i.e. <g, ref_step> > 0),
    projects out the conflicting component of g along ref_step.
    """
    pairs = [(p.grad, d) for p, d in zip(params, ref_step) if exists(p.grad)]
    if not pairs:
        return 0., False

    ref_sq = sum(d.square().sum().item() for _, d in pairs)
    if ref_sq <= eps:
        return 0., False

    dot = sum((g * d).sum().item() for g, d in pairs)
    g_sq = sum(g.square().sum().item() for g, _ in pairs)
    cos_align = -dot / ((g_sq * ref_sq) ** 0.5 + eps)

    if dot <= 0.:
        return cos_align, False

    scale = dot / (ref_sq + eps)
    for g, d in pairs:
        g.sub_(d, alpha = scale)

    return cos_align, True

def unpack_bptt_seed(batch, *, obs_window: int = 1, action_window: int = 0) -> tuple[State, dict]:
    if isinstance(batch, dict):
        kw = dict(batch)
        return kw.pop('state'), kw

    if hasattr(batch, 'state'):
        states = batch.state
        actions = getattr(batch, 'action', None)
        leaf = first_tensor(states)

        if leaf.ndim == 3:
            s0 = tree_map_tensor(lambda x: x[:, -1], states)
            kw = dict()
            if obs_window > 1 and leaf.shape[1] >= obs_window:
                kw['past_obs'] = tree_map_tensor(lambda x: x[:, -obs_window:-1], states)
            if action_window > 0 and exists(actions) and actions.ndim >= 2 and actions.shape[1] >= action_window + 1:
                kw['past_actions'] = actions[:, -(action_window + 1):-1]
            return s0, kw

        return states, dict()

    return batch, dict()

# policy optimizer (x-ppo, HPO by default, unclipped critic)

class PolicyOptimizer(Module):
    def __init__(
        self,
        supermimic: SuperMimic,
        *,
        method: PolicyOptMethod = 'hpo',
        critic: Module | None = None,
        lr: float = 1e-4,
        lr_end: float | None = None,
        total_steps: int | None = None,
        critic_lr: float = 3e-4,
        weight_decay: float = 1e-5,
        max_grad_norm: float | None = 0.5,
        init_action_std: float = 0.1,
        min_action_std: float = 1e-2,
        max_action_std: float = 1.,
        learnable_action_std: bool = True,
        action_clip: tuple[float, float] | None = None,
        eps_clip: float | tuple[float, float] = 0.2,
        target_scale: float | tuple[float, float] = 1.25,
        per_action_dim: bool = False,
        normalize_advantages: bool = True,
        entropy_weight: float = 1e-3,
        value_weight: float = 0.5,
        gamma: float | None = None,
        lam: float = 0.95,
        finite_time_gae: bool = True,
        epochs: int = 5,
        minibatch_size: int = 256,
        actor_optimizer: Optimizer | None = None,
        critic_optimizer: Optimizer | None = None,
        scheduler: LRScheduler | None = None,
        world_model_trainer: WorldModelTrainer | bool | None = None,
        world_model_horizon: int = 16,
        world_model_updates: int = 4,
        world_model_batch_size: int | None = None,
        world_model_replay_fn: Callable[[int, int], object] | None = None,
        world_model_replay_ratio: float = 0.5,
        bptt_updates: int = 0,
        bptt_horizon: int = 8,
        bptt_batch_size: int | None = None,
        bptt_lr: float | None = None,
        bptt_lr_end: float | None = None,
        bptt_betas: tuple[float, float] = (0.9, 0.95),
        bptt_kl_weight: float = 0.25,
        bptt_pcgrad: bool = True,
        bptt_grad_clip_norm: float | None = 1.,
        bptt_grad_clip_value: float | None = 0.1,
        bptt_warmup_steps: int = 0,
        bptt_stop_step: int | None = None,
        bptt_seed_fn: Callable[[int], object] | None = None,
        bptt_optimizer: Optimizer | None = None,
        bptt_actor_loss_kwargs: dict = dict(),
        on_rollout: Callable[[PolicyRollout], None] | None = None,
        sync_ema_critic: bool = True,
        actor_loss_kwargs: dict = dict()
    ):
        super().__init__()
        assert method in ACTOR_LOSS_FNS, f'unknown policy optimization method {method!r}'
        assert weight_decay >= 0., '`weight_decay` must be non-negative'
        assert not exists(max_grad_norm) or max_grad_norm > 0., '`max_grad_norm` must be positive'
        assert 0. < min_action_std <= init_action_std <= max_action_std
        assert epochs >= 1 and minibatch_size >= 1
        assert world_model_horizon >= 1 and world_model_updates >= 0
        assert not exists(world_model_batch_size) or world_model_batch_size >= 1
        assert 0. <= world_model_replay_ratio <= 1., '`world_model_replay_ratio` must be in [0, 1]'
        assert bptt_updates >= 0 and bptt_horizon >= 1 and bptt_warmup_steps >= 0
        assert not exists(bptt_stop_step) or bptt_stop_step >= bptt_warmup_steps
        assert not exists(bptt_batch_size) or bptt_batch_size >= 1
        assert bptt_kl_weight >= 0.

        self.supermimic = supermimic
        self.critic = default(critic, supermimic.critic)
        self.method = method

        self.max_grad_norm = max_grad_norm
        self.min_action_log_std = log(min_action_std)
        self.max_action_log_std = log(max_action_std)
        self.action_clip = action_clip

        self.eps_clip = eps_clip
        self.target_scale = target_scale
        self.per_action_dim = per_action_dim
        self.normalize_advantages = normalize_advantages
        self.entropy_weight = entropy_weight
        self.value_weight = value_weight
        self.gamma = default(gamma, supermimic.discount_factor)
        self.lam = lam
        self.finite_time_gae = finite_time_gae
        self.epochs = epochs
        self.minibatch_size = minibatch_size
        if world_model_trainer is True:
            world_model_trainer = WorldModelTrainer(supermimic.world_model)
        self.world_model_trainer = world_model_trainer or None
        self.world_model_horizon = world_model_horizon
        self.world_model_updates = world_model_updates
        self.world_model_batch_size = default(world_model_batch_size, minibatch_size)
        self.world_model_replay_fn = world_model_replay_fn
        self.world_model_replay_ratio = float(world_model_replay_ratio)
        self.bptt_updates = int(bptt_updates)
        self.bptt_horizon = int(bptt_horizon)
        self.bptt_batch_size = default(bptt_batch_size, minibatch_size)
        self.bptt_kl_weight = float(bptt_kl_weight)
        self.bptt_pcgrad = bool(bptt_pcgrad)
        self.bptt_grad_clip_norm = bptt_grad_clip_norm
        self.bptt_grad_clip_value = bptt_grad_clip_value
        self.bptt_warmup_steps = int(bptt_warmup_steps)
        self.bptt_stop_step = int(bptt_stop_step) if exists(bptt_stop_step) else None
        self.bptt_seed_fn = bptt_seed_fn
        self.bptt_actor_loss_kwargs = dict(bptt_actor_loss_kwargs)
        self._bptt_ref_actor: Module | None = None
        self.on_rollout = on_rollout
        self.sync_ema_critic = sync_ema_critic
        self.actor_loss_kwargs = dict(actor_loss_kwargs)

        # continuous exploration std (discrete actions use MultiCategorical directly)

        if not supermimic.has_discrete_actions:
            init_log_std = torch.full((supermimic.dim_action,), log(init_action_std), device = self.device)
            if learnable_action_std:
                self.action_log_std = Parameter(init_log_std)
            else:
                self.register_buffer('action_log_std', init_log_std)
        else:
            self.action_log_std = None

        # optimizers & optional cosine schedule

        self.actor_optimizer = actor_optimizer if exists(actor_optimizer) else make_adamw(self.policy_parameters(), lr, weight_decay)
        self.critic_optimizer = critic_optimizer if (exists(critic_optimizer) or not exists(self.critic)) else make_adamw(self.critic.parameters(), critic_lr, weight_decay)
        self._init_scheduler(scheduler = scheduler, total_steps = total_steps, lr_end = lr_end)

        bptt_lr_init = default(bptt_lr, lr)
        self.bptt_betas = bptt_betas
        self.bptt_optimizer = (
            bptt_optimizer
            if exists(bptt_optimizer) else
            (make_adamw(self.bptt_parameters(), bptt_lr_init, weight_decay, betas = bptt_betas) if self.bptt_updates > 0 else None)
        )
        self._init_bptt_scheduler(total_steps = total_steps, lr_end = default(bptt_lr_end, lr_end))

        # streaming rollout state

        self.steps = 0
        self.cache: PolicyCache | None = None
        self._prev_actions: Tensor | None = None

    @property
    def device(self) -> torch.device:
        param = next(self.supermimic.actor.parameters(), None)
        return param.device if exists(param) else torch.device('cpu')

    @property
    def has_action_dim(self) -> bool:
        sm = self.supermimic
        return not sm.has_discrete_actions or len(sm.num_discrete_actions) > 1

    @property
    def critic_normalizer(self):
        return self.critic.state_normalizer if isinstance(self.critic, Critic) else None

    @property
    def trained_modules(self) -> tuple[Module, ...]:
        return compact(self.supermimic.actor, self.supermimic.world_model_embed_encoder, self.critic)

    @property
    def lr(self) -> float:
        return float(self.actor_optimizer.param_groups[0]['lr'])

    @property
    def action_std(self) -> Tensor | None:
        if not exists(self.action_log_std):
            return None
        return self.action_log_std.clamp(self.min_action_log_std, self.max_action_log_std).exp()

    @property
    def mean_action_std(self) -> float:
        return self.action_std.detach().mean().item() if exists(self.action_std) else 0.

    def set_action_std(self, std: float | Tensor):
        assert exists(self.action_log_std), '`set_action_std` is only valid for continuous actions'

        with torch.no_grad():
            log_std = as_tensor(std, device = self.action_log_std.device, dtype = self.action_log_std.dtype).log()
            self.action_log_std.copy_(log_std.clamp(self.min_action_log_std, self.max_action_log_std).expand_as(self.action_log_std))

        return self

    def _init_scheduler(
        self,
        *,
        scheduler: LRScheduler | None = None,
        total_steps: int | None = None,
        lr_end: float | None = None
    ):
        if exists(scheduler):
            assert not exists(lr_end) and not exists(total_steps), 'pass either `scheduler` or `total_steps`/`lr_end`, not both'
            self.scheduler, self._clamp_steps = scheduler, None
        elif exists(total_steps):
            assert total_steps >= 0, '`total_steps` must be non-negative'
            t_max = max(1, total_steps)
            self.scheduler = CosineAnnealingLR(self.actor_optimizer, T_max = t_max, eta_min = default(lr_end, self.lr * 0.1))
            self._clamp_steps = t_max
        else:
            assert not exists(lr_end), '`total_steps` must be provided when `lr_end` is set'
            self.scheduler, self._clamp_steps = None, None

    def _init_bptt_scheduler(
        self,
        *,
        total_steps: int | None = None,
        lr_end: float | None = None
    ):
        if exists(self.bptt_optimizer) and exists(total_steps):
            lr_init = self.bptt_optimizer.param_groups[0]['lr']
            bptt_end = min(total_steps, self.bptt_stop_step) if exists(self.bptt_stop_step) else total_steps
            t_max = max(1, bptt_end - self.bptt_warmup_steps)
            self.bptt_scheduler = CosineAnnealingLR(
                self.bptt_optimizer,
                T_max = t_max,
                eta_min = default(lr_end, lr_init * 0.1)
            )
        else:
            self.bptt_scheduler = None

    def sync_target_critic(self):
        if self.critic is self.supermimic.critic:
            self.supermimic.sync_ema_critic()
        return self

    def enter_phase(
        self,
        *,
        lr: float | None = None,
        lr_end: float | None = None,
        total_steps: int | None = None,
        action_std: float | Tensor | None = None,
        reset_actor_optimizer: bool = True,
        reset_critic_optimizer: bool = False
    ):
        self.reset()

        if reset_actor_optimizer:
            self.actor_optimizer.state.clear()
            if exists(self.bptt_optimizer):
                self.bptt_optimizer.state.clear()

        if reset_critic_optimizer and exists(self.critic_optimizer):
            self.critic_optimizer.state.clear()

        if exists(lr):
            for group in self.actor_optimizer.param_groups:
                group['lr'] = group['initial_lr'] = lr

        if exists(total_steps) or exists(lr):
            self._init_scheduler(total_steps = total_steps, lr_end = lr_end)
            self._init_bptt_scheduler(total_steps = total_steps, lr_end = lr_end)
            self.steps = 0
        else:
            assert not exists(lr_end), '`total_steps` must be provided when `lr_end` is set'

        if exists(action_std) and exists(self.action_log_std):
            self.set_action_std(action_std)

        return self

    def policy_kl_loss(
        self,
        ref,
        states: State | None = None,
        *,
        obs: State | None = None,
        action_std: Tensor | float | None = None,
        mask: Tensor | None = None,
        **dist_kwargs
    ) -> Tensor:
        if not self.supermimic.has_discrete_actions and not exists(action_std):
            action_std = self.action_std.detach()

        if isinstance(ref, Module):
            with torch.no_grad(), temp_eval(ref):
                ref = self.action_dist(states, obs = obs, action_std = action_std, actor = ref, **dist_kwargs)

        cur_dist = self.action_dist(states, obs = obs, action_std = action_std, **dist_kwargs)
        kl = dist_kl(cur_dist, ref)

        if self.has_action_dim:
            kl = kl.sum(dim = -1)

        return masked_mean(kl, mask)

    def policy_parameters(self) -> list[Parameter]:
        sm = self.supermimic
        params = [p for m in compact(sm.actor, sm.world_model_embed_encoder) for p in m.parameters()]
        if isinstance(self.action_log_std, Parameter):
            params.append(self.action_log_std)
        return params

    def bptt_parameters(self) -> list[Parameter]:
        sm = self.supermimic
        return [p for m in compact(sm.actor, sm.world_model_embed_encoder) for p in m.parameters() if p.requires_grad]

    # distribution & obs helpers

    def _normalize_obs(self, obs: State, *, normalize: bool = True, update: bool = False) -> State:
        normalizer = self.supermimic.obs_normalizer
        if not normalize or not exists(normalizer):
            return obs

        if update:
            normalizer.update(obs)
        else:
            normalizer.init_stats(obs)

        return normalizer.normalize(obs)

    def _to_dist(self, actor_out: Tensor | tuple[Tensor, ...], action_std: Tensor | float | None = None):
        sm = self.supermimic

        if sm.has_discrete_actions:
            logits = actor_out
            if is_tensor(actor_out) and len(sm.num_discrete_actions) > 1:
                logits = actor_out.split(sm.num_discrete_actions, dim = -1)
            return MultiCategorical(logits)

        std = (
            as_tensor(action_std, device = actor_out.device, dtype = actor_out.dtype)
            if exists(action_std) else
            self.action_std.to(actor_out)
        )
        return Normal(actor_out, std.expand_as(actor_out))

    def _clip_action(self, action: Tensor, action_clip: tuple[float, float] | None = None) -> Tensor:
        clip = default(action_clip, self.action_clip)
        if not exists(clip) or self.supermimic.has_discrete_actions:
            return action
        return action.clamp(*clip)

    # streaming rollout interface

    def reset(self, done: Tensor | None = None):
        if not exists(done):
            self.cache = None
            self._prev_actions = None
            return self

        done = as_tensor(done, dtype = torch.bool, device = self.device)

        if exists(self.cache):
            sm = self.supermimic
            obs_cache, action_cache, actor_hidden, wm_cache = self.cache

            self.cache = PolicyCache(
                obs_cache = sm.obs_history.reset(obs_cache, done) if exists(sm.obs_history) else None,
                action_cache = sm.action_history.reset(action_cache, done) if exists(sm.action_history) else None,
                actor_hidden = sm.actor.reset_hidden(actor_hidden, done) if sm.actor_has_gru else None,
                wm_embed_cache = sm.world_model.reset_embed_cache(wm_cache, done) if sm.use_world_model_embed else None
            )

        if exists(self._prev_actions):
            self._prev_actions[done] = 0.

        return self

    def act(
        self,
        state: State,
        *,
        sim_context: Tensor | None = None,
        actor_goal: State | None = None,
        critic_goal: State | None = None,
        actor_cond: Tensor | None = None,
        step_context: State | None = None,
        cache: PolicyCache | None = None,
        deterministic: bool = False,
        action_std: Tensor | float | None = None,
        action_clip: tuple[float, float] | None = None,
        return_value: bool | None = None,
        update_normalizer: bool = False
    ) -> PolicyAction:
        sm = self.supermimic
        use_internal_cache = not exists(cache)
        return_value = default(return_value, exists(self.critic))

        raw_obs = sm.extract_obs(state, sim_context)
        obs = self._normalize_obs(raw_obs, update = update_normalizer)

        leaf = first_tensor(obs)
        batch_size, device, dtype = leaf.shape[0], leaf.device, leaf.dtype
        obs_cache, action_cache, actor_hidden, wm_cache = default(self.cache if use_internal_cache else cache, PolicyCache())

        if exists(sm.obs_history):
            obs, obs_cache = sm.obs_history.step(obs, obs_cache)

        past_action = None
        if exists(sm.action_history):
            if not exists(action_cache):
                action_cache = sm.action_history.init_cache(batch_size, sm.dim_action, device = device, dtype = dtype)
            past_action = sm.action_history.read(action_cache)

        wm_embed = None
        if sm.use_world_model_embed:
            if not exists(wm_cache):
                wm_cache = sm.world_model.init_embed_cache(batch_size, device = device, dtype = dtype)
            wm_embed = wm_cache.embed

        actor_out, actor_hidden = sm.call_actor(
            obs, actor_goal, actor_cond, past_action,
            wm_embed = wm_embed,
            hidden = actor_hidden
        )
        dist = self._to_dist(actor_out, action_std)

        if deterministic:
            action = discrete_mode(dist) if sm.has_discrete_actions else dist.mean
        else:
            action = dist.sample()

        log_prob = dist.log_prob(action)
        env_action = self._clip_action(action, action_clip)
        pushed_action = sm.maybe_one_hot_actions(env_action, dtype)

        if exists(sm.action_history):
            action_cache = sm.action_history.push(pushed_action, action_cache)

        if sm.use_world_model_embed:
            wm_grad_ctx = torch.no_grad() if sm.detach_world_model_embed else nullcontext()
            with frozen(sm.world_model, eval = True), wm_grad_ctx:
                wm_cache = sm.world_model.update_embed_cache(
                    wm_cache,
                    sm.select_unpriv_wm_input(state, raw_obs),
                    pushed_action,
                    step_context = step_context
                )

        new_cache = PolicyCache(obs_cache, action_cache, actor_hidden, wm_cache)
        if use_internal_cache:
            self.cache = new_cache

        value = None
        if return_value:
            value = sm.critic_value(
                state,
                goals = default(critic_goal, actor_goal),
                sim_context = sim_context,
                critic = self.critic
            )

        return PolicyAction(action, env_action, log_prob, dist, value, new_cache)

    # batch / sequence distribution evaluation

    def prepare_inputs(
        self,
        states: State | None = None,
        *,
        obs: State | None = None,
        actions: Tensor | None = None,
        past_obs: State | None = None,
        past_actions: Tensor | None = None,
        past_mask: Tensor | None = None,
        init_cache: PolicyCache | None = None,
        actor_goals: State | None = None,
        sim_context: Tensor | None = None,
        episode_starts: Tensor | None = None,
        action_clip: tuple[float, float] | None = None,
        normalize_obs: bool = True
    ) -> PreparedInputs:
        sm = self.supermimic
        assert exists(states) or exists(obs), 'pass either `states` or `obs`'

        obs_in = sm.extract_obs(states, sim_context) if exists(states) else obs
        obs_in = self._normalize_obs(obs_in, normalize = normalize_obs)

        leaf = first_tensor(obs_in)
        is_seq = leaf.ndim == 3
        batch_size, device, dtype = leaf.shape[0], leaf.device, leaf.dtype
        obs_cache, action_cache, _, _ = default(init_cache, PolicyCache())

        if exists(sm.obs_history):
            obs_past, obs_past_mask = (
                unpack_history_cache(obs_cache)
                if exists(obs_cache) else
                (self._normalize_obs(past_obs, normalize = normalize_obs) if exists(past_obs) else None, past_mask)
            )
            obs_in = sm.obs_history(
                obs_in,
                past = obs_past,
                past_mask = obs_past_mask,
                episode_starts = episode_starts if is_seq else None
            )
            if not is_seq:
                obs_in = tree_map_tensor(lambda t: t[:, 0], obs_in)

        if exists(sm.action_history):
            if is_seq:
                assert exists(actions), '`actions` required when `action_history` is set on a sequence'
                hist_actions = sm.maybe_one_hot_actions(self._clip_action(actions, action_clip), dtype)
                act_past, act_past_mask = (
                    unpack_history_cache(action_cache)
                    if exists(action_cache) else
                    (sm.maybe_one_hot_actions(past_actions, dtype), past_mask)
                )
                past_actions = sm.action_history(
                    hist_actions,
                    past = act_past,
                    past_mask = act_past_mask,
                    episode_starts = episode_starts
                )
            elif exists(action_cache):
                past_actions = sm.action_history.read(action_cache)
            elif not exists(past_actions) or past_actions.ndim == 2:
                act_cache = sm.action_history.init_cache(
                    batch_size, sm.dim_action,
                    past = sm.maybe_one_hot_actions(past_actions, dtype),
                    mask = past_mask,
                    device = device,
                    dtype = dtype
                )
                past_actions = sm.action_history.read(act_cache)

        if exists(sm.goal_window) and exists(actor_goals) and is_seq and first_tensor(actor_goals).ndim == 3:
            unfolded_goals = sm.goal_window(actor_goals, episode_starts = episode_starts)
            actor_goals = tree_map_tensor(lambda t: t[:, :leaf.shape[1]], unfolded_goals)

        return PreparedInputs(obs_in, past_actions, actor_goals)

    def action_dist(
        self,
        states: State | None = None,
        *,
        obs: State | None = None,
        actions: Tensor | None = None,
        past_actions: Tensor | None = None,
        init_cache: PolicyCache | None = None,
        actor_goals: State | None = None,
        actor_cond: Tensor | None = None,
        wm_embeds: Tensor | None = None,
        episode_starts: Tensor | None = None,
        actor_hidden: Tensor | None = None,
        action_std: Tensor | float | None = None,
        actor: Module | None = None,
        obs_prepared: bool = False,
        return_hidden: bool = False,
        **prepare_kwargs
    ):
        sm = self.supermimic
        target_actor = default(actor, sm.actor)
        actor_has_gru = isinstance(target_actor, BaseActor) and target_actor.has_gru

        if obs_prepared:
            obs_in, past_act_in, goal_in = obs, past_actions, actor_goals
        else:
            obs_in, past_act_in, goal_in = self.prepare_inputs(
                states,
                obs = obs,
                actions = actions,
                past_actions = past_actions,
                init_cache = init_cache,
                actor_goals = actor_goals,
                episode_starts = episode_starts,
                **prepare_kwargs
            )

        leaf = first_tensor(obs_in)
        obs_ndim = 3 if exists(sm.obs_history) else 2
        is_seq = leaf.ndim == obs_ndim + 1
        actor_hidden = default(actor_hidden, init_cache.actor_hidden if exists(init_cache) else None)

        if not is_seq:
            actor_out, next_hidden = sm.call_actor(
                obs_in, goal_in, actor_cond, past_act_in,
                actor = actor,
                wm_embed = wm_embeds,
                hidden = actor_hidden
            )
        else:
            batch, seq_len = leaf.shape[:2]
            seq_inputs = (obs_in, goal_in, actor_cond, past_act_in, wm_embeds)
            step_ndims = (obs_ndim, 3 if exists(sm.goal_window) else 2, 2, 3 if exists(sm.action_history) else 2, 2)

            if actor_has_gru:
                outputs, next_hidden = [], actor_hidden

                for t in range(seq_len):
                    obs_t, goal_t, cond_t, past_t, wm_t = (slice_step(x, t, ndim) for x, ndim in zip(seq_inputs, step_ndims))
                    out, next_hidden = sm.call_actor(
                        obs_t, goal_t, cond_t, past_t,
                        actor = actor,
                        wm_embed = wm_t,
                        hidden = next_hidden,
                        reset = episode_starts[:, t] if exists(episode_starts) else None
                    )
                    outputs.append(out)

                actor_out = stack_tree_seq(outputs)
            else:
                obs_f, goal_f, cond_f, past_f, wm_f = (pack_seq(x, seq_len, ndim) for x, ndim in zip(seq_inputs, step_ndims))
                flat_out, next_hidden = sm.call_actor(obs_f, goal_f, cond_f, past_f, actor = actor, wm_embed = wm_f)
                actor_out = tree_map_tensor(lambda t: rearrange(t, '(b t) ... -> b t ...', b = batch, t = seq_len), flat_out)

        dist = self._to_dist(actor_out, action_std)
        return (dist, next_hidden) if return_hidden else dist

    # GAE & x-ppo losses

    @torch.no_grad()
    def calc_gae(
        self,
        rewards: Tensor,
        values: Tensor | None = None,
        *,
        states: State | None = None,
        next_states: State | None = None,
        goals: State | None = None,
        next_goals: State | None = None,
        sim_context: Tensor | None = None,
        **gae_kwargs
    ) -> GAE:
        sm = self.supermimic

        if not exists(values):
            values = sm.critic_value(states, goals = goals, sim_context = sim_context, critic = self.critic)

        if exists(next_states) and 'next_value' not in gae_kwargs and 'next_values' not in gae_kwargs:
            is_seq_next = first_tensor(next_states).ndim == rewards.ndim + 1
            key = 'next_values' if is_seq_next else 'next_value'
            boot_goals = default(next_goals, goals) if is_seq_next else next_goals
            gae_kwargs[key] = sm.critic_value(next_states, goals = boot_goals, sim_context = sim_context, critic = self.critic)

        gae_kwargs.setdefault('gamma', self.gamma)
        gae_kwargs.setdefault('lam', self.lam)
        gae_kwargs.setdefault('finite_time', self.finite_time_gae)

        return calc_gae(rewards, values, return_advantages = True, **gae_kwargs)

    def _update_popart(self, returns: Tensor | None, mask: Tensor | None = None):
        popart = get_popart(self.critic)
        if exists(popart) and exists(returns):
            popart.update_stats(returns, mask = mask)

    def value_loss(
        self,
        states: State,
        returns: Tensor,
        *,
        goals: State | None = None,
        sim_context: Tensor | None = None,
        mask: Tensor | None = None,
        update_popart: bool = False
    ) -> Tensor:
        if isinstance(self.critic, Critic):
            states, goals = self.supermimic.prepare_critic_inputs(states, goals, critic = self.critic)
            return self.critic(
                states, goals, sim_context,
                returns = returns, mask = mask,
                update_normalizer = False, update_popart = update_popart
            )

        values = self.supermimic.critic_value(states, goals = goals, sim_context = sim_context, critic = self.critic)
        popart = get_popart(self.critic)
        if exists(popart):
            if self.critic.training and update_popart:
                popart.update_stats(returns, mask = mask)
            return popart.mse_loss(values, returns, mask = mask)

        return masked_mean(F.mse_loss(values, returns.detach(), reduction = 'none'), mask)

    def _compute_losses(
        self,
        dist,
        actions: Tensor,
        old_log_probs: Tensor,
        advantages: Tensor,
        *,
        states: State | None = None,
        returns: Tensor | None = None,
        critic_goals: State | None = None,
        sim_context: Tensor | None = None,
        method: PolicyOptMethod | None = None,
        mask: Tensor | None = None
    ) -> tuple[PolicyOptLosses, Tensor]:
        method = default(method, self.method)
        assert method in ACTOR_LOSS_FNS, f'unknown policy optimization method {method!r}'

        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()

        actor_loss_kwargs = dict(
            eps_clip = self.eps_clip,
            normalize_advantages = self.normalize_advantages,
            per_action_dim = self.per_action_dim,
        )
        if method == 'hpo':
            actor_loss_kwargs['target_scale'] = self.target_scale
        actor_loss_kwargs.update(self.actor_loss_kwargs)
        actor_loss_kwargs['mask'] = mask

        policy_loss = ACTOR_LOSS_FNS[method](log_probs, old_log_probs.detach(), advantages.detach(), **actor_loss_kwargs)
        if policy_loss.ndim > 0:
            policy_loss = policy_loss.mean()

        if self.has_action_dim:
            entropy = entropy.sum(dim = -1)
        entropy_mean = masked_mean(entropy, mask)

        if exists(returns):
            critic_loss = self.value_loss(states, returns, goals = critic_goals, sim_context = sim_context, mask = mask)
        else:
            critic_loss = policy_loss.new_zeros(())

        total = policy_loss - self.entropy_weight * entropy_mean + self.value_weight * critic_loss

        with torch.no_grad():
            log_ratio = log_probs - old_log_probs
            if not self.per_action_dim and self.has_action_dim:
                log_ratio = log_ratio.sum(dim = -1)

        return PolicyOptLosses(total, policy_loss, critic_loss, entropy_mean), log_ratio

    def loss(
        self,
        actions: Tensor,
        old_log_probs: Tensor,
        advantages: Tensor,
        *,
        states: State | None = None,
        obs: State | None = None,
        returns: Tensor | None = None,
        method: PolicyOptMethod | None = None,
        mask: Tensor | None = None,
        return_breakdown: bool = False,
        **dist_kwargs
    ) -> Tensor | PolicyOptLosses:
        critic_goals = dist_kwargs.pop('critic_goals', None)
        dist = self.action_dist(
            states,
            obs = obs,
            actions = dist_kwargs.pop('history_actions', actions),
            **dist_kwargs
        )

        losses, _ = self._compute_losses(
            dist, actions, old_log_probs, advantages,
            states = states,
            returns = returns,
            critic_goals = default(critic_goals, dist_kwargs.get('actor_goals')),
            sim_context = dist_kwargs.get('sim_context'),
            method = method,
            mask = mask
        )
        return losses if return_breakdown else losses.total

    # on-policy rollout collection & optimization

    def collect(
        self,
        get_state: Callable,
        step_env: Callable,
        steps: int,
        *,
        update_critic_normalizer: bool = False
    ) -> PolicyRollout:
        assert steps >= 1, '`steps` must be at least 1'

        sm = self.supermimic
        device = self.device
        start_cache = self.cache
        chunk_prev_actions = self._prev_actions.clone() if exists(self._prev_actions) else None
        trajectory = []

        with ExitStack() as stack_ctx, torch.no_grad():
            for module in self.trained_modules:
                stack_ctx.enter_context(temp_eval(module))

            for _ in range(steps):
                state = to_device_tree(get_state(), device, copy = True)

                wm_embed = None
                if sm.use_world_model_embed:
                    if exists(self.cache) and exists(self.cache.wm_embed_cache):
                        wm_embed = self.cache.wm_embed_cache.embed
                    else:
                        wm_embed = torch.zeros((first_tensor(state).shape[0], sm.world_model.dim_embed), device = device)

                out = self.act(state, return_value = False)
                value = sm.critic_value(state, critic = self.critic, update_normalizer = update_critic_normalizer) if exists(self.critic) else None

                next_state, reward, terminated, truncated, info = unpack_env_step(step_env(out.env_action))

                next_state = to_device_tree(next_state, device, copy = True)
                terminated = as_tensor(terminated, dtype = torch.bool, device = device)
                truncated = as_tensor(truncated, dtype = torch.bool, device = device) if exists(truncated) else torch.zeros_like(terminated)
                reward = as_tensor(reward, dtype = torch.float32, device = device) if exists(reward) else None
                contacts = info.get('contacts') if isinstance(info, dict) else None
                contacts = as_tensor(contacts, dtype = torch.float32, device = device) if exists(contacts) else None
                done = terminated | truncated

                trajectory.append((state, next_state, out.action, out.env_action, out.log_prob, value, reward, terminated, truncated, contacts, wm_embed))

                if done.any():
                    self.reset(done)

        states, next_states, actions, env_actions, old_log_probs, old_values, rewards, terminated, truncated, contacts, wm_embeds = stack_tree_seq(trajectory)
        dones = terminated | truncated
        episode_starts = pad_left_at_dim(dones[:, :-1], 1, dim = 1, value = False)

        with torch.no_grad():
            if not exists(rewards):
                assert exists(sm.reward_fn), 'step_env returned reward=None but `supermimic.reward_fn` is not set'
                rewards = sm.reward_fn(next_states, None, actions = env_actions, past_actions = chunk_prev_actions)

            if exists(old_values):
                with temp_eval(self.critic):
                    gae = self.calc_gae(rewards, old_values, next_states = next_states, terminated = terminated, truncated = truncated)
                returns, advantages = gae.returns, gae.advantages
            else:
                returns = advantages = rewards

        if not sm.has_discrete_actions and env_actions.shape[1] >= 2:
            prev = env_actions[:, -2:].clone()
            prev[dones[:, -2], 0] = 0.
            prev[dones[:, -1]] = 0.
            self._prev_actions = prev

        rollout = PolicyRollout(
            states, actions, env_actions, old_log_probs, old_values,
            rewards, returns, advantages, episode_starts, start_cache,
            next_states, terminated, contacts, wm_embeds, truncated
        )

        if exists(self.on_rollout):
            self.on_rollout(rollout)

        return rollout

    def _step_optimizers(self, loss: Tensor, *optimizers: Optimizer | None):
        active = compact(*optimizers)

        for opt in active:
            opt.zero_grad(set_to_none = True)

        loss.backward()

        if exists(self.max_grad_norm):
            for opt in active:
                clip_grad_norm_(optimizer_params(opt), self.max_grad_norm)

        for opt in active:
            opt.step()

    def _iter_rollout_batches(self, rollout: PolicyRollout):
        device = self.device

        if self.supermimic.actor_has_gru:
            batch, seq_len = rollout.returns.shape[:2]
            batch_mb = max(1, min(batch, self.minibatch_size // max(1, seq_len)))
            seq_data = (
                rollout.states, rollout.actions, rollout.old_log_probs,
                rollout.advantages, rollout.returns,
                rollout.episode_starts, rollout.start_cache, rollout.wm_embeds
            )

            for indices in iter_minibatches(batch, batch_mb, self.epochs, device):
                states, actions, old_lp, adv, ret, starts, cache, wm = slice_tree(seq_data, indices)
                dist = self.action_dist(states, actions = actions, wm_embeds = wm, episode_starts = starts, init_cache = cache)
                yield dist, states, actions, old_lp, adv, ret
        else:
            prepared = self.prepare_inputs(
                rollout.states,
                actions = rollout.actions,
                episode_starts = rollout.episode_starts,
                init_cache = rollout.start_cache
            )
            flat = flatten_bt((
                rollout.states, prepared.obs, prepared.past_actions, rollout.wm_embeds,
                rollout.actions, rollout.old_log_probs, rollout.advantages, rollout.returns
            ))

            for indices in iter_minibatches(flat[-1].shape[0], self.minibatch_size, self.epochs, device):
                states, obs, past, wm, actions, old_lp, adv, ret = slice_tree(flat, indices)
                dist = self.action_dist(obs = obs, past_actions = past, wm_embeds = wm, obs_prepared = True)
                yield dist, states, actions, old_lp, adv, ret

    def _maybe_update_ema_critic(self):
        if self.sync_ema_critic and self.critic is self.supermimic.critic:
            self.supermimic.update_ema()

    def _update_critic(self, rollout: PolicyRollout) -> float:
        assert exists(self.critic) and exists(self.critic_optimizer), '`critic` required for critic update'

        flat_states, flat_returns = flatten_bt((rollout.states, rollout.returns))
        self.critic.train()
        self._update_popart(flat_returns)

        for indices in iter_minibatches(flat_returns.shape[0], self.minibatch_size, self.epochs, self.device):
            v_loss = self.value_loss(slice_tree(flat_states, indices), flat_returns[indices])
            self._step_optimizers(v_loss, self.critic_optimizer)
            self._maybe_update_ema_critic()

        return v_loss.item()

    def update_world_model(
        self,
        rollout: PolicyRollout,
        *,
        num_updates: int | None = None,
        horizon: int | None = None,
        batch_size: int | None = None,
        replay_fn: Callable[[int, int], object] | None = None,
        replay_ratio: float | None = None
    ) -> float:
        assert exists(self.world_model_trainer), '`world_model_trainer` was not passed to `PolicyOptimizer`'
        assert exists(rollout.next_states), '`rollout.next_states` required to train the world model'

        num_updates = default(num_updates, self.world_model_updates)
        if num_updates <= 0:
            return 0.

        wm = self.world_model_trainer.world_model
        horizon = min(default(horizon, self.world_model_horizon), rollout.episode_starts.shape[1])
        batch_size = default(batch_size, self.world_model_batch_size)
        replay_fn = default(replay_fn, self.world_model_replay_fn)
        replay_ratio = float(default(replay_ratio, self.world_model_replay_ratio)) if exists(replay_fn) else 0.
        assert 0. <= replay_ratio <= 1., '`replay_ratio` must be in [0, 1]'

        n_rep = min(batch_size, max(1, round(batch_size * replay_ratio))) if replay_ratio > 0. else 0
        n_on = batch_size - n_rep

        if n_on > 0:
            windows = valid_rollout_windows(rollout.episode_starts, horizon)
            if windows.shape[0] == 0:
                horizon = 1
                windows = valid_rollout_windows(rollout.episode_starts, 1)

            n_on = min(n_on, windows.shape[0])
            seq_fields = (
                rollout.env_actions,
                rollout.next_states,
                rollout.terminated.float() if (exists(rollout.terminated) and getattr(wm, 'pred_terminal', False)) else None,
                rollout.rewards if getattr(wm, 'pred_reward', False) else None,
                rollout.contacts if (exists(rollout.contacts) and getattr(wm, 'num_contacts', 0) > 0) else None
            )

        last_loss = 0.

        for _ in range(num_updates):
            batches = []

            if n_on > 0:
                sample_idx = torch.randint(windows.shape[0], (n_on,), device = windows.device)
                b_idx, t_idx = windows[sample_idx].unbind(dim = -1)
                s0 = tree_map_tensor(lambda x: x[b_idx, t_idx], rollout.states)
                actions, next_states, terminals, rewards, contacts = gather_windows(seq_fields, b_idx, t_idx, horizon)
                kw = {k: v for k, v in dict(next_terminals = terminals, next_rewards = rewards, next_contacts = contacts).items() if exists(v)}
                batches.append((s0, actions, next_states, kw))

            if n_rep > 0:
                batches.append(unpack_wm_batch(replay_fn(n_rep, horizon)))

            if len(batches) == 1:
                s0, actions, next_states, kw = batches[0]
            else:
                (s0, actions, next_states, kw), (r_s0, r_actions, r_next_states, r_kw) = batches
                s0, actions, next_states = cat_trees((s0, actions, next_states), (r_s0, r_actions, r_next_states), dim = 0)
                kw = {k: cat_trees(v, r_kw[k], dim = 0) for k, v in kw.items() if k in r_kw and exists(r_kw[k])}

            last_loss = self.world_model_trainer(s0, actions, next_states, **kw).item()

        return last_loss

    def _sample_bptt_seeds(self, rollout: PolicyRollout, batch_size: int) -> tuple[State, dict]:
        sm = self.supermimic
        obs_window = sm.obs_history.window_size if exists(sm.obs_history) else 1
        action_window = sm.action_history.window_size if exists(sm.action_history) else 0

        if exists(self.bptt_seed_fn):
            return unpack_bptt_seed(self.bptt_seed_fn(batch_size), obs_window = obs_window, action_window = action_window)

        seed_horizon = max(obs_window, action_window + 1)
        seq_len = rollout.episode_starts.shape[1]
        windows = valid_rollout_windows(rollout.episode_starts, seed_horizon) if (seed_horizon > 1 and seq_len >= seed_horizon) else None

        if not exists(windows) or windows.shape[0] == 0:
            flat_states = flatten_bt(rollout.states)
            total = first_tensor(flat_states).shape[0]
            idx = torch.randint(total, (min(batch_size, total),), device = self.device)
            return slice_tree(flat_states, idx), dict()

        sample_idx = torch.randint(windows.shape[0], (min(batch_size, windows.shape[0]),), device = windows.device)
        b_idx, t_idx = windows[sample_idx].unbind(dim = -1)
        w_states = gather_windows(rollout.states, b_idx, t_idx, seed_horizon)
        s0 = tree_map_tensor(lambda x: x[:, -1], w_states)

        kw = dict()
        if obs_window > 1:
            raw_past = tree_map_tensor(lambda x: x[:, -obs_window:-1], w_states)
            kw['past_obs'] = sm.extract_obs(raw_past)
        if action_window > 0:
            w_actions = gather_windows(rollout.env_actions, b_idx, t_idx, seed_horizon)
            w_actions = sm.maybe_one_hot_actions(w_actions, first_tensor(w_states).dtype)
            kw['past_actions'] = w_actions[:, -(action_window + 1):-1]
        return s0, kw

    def update_bptt(
        self,
        rollout: PolicyRollout,
        *,
        ref_step: Sequence[Tensor] | None = None,
        num_updates: int | None = None,
        horizon: int | None = None,
        batch_size: int | None = None
    ) -> tuple[float, float, float]:
        num_updates = default(num_updates, self.bptt_updates)
        if num_updates <= 0:
            return 0., 0., 0.

        sm = self.supermimic
        horizon = default(horizon, self.bptt_horizon)
        batch_size = default(batch_size, self.bptt_batch_size)
        bptt_params = self.bptt_parameters()

        if not exists(self.bptt_optimizer):
            self.bptt_optimizer = make_adamw(bptt_params, self.lr, 1e-5, betas = self.bptt_betas)

        if self.bptt_kl_weight > 0.:
            if not exists(self._bptt_ref_actor):
                self._bptt_ref_actor = copy.deepcopy(sm.actor).to(self.device).requires_grad_(False).eval()
            self._bptt_ref_actor.load_state_dict(sm.actor.state_dict())

        for module in compact(sm.actor, sm.world_model_embed_encoder):
            module.train()

        losses, cos_vals, proj_count = [], [], 0

        for _ in range(num_updates):
            s0, seed_kw = self._sample_bptt_seeds(rollout, batch_size)

            imag = sm(
                s0,
                num_rollout_timesteps = horizon,
                update_normalizer = False,
                **seed_kw
            )

            loss_kw = dict(self.bptt_actor_loss_kwargs)

            if exists(sm.critic) and 'bootstrap_value' not in loss_kw:
                loss_kw['final_state'] = tree_map_tensor(lambda x: x[:, -1], imag.states)

            if exists(imag.uncertainties) and 'uncertainties' not in loss_kw:
                loss_kw['uncertainties'] = imag.uncertainties

            if sm.risk_aversion != 0. and exists(sm.critic) and 'baseline_value' not in loss_kw:
                with torch.no_grad(), frozen(sm.target_critic, eval = True):
                    loss_kw['baseline_value'] = sm.critic_value(s0, critic = sm.target_critic)

            bptt_loss = sm.actor_loss(
                imag.rewards,
                pred_terminal = imag.terminals,
                **loss_kw
            )

            if self.bptt_kl_weight > 0. and exists(self._bptt_ref_actor):
                kl_kw = {k: seed_kw[k] for k in ('past_obs', 'past_actions') if exists(seed_kw.get(k))}
                bptt_loss = bptt_loss + self.bptt_kl_weight * self.policy_kl_loss(self._bptt_ref_actor, s0, **kl_kw)

            self.bptt_optimizer.zero_grad()
            bptt_loss.backward()

            if self.bptt_pcgrad and exists(ref_step):
                cos_align, projected = project_conflicting_grads(bptt_params, ref_step)
                cos_vals.append(cos_align)
                proj_count += int(projected)

            if exists(self.bptt_grad_clip_norm):
                clip_grad_norm_(bptt_params, self.bptt_grad_clip_norm)
            if exists(self.bptt_grad_clip_value):
                clip_grad_value_(bptt_params, self.bptt_grad_clip_value)

            self.bptt_optimizer.step()
            losses.append(bptt_loss.item())

        mean_loss = sum(losses) / len(losses)
        mean_cos = sum(cos_vals) / len(cos_vals) if cos_vals else 0.
        proj_frac = proj_count / len(cos_vals) if cos_vals else 0.
        return mean_loss, mean_cos, proj_frac

    def update(self, rollout: PolicyRollout, *, critic_only: bool = False) -> PolicyOptStats:
        mean_reward = rollout.rewards.mean().item()
        critic_ev = explained_variance(rollout.old_values, rollout.returns) if exists(rollout.old_values) else 0.

        if critic_only:
            critic_loss = self._update_critic(rollout)
            return PolicyOptStats(0., critic_loss, 0., critic_ev, self.mean_action_std, 0., mean_reward)

        bptt_stopped = exists(self.bptt_stop_step) and self.steps >= self.bptt_stop_step
        do_bptt = self.bptt_updates > 0 and self.steps >= self.bptt_warmup_steps and not bptt_stopped
        bptt_params = self.bptt_parameters() if do_bptt else None
        theta_before = [p.detach().clone() for p in bptt_params] if do_bptt else None

        for module in self.trained_modules:
            module.train()

        self._update_popart(rollout.returns)

        max_abs_log_ratio = 0.

        for dist, states, actions, old_log_probs, advantages, returns in self._iter_rollout_batches(rollout):
            losses, log_ratio = self._compute_losses(
                dist, actions, old_log_probs, advantages,
                states = states,
                returns = returns if exists(self.critic) else None
            )
            self._step_optimizers(losses.total, self.actor_optimizer, self.critic_optimizer)
            self._maybe_update_ema_critic()
            max_abs_log_ratio = max(max_abs_log_ratio, log_ratio.abs().max().item())

        wm_loss = self.update_world_model(rollout) if (exists(self.world_model_trainer) and not bptt_stopped) else 0.

        bptt_loss = bptt_cos = bptt_proj_frac = 0.
        if do_bptt:
            if self.sync_ema_critic:
                self.sync_target_critic()
            ref_step = [p.detach() - p0 for p, p0 in zip(bptt_params, theta_before)]
            bptt_loss, bptt_cos, bptt_proj_frac = self.update_bptt(rollout, ref_step = ref_step)

        self.steps += 1
        if exists(self.scheduler) and (not exists(self._clamp_steps) or self.steps <= self._clamp_steps):
            self.scheduler.step()
        if do_bptt and exists(self.bptt_scheduler) and (not exists(self._clamp_steps) or self.steps <= self._clamp_steps):
            self.bptt_scheduler.step()

        return PolicyOptStats(
            losses.actor.item(),
            losses.critic.item(),
            losses.entropy.item(),
            critic_ev,
            self.mean_action_std,
            max_abs_log_ratio,
            mean_reward,
            wm_loss,
            bptt_loss,
            bptt_cos,
            bptt_proj_frac
        )

    def warmup_critic(
        self,
        get_state: Callable,
        step_env: Callable,
        steps: int,
        *,
        num_rollouts: int = 8,
        min_rollouts: int = 1,
        target_ev: float | None = None,
        verbose: bool = False
    ) -> list[tuple[float, float, float]]:
        assert exists(self.critic), '`critic` required for `warmup_critic`'
        assert num_rollouts >= 0 and min_rollouts >= 0

        critic_norm = self.critic_normalizer
        need_norm = exists(critic_norm) and critic_norm.count.item() == 0
        history = []

        for i in range(1, num_rollouts + 1):
            rollout = self.collect(get_state, step_env, steps, update_critic_normalizer = need_norm)
            stats = self.update(rollout, critic_only = True)

            with temp_eval(self.critic), torch.no_grad():
                preds = self.supermimic.critic_value(flatten_bt(rollout.states), critic = self.critic)
                ev_after = explained_variance(preds, flatten_bt(rollout.returns))

            history.append((stats.critic_ev, ev_after, stats.critic_loss))
            hit_target = exists(target_ev) and i >= min_rollouts and stats.critic_ev >= target_ev

            if verbose and (i in (1, num_rollouts) or hit_target):
                print(f'[{self.method.upper()} critic warmup {i:2d}/{num_rollouts}] mse={stats.critic_loss:.3f} | R²: {stats.critic_ev:.3f} -> {ev_after:.3f}', flush = True)

            if hit_target:
                break

        if self.sync_ema_critic:
            self.sync_target_critic()

        return history

    def step(self, get_state: Callable, step_env: Callable, steps: int) -> PolicyOptStats:
        return self.update(self.collect(get_state, step_env, steps))
