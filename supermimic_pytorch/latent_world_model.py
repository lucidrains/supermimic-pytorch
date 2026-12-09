from __future__ import annotations
from collections import namedtuple
from typing import Callable, Sequence

import einx
import torch
from torch import Tensor
from torch.nn import Module, Linear, GELU
import torch.nn.functional as F

from einops import rearrange, reduce
from ema_pytorch import EMA
from torch_einops_utils import binary_cross_entropy_with_logits, freeze, unfreeze
from torch_einops_utils.shape import assert_shape, shape, size

from x_mlps_pytorch import MLP
from x_mlps_pytorch.normed_mlp import MLP as NormedMLP

from supermimic_pytorch.supermimic import (
    BaseWorldModel,
    State,
    add_state_noise,
    batch_size_of,
    calc_contact_loss,
    default,
    flatten_state,
    flatten_state_with_inverse,
    reduce_explorative_loss,
    repeat_batch,
    resolve_action_dim,
    resolve_explorative_latent,
    resolve_gru,
    resolve_normalizer,
    resolve_step_context,
    resolve_step_context_seq,
    rollout_step_weights,
    run_recurrent,
    sample_explorative_latent,
    state_jacobian_hinge_loss,
    to_one_hot
)
from supermimic_pytorch.welford_normalizer import WelfordNormalizer

# helpers

def exists(v):
    return v is not None

def identity(t):
    return t

def last(arr):
    return arr[-1]

def compact(*arr):
    return tuple(filter(exists, arr))

# predictions

Predictions = namedtuple('Predictions', ('state', 'latent', 'terminal', 'reward', 'contacts', 'embed'), defaults = (None, None))

Losses = namedtuple('Losses', ('state', 'latent', 'recon', 'terminal', 'reward', 'contact'), defaults = (None,))

# latent world model

class LatentWorldModel(BaseWorldModel):
    is_latent = True
    structured_input = False

    def __init__(
        self,
        *,
        state_encoder: Module,
        state_decoder: Module,
        dim_state: int | None = None,
        dim_action: int | None = None,
        num_discrete_actions: int | tuple[int, ...] | None = None,
        dim_sim_context = 33,
        dim_step_context: int = 0,
        dim_latent = 128,
        dim_hiddens = (2048, 2048, 2048),
        activation: Module = GELU(),
        normed_mlp = False,
        pred_residual_latent = True,
        pred_terminal = True,
        pred_reward = False,
        num_contacts: int = 0,
        terminal_init_bias = -4.,
        state_loss_weight = 1.,
        latent_loss_weight = 1.,
        recon_loss_weight = 1.,
        reward_loss_weight = 1.,
        terminal_loss_weight = 1.,
        contact_loss_weight: float = 0.1,
        rollout_loss_decay: float = 1.,
        state_noise_scale: float = 0.,
        jacobian_reg_weight: float = 0.,
        jacobian_reg_margin: float = 1.,
        ema_decay = 0.999,
        freeze_autoencoder = True,
        num_explorative_rollouts: int | None = None,
        dim_explorative_latent: int = 0,
        explorative_latent_scale: float = 0.25,
        antithetic_explorative_latent: bool = True,
        state_normalizer: WelfordNormalizer | bool | None = None,
        sim_context_dropout: float | None = None,
        privileged_state_mask: Tensor | slice | Sequence[int] | Sequence[bool] | None = None,
        privileged_state_dropout: float | None = None,
        privileged_dropout: float | None = None,
        teacher_force_unprivileged: bool = False,
        use_gru: Module | bool = False,
        gru_residual: bool = False,
        recirculate: Module | Callable[[Tensor, Tensor], Tensor] | bool | None = None
    ):
        super().__init__()
        assert len(dim_hiddens) > 0
        assert dim_step_context >= 0
        assert num_contacts >= 0 and contact_loss_weight >= 0.
        assert 0. < rollout_loss_decay <= 1., '`rollout_loss_decay` must be in (0, 1]'
        assert state_noise_scale >= 0., '`state_noise_scale` must be non-negative'
        assert jacobian_reg_weight >= 0. and jacobian_reg_margin >= 0.

        dim_drop_flags = self.init_privileged(
            dim_state = dim_state,
            dim_sim_context = dim_sim_context,
            sim_context_dropout = sim_context_dropout,
            privileged_state_mask = privileged_state_mask,
            privileged_state_dropout = privileged_state_dropout,
            privileged_dropout = privileged_dropout,
            teacher_force_unprivileged = teacher_force_unprivileged
        )

        # explorative modeling - Gladstone et al. (2026); antithetic pairing - Jia et al. (2025)

        num_explorative_rollouts = default(num_explorative_rollouts, 2 if dim_explorative_latent > 0 else 1)
        assert num_explorative_rollouts >= 1 and dim_explorative_latent >= 0

        self.num_explorative_rollouts = num_explorative_rollouts
        self.dim_explorative_latent = dim_explorative_latent
        self.explorative_latent_scale = explorative_latent_scale
        self.antithetic_explorative_latent = antithetic_explorative_latent

        dim_action, self.num_discrete_actions = resolve_action_dim(dim_action, num_discrete_actions)
        self.dim_action = dim_action
        self.has_discrete_actions = len(self.num_discrete_actions) > 0

        self.state_normalizer = resolve_normalizer(state_normalizer, data_shape = self.dim_state)

        mlp_klass = MLP if not normed_mlp else NormedMLP

        # state <-> latent autoencoder (frozen, gradients still flow for actor bptt)

        self.state_encoder = state_encoder
        self.state_decoder = state_decoder

        self.freeze_autoencoder = freeze_autoencoder

        if freeze_autoencoder:
            freeze(self.state_encoder).eval()
            freeze(self.state_decoder).eval()

        # ema target encoder -> next latent target

        self.target_state_encoder = EMA(
            self.state_encoder,
            include_online_model = False,
            beta = ema_decay,
            update_after_step = 0,
            update_every = 1
        )

        freeze(self.target_state_encoder.ema_model)
        self.target_state_encoder.ema_model.eval()

        # latent transition backbone

        dim_in = dim_latent + dim_action + dim_sim_context + dim_drop_flags + dim_step_context + dim_explorative_latent

        self.transition_mlp = mlp_klass(dim_in, *dim_hiddens, activation = activation, activate_last = True)

        # predictions

        dim_embed = last(dim_hiddens)
        self.dim_embed = dim_embed
        self.gru = resolve_gru(use_gru, dim_embed, residual = gru_residual, recirculate = recirculate, dim_initial = dim_hiddens[0])
        self.has_gru = exists(self.gru)

        self.to_latent_pred = Linear(dim_embed, dim_latent)
        self.to_reward_pred = Linear(dim_embed, 1) if pred_reward else None
        self.to_terminal_pred = Linear(dim_embed, 1) if pred_terminal else None
        self.to_contact_pred = Linear(dim_embed, num_contacts) if num_contacts > 0 else None

        self.pred_reward = pred_reward
        self.pred_terminal = pred_terminal
        self.num_contacts = num_contacts

        # zero init residual head -> starts as identity dynamics in latent space

        if pred_residual_latent:
            torch.nn.init.zeros_(self.to_latent_pred.weight)
            torch.nn.init.zeros_(self.to_latent_pred.bias)

        if exists(self.to_terminal_pred):
            torch.nn.init.constant_(self.to_terminal_pred.bias, terminal_init_bias)

        self.dim_step_context = dim_step_context
        self.has_step_context = dim_step_context > 0
        self.pred_residual_latent = pred_residual_latent

        # losses (temporal decay rho^t - Hansen et al. 2024; training noise - Sanchez-Gonzalez et al. 2020; jacobian reg - Fang et al. 2025)

        self.state_loss_weight = state_loss_weight
        self.latent_loss_weight = latent_loss_weight
        self.recon_loss_weight = recon_loss_weight
        self.reward_loss_weight = reward_loss_weight
        self.terminal_loss_weight = terminal_loss_weight
        self.contact_loss_weight = float(contact_loss_weight)
        self.rollout_loss_decay = float(rollout_loss_decay)
        self.state_noise_scale = float(state_noise_scale)
        self.jacobian_reg_weight = float(jacobian_reg_weight)
        self.jacobian_reg_margin = float(jacobian_reg_margin)

    @property
    def has_recon_loss(self):
        return self.recon_loss_weight > 0 and not self.freeze_autoencoder

    def train(self, mode = True):
        super().train(mode)
        self.target_state_encoder.ema_model.eval()

        if self.freeze_autoencoder:
            self.state_encoder.eval()
            self.state_decoder.eval()

        return self

    def unfreeze_autoencoder(self):
        self.freeze_autoencoder = False
        unfreeze(self.state_encoder).train()
        unfreeze(self.state_decoder).train()
        return self

    def _encode_transition_input(self, flat: Tensor, drop_privileged = None):
        normed, priv_flag = self.normalize_and_mask_state(flat, drop_privileged = drop_privileged, return_drop_flag = True)
        if normed.ndim == 3:
            b, t = shape(normed, '[b t] d')
            latent = rearrange(self.state_encoder(rearrange(normed, 'b t d -> (b t) d')), '(b t) d -> b t d', b = b, t = t)
        else:
            latent = self.state_encoder(normed)
        return latent, priv_flag

    def encode(
        self,
        state: State,
        *,
        drop_privileged: Tensor | bool | None = None,
        return_drop_flag: bool = False
    ):
        latent, priv_flag = self._encode_transition_input(flatten_state(state), drop_privileged = drop_privileged)
        return (latent, priv_flag) if return_drop_flag else latent

    def decode(self, latent):
        decoded = self.state_decoder(latent)
        return self.state_normalizer.denormalize(decoded) if exists(self.state_normalizer) else decoded

    @torch.no_grad()
    def encode_target(self, state: State):
        if exists(self.state_normalizer):
            state = self.state_normalizer.normalize(state)
        return self.target_state_encoder(flatten_state(state))

    @torch.no_grad()
    def update_ema(self):
        # call after optimizer.step() once the autoencoder is unfrozen

        self.target_state_encoder.update()
        return self

    def rollout(
        self,
        state: State,
        actions,                                 # (b time dim_action)
        next_states: State,                      # (b time dim_state)
        sim_context: Tensor | None = None,       # (b dim_sim_context)
        next_terminals: Tensor | None = None,    # (b time ...)
        next_rewards: Tensor | None = None,      # (b time ...)
        next_contacts: Tensor | None = None,     # (b time num_contacts)
        *,
        step_context: State | None = None,       # (b time dim_step_context) or dict
        contact_mask: Tensor | None = None,      # (b,), (b time), or (b time num_contacts)
        hidden: Tensor | None = None,
        past_states: State | None = None,
        past_actions: Tensor | None = None,
        past_step_context: State | None = None,
        past_mask: Tensor | None = None,
        past_episode_starts: Tensor | None = None,
        episode_starts: Tensor | None = None,
        detach_warmup: bool = False,
        drop_privileged_state: Tensor | bool | None = None,
        num_explorative_rollouts: int | None = None,
        explorative_latent_scale: float | None = None,
        rollout_loss_decay: float | None = None,
        state_noise_scale: float | None = None,
        jacobian_reg_weight: float | None = None,
        update_normalizer: bool | None = None,
        return_hidden: bool = False
    ):
        num_steps = size(actions, 'b [t] ...')
        k = default(num_explorative_rollouts, self.num_explorative_rollouts)
        assert k >= 1

        decay = float(default(rollout_loss_decay, self.rollout_loss_decay))
        noise_scale = float(default(state_noise_scale, self.state_noise_scale))
        jac_weight = float(default(jacobian_reg_weight, self.jacobian_reg_weight))
        step_weights = rollout_step_weights(num_steps, decay)

        orig_batch = batch_size_of(state)

        self.maybe_update_normalizer(state, next_states, update_normalizer, is_seq = True)

        state, inverse_state = flatten_state_with_inverse(state)
        next_states = flatten_state(next_states, match = inverse_state)

        drop_sim, drop_priv = self.sample_dropout(
            orig_batch, state.device,
            sim_context = sim_context,
            drop_privileged_state = drop_privileged_state
        )

        sim_context = self.resolve_sim_context(state, sim_context, apply_dropout = False, drop_mask = drop_sim)
        step_context = resolve_step_context_seq(state, step_context, self.dim_step_context, num_steps)

        if self.has_gru and exists(past_states):
            assert exists(past_actions), '`past_actions` required when `past_states` is passed'
            hidden = self.warmup_hidden(
                past_states, past_actions, sim_context,
                past_step_context = past_step_context, past_mask = past_mask,
                episode_starts = past_episode_starts, hidden = hidden, detach = detach_warmup,
                drop_sim_context = drop_sim, drop_privileged_state = drop_priv
            )
        elif not self.has_gru:
            assert not exists(hidden), '`hidden` passed to a non-recurrent world model'

        if self.training:
            state = add_state_noise(state, noise_scale, self.state_normalizer)

        assert not exists(next_contacts) or (next_contacts.ndim in (2, 3) and size(next_contacts, 'b [t] ...') == num_steps)
        assert not exists(contact_mask) or (contact_mask.ndim in (1, 2, 3) and (contact_mask.ndim == 1 or size(contact_mask, 'b [t] ...') == num_steps))
        if exists(episode_starts):
            assert_shape(episode_starts, 'b n', b = orig_batch, n = num_steps)

        state, actions, next_states, sim_context, drop_sim, drop_priv, step_context, next_terminals, next_rewards, next_contacts, contact_mask, hidden, episode_starts = repeat_batch(
            (state, actions, next_states, sim_context, drop_sim, drop_priv, step_context, next_terminals, next_rewards, next_contacts, contact_mask, hidden, episode_starts),
            k
        )

        tf_unpriv_mask = self.teacher_force_mask(orig_batch * k, state.device, drop_sim, drop_priv)

        latent, priv_flag = self.encode(state, drop_privileged = drop_priv, return_drop_flag = True)

        explorative_latent = None

        if self.dim_explorative_latent > 0:
            explorative_latent = sample_explorative_latent(
                orig_batch,
                k,
                self.dim_explorative_latent,
                antithetic = self.antithetic_explorative_latent,
                scale = default(explorative_latent_scale, self.explorative_latent_scale),
                device = latent.device,
                dtype = latent.dtype
            )

        # accumulants

        all_preds = []
        all_losses = []
        total_loss = latent.new_zeros(orig_batch * k)

        # latent rollout

        for time_index, step_weight in enumerate(step_weights):
            action = actions[:, time_index]
            next_state = next_states[:, time_index]

            cur_step_context = step_context[:, time_index] if exists(step_context) else None
            next_terminal = next_terminals[:, time_index] if exists(next_terminals) else None
            next_reward = next_rewards[:, time_index] if exists(next_rewards) else None
            next_contact = next_contacts[:, time_index] if exists(next_contacts) else None
            step_contact_mask = (contact_mask if contact_mask.ndim == 1 else contact_mask[:, time_index]) if exists(contact_mask) else None
            step_reset = episode_starts[:, time_index] if exists(episode_starts) else None

            step_jac_weight = (jac_weight * num_steps / step_weight) if (time_index == 0 and jac_weight > 0.) else 0.

            loss, pred, losses, hidden = self.forward_from_latent(
                latent,
                action,
                sim_context,
                next_state,
                next_terminal,
                next_reward,
                step_context = cur_step_context,
                next_contacts = next_contact,
                contact_mask = step_contact_mask,
                explorative_latent = explorative_latent,
                jacobian_reg_weight = step_jac_weight,
                reduce_loss = False,
                update_normalizer = False,
                apply_sim_context_dropout = False,
                drop_sim_context = drop_sim,
                priv_drop_flag = priv_flag,
                hidden = hidden,
                reset = step_reset,
                return_hidden = True
            )

            total_loss = total_loss + step_weight * loss

            all_preds.append(pred._replace(state = inverse_state(pred.state)))
            all_losses.append(Losses(*(t.mean() if exists(t) else None for t in losses)))

            latent = pred.latent # feed predicted latent back in
            if exists(tf_unpriv_mask):
                latent = einx.where('b, b d, b d -> b d', tf_unpriv_mask, self.encode(next_state, drop_privileged = drop_priv), latent)

        out = (reduce_explorative_loss(total_loss, k), all_preds, all_losses)
        return (*out, hidden) if return_hidden else out

    def forward_from_latent(
        self,
        latent,
        action,
        sim_context: Tensor | None = None,
        next_state: State | None = None,
        next_terminal: Tensor | None = None,
        next_reward: Tensor | None = None,
        inverse_state = None,
        *,
        step_context: State | None = None,
        next_contacts: Tensor | None = None,
        contact_mask: Tensor | None = None,
        explorative_latent: Tensor | None = None,
        jacobian_reg_weight: float | None = None,
        reduce_loss: bool = True,
        update_normalizer: bool | None = None,
        apply_sim_context_dropout: bool = True,
        drop_sim_context: Tensor | bool | None = None,
        priv_drop_flag: Tensor | None = None,
        hidden: Tensor | None = None,
        reset: Tensor | None = None,
        return_hidden: bool = False
    ):
        if self.has_discrete_actions and not action.is_floating_point():
            action = to_one_hot(action, self.num_discrete_actions, latent.dtype)

        assert action.ndim == 2, 'use `rollout` for a rollout loss'
        sim_context, sim_flag = self.resolve_sim_context(
            latent, sim_context,
            apply_dropout = apply_sim_context_dropout and not exists(drop_sim_context),
            drop_mask = drop_sim_context,
            return_drop_flag = True
        )
        if not exists(priv_drop_flag) and exists(self.null_privileged_state):
            priv_drop_flag = latent.new_zeros((size(latent, '[b] d'), 1))

        step_context = resolve_step_context(latent, step_context, self.dim_step_context)

        explorative_latent = resolve_explorative_latent(latent, explorative_latent, self.dim_explorative_latent)

        need_loss = exists(next_state) or exists(next_terminal) or exists(next_reward) or exists(next_contacts)
        jac_weight = float(default(jacobian_reg_weight, self.jacobian_reg_weight))
        apply_jac_reg = need_loss and self.training and torch.is_grad_enabled() and jac_weight > 0.

        if apply_jac_reg and not latent.requires_grad:
            latent = latent.detach().requires_grad_(True)

        embed, next_hidden = run_recurrent(
            self.transition_mlp,
            compact(latent, action, sim_context, sim_flag, priv_drop_flag, step_context, explorative_latent),
            self.gru,
            hidden = hidden,
            reset = reset
        )

        pred_latent = self.to_latent_pred(embed)

        if self.pred_residual_latent:
            pred_latent = pred_latent + latent

        inverse_next_state = None

        if exists(next_state):
            next_state_flat, inverse_next_state = flatten_state_with_inverse(next_state, match = inverse_state)
            if exists(self.state_normalizer) and default(update_normalizer, self.training):
                self.state_normalizer.update(next_state)
            next_state = next_state_flat

        # decode predicted next latent back to state space

        pred_norm_next_state = self.state_decoder(pred_latent)
        pred_next_state = self.state_normalizer.denormalize(pred_norm_next_state) if exists(self.state_normalizer) else pred_norm_next_state

        # maybe rewards

        pred_reward = None

        if exists(self.to_reward_pred):
            pred_reward = rearrange(self.to_reward_pred(embed), '... 1 -> ...')

        # maybe terminal

        pred_terminal_logit = pred_terminal = None

        if exists(self.to_terminal_pred):
            pred_terminal_logit = rearrange(self.to_terminal_pred(embed), '... 1 -> ...')
            pred_terminal = pred_terminal_logit.sigmoid()

        # maybe contacts

        pred_contact_logits = pred_contacts = None

        if exists(self.to_contact_pred):
            pred_contact_logits = self.to_contact_pred(embed)
            pred_contacts = pred_contact_logits.sigmoid()

        reconstitute = inverse_state or inverse_next_state or identity

        # outputs

        pred = Predictions(reconstitute(pred_next_state), pred_latent, pred_terminal, pred_reward, pred_contacts, embed)

        # maybe loss

        if not need_loss:
            return (pred, next_hidden) if return_hidden else pred

        total_loss = latent.new_zeros(size(latent, '[b] d'))
        state_loss = latent_loss = recon_loss = terminal_loss = reward_loss = contact_loss = None

        if exists(next_state):
            target_norm_next_state = self.state_normalizer.normalize(next_state) if exists(self.state_normalizer) else next_state
            state_loss = reduce(F.mse_loss(target_norm_next_state, pred_norm_next_state, reduction = 'none'), 'b d -> b', 'mean')

            target_latent = self.encode_target(next_state)
            latent_loss = reduce(F.smooth_l1_loss(pred_latent, target_latent, reduction = 'none'), 'b d -> b', 'mean')

            total_loss = total_loss + state_loss * self.state_loss_weight + latent_loss * self.latent_loss_weight

            # e2e recon, keeps the unfrozen autoencoder honest

            if self.has_recon_loss:
                recon_loss = reduce(F.mse_loss(target_norm_next_state, self.state_decoder(self.state_encoder(target_norm_next_state)), reduction = 'none'), 'b d -> b', 'mean')
                total_loss = total_loss + recon_loss * self.recon_loss_weight

        if apply_jac_reg:
            jac_loss = state_jacobian_hinge_loss(pred_latent, latent, margin = self.jacobian_reg_margin)
            total_loss = total_loss + jac_loss * jac_weight

        if exists(next_reward):
            assert exists(pred_reward)
            reward_loss = F.mse_loss(next_reward, pred_reward, reduction = 'none')
            total_loss = total_loss + reward_loss * self.reward_loss_weight

        if exists(next_terminal):
            assert exists(pred_terminal)
            terminal_loss = binary_cross_entropy_with_logits(pred_terminal_logit, next_terminal, reduction = 'none')
            total_loss = total_loss + terminal_loss * self.terminal_loss_weight

        if exists(next_contacts):
            assert exists(pred_contact_logits)
            contact_loss = calc_contact_loss(pred_contact_logits, next_contacts, mask = contact_mask)
            total_loss = total_loss + contact_loss * self.contact_loss_weight

        losses = Losses(state_loss, latent_loss, recon_loss, terminal_loss, reward_loss, contact_loss)

        if reduce_loss:
            total_loss = total_loss.mean()
            losses = Losses(*(t.mean() if exists(t) else None for t in losses))

        return (total_loss, pred, losses, next_hidden) if return_hidden else (total_loss, pred, losses)

    def forward(
        self,
        state: State,                           # (b dim_state) or (b dim_obs)
        action,                                 # (b dim_action)
        sim_context: Tensor | None = None,      # (b dim_sim_context)
        next_state: State | None = None,
        next_terminal: Tensor | None = None,
        next_reward: Tensor | None = None,
        next_contacts: Tensor | None = None,
        *,
        step_context: State | None = None,      # (b dim_step_context) or dict
        contact_mask: Tensor | None = None,
        explorative_latent: Tensor | None = None,
        jacobian_reg_weight: float | None = None,
        reduce_loss: bool = True,
        update_normalizer: bool | None = None,
        apply_sim_context_dropout: bool = True,
        apply_privileged_state_dropout: bool = True,
        drop_sim_context: Tensor | bool | None = None,
        drop_privileged_state: Tensor | bool | None = None,
        hidden: Tensor | None = None,
        reset: Tensor | None = None,
        return_hidden: bool = False
    ):
        flat_state, inverse_state = flatten_state_with_inverse(state)
        is_obs_only = self.has_privileged_state and size(flat_state, '... [d]') == self.dim_obs

        self.maybe_update_normalizer(state, next_state, update_normalizer, is_obs_only = is_obs_only)

        drop_sim, drop_priv = self.sample_dropout(
            size(flat_state, '[b] ...'), flat_state.device,
            sim_context = sim_context,
            apply_sim = apply_sim_context_dropout,
            apply_priv = apply_privileged_state_dropout and not is_obs_only,
            drop_sim_context = drop_sim_context,
            drop_privileged_state = drop_privileged_state
        )

        latent, priv_flag = self.encode(flat_state, drop_privileged = drop_priv, return_drop_flag = True)

        return self.forward_from_latent(
            latent,
            action,
            sim_context,
            next_state,
            next_terminal,
            next_reward,
            inverse_state = identity if is_obs_only else inverse_state,
            step_context = step_context,
            next_contacts = next_contacts,
            contact_mask = contact_mask,
            explorative_latent = explorative_latent,
            jacobian_reg_weight = jacobian_reg_weight,
            reduce_loss = reduce_loss,
            update_normalizer = False,
            apply_sim_context_dropout = False,
            drop_sim_context = drop_sim,
            priv_drop_flag = priv_flag,
            hidden = hidden,
            reset = reset,
            return_hidden = return_hidden
        )
