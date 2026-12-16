from __future__ import annotations

import math
from collections import namedtuple
from itertools import chain
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor, as_tensor, cat
from torch.nn import Linear, Module, RMSNorm, Sequential, SiLU

import einx
from einops import rearrange, reduce
from einops.layers.torch import Rearrange
from torch_einops_utils import pad_right_ndim_to, safe_cat
from torch_einops_utils.shape import size

from survival_rl import (
    competitive_hazard_nll,
    competitive_log_survival,
    competitive_logits_to_event_probs,
    first_event_bins,
    hazard_log_survival,
    hazard_logits_to_event_probs,
    hazard_nll,
    resolve_horizon_cutoff,
)

from supermimic_pytorch.supermimic import FiLM, default, exists

# helpers

def masked_mean(values: Tensor, mask: Tensor | None, pattern: str) -> Tensor:
    if not exists(mask):
        return reduce(values, pattern, 'mean')

    mask = pad_right_ndim_to(mask.to(values.dtype), values.ndim).expand_as(values)
    num = reduce(values * mask, pattern, 'sum')
    den = reduce(mask, pattern, 'sum').clamp(min = 1.)
    return num / den

def future_contact_bins(
    contacts: Tensor,
    num_bins: int = 4,
    bin_width: int = 5,
    mode: Literal['any', 'mean'] = 'any',
    *,
    step_mask: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    assert mode in ('any', 'mean')

    contacts = as_tensor(contacts, dtype = torch.float32)
    horizon = num_bins * bin_width
    op = 'max' if mode == 'any' else 'mean'

    if contacts.ndim == 3:
        assert contacts.shape[1] >= horizon, f'expected >= {horizon} future steps, got {contacts.shape[1]}'
        future = contacts[:, :horizon]
        if exists(step_mask):
            sm = as_tensor(step_mask[:, :horizon], dtype = torch.bool, device = contacts.device)
            future = einx.multiply('b h c, b h -> b h c', future, sm.to(future.dtype))
            targets = reduce(future, 'b (k w) c -> b k c', op, k = num_bins)
            bin_complete = rearrange(sm, 'b (k w) -> b k w', k = num_bins).all(dim = -1)
            mask = (rearrange(bin_complete, 'b k -> b k 1') | (targets >= 0.5)) if mode == 'any' else bin_complete
            return targets, mask

        targets = reduce(future, 'b (k w) c -> b k c', op, k = num_bins)
        mask = contacts.new_ones((contacts.shape[0], num_bins), dtype = torch.bool)
        return targets, mask

    assert contacts.ndim == 2, f'expected (t, c) or (b, h, c), got {tuple(contacts.shape)}'

    steps = size(contacts, 't c -> t')
    windows = F.pad(contacts[1:], (0, 0, 0, horizon)).unfold(0, horizon, 1)
    targets = reduce(windows, 't c (k w) -> t k c', op, k = num_bins)

    t = torch.arange(steps, device = contacts.device)
    k = torch.arange(num_bins, device = contacts.device)
    mask = einx.less('t, k -> t k', t + bin_width, steps - k * bin_width)
    return targets, mask

def first_contact_bins(
    contacts: Tensor,
    num_bins: int = 4,
    bin_width: int = 5,
    *,
    onset_only: bool = False,
    current_contacts: Tensor | None = None,
    step_mask: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    return first_event_bins(
        contacts,
        num_bins = num_bins,
        bin_width = bin_width,
        onset_only = onset_only,
        current_events = current_contacts,
        step_mask = step_mask
    )

def actor_window_features(supermimic, states: Tensor, actions: Tensor, t0: int, *, sim_context: Tensor | None = None) -> Tensor:
    obs_w = supermimic.obs_history.window_size if exists(supermimic.obs_history) else 1
    act_w = supermimic.action_history.window_size if exists(supermimic.action_history) else 0

    assert t0 >= max(obs_w - 1, act_w), f't0={t0} too small for obs_window={obs_w}, action_window={act_w}'

    obs = supermimic.state_to_obs(states[:, t0 - obs_w + 1 : t0 + 1], sim_context)
    if exists(supermimic.obs_normalizer):
        obs = supermimic.obs_normalizer.normalize(obs)

    obs = rearrange(obs, 'b w d -> b (w d)')
    if act_w == 0:
        return obs

    past_actions = rearrange(actions[:, t0 - act_w : t0], 'b w d -> b (w d)')
    return safe_cat((obs, past_actions), dim = -1)

# anticipatory contact prediction

ContactAuxStats = namedtuple('ContactAuxStats', (
    'loss',
    'foot_acc',
    'body_acc',
    'bin_acc'
))

class AnticipatoryContactHead(Module):
    def __init__(
        self,
        dim: int,
        num_actions: int,
        num_contacts: int,
        *,
        num_bins: int = 4,
        bin_width: int = 5,
        bin_mode: Literal['any', 'mean'] = 'any',
        first_contact: bool = True,
        competitive: bool = False,
        zero_tail_logit: bool = False,
        onset_only: bool = False,
        num_feet: int = 2,
        dim_action: int = 32,
        body_loss_share: float = 0.5,
        dim_critic: int | None = None
    ):
        super().__init__()
        assert num_contacts > 0 and num_bins > 0 and bin_width > 0
        assert bin_mode in ('any', 'mean')
        assert 0. <= body_loss_share <= 1.
        assert not competitive or first_contact, 'competitive softmax requires first_contact = True'
        assert not onset_only or first_contact, 'onset_only requires first_contact = True'

        self.num_bins = num_bins
        self.bin_width = bin_width
        self.bin_mode = bin_mode
        self.first_contact = first_contact
        self.competitive = competitive
        self.zero_tail_logit = bool(zero_tail_logit)
        self.onset_only = onset_only
        self.num_pred_bins = num_bins + 1 if (competitive and not self.zero_tail_logit) else num_bins
        self.horizon = num_bins * bin_width
        self.num_contacts = num_contacts
        self.num_feet = min(num_feet, num_contacts)
        self.has_body = self.num_contacts > self.num_feet
        self.body_loss_share = float(body_loss_share)

        dim_out = self.num_pred_bins * num_contacts
        dim_critic = default(dim_critic, dim)

        self.to_bins = Rearrange('... (k c) -> ... k c', k = self.num_pred_bins, c = num_contacts)

        self.action_proj = Sequential(
            Linear(num_actions, dim_action),
            SiLU(),
            Linear(dim_action, dim_action)
        )

        self.film = FiLM(dim, dim_action)

        self.state_head = Sequential(
            RMSNorm(dim),
            Linear(dim, dim_out)
        )

        self.action_head = Sequential(
            RMSNorm(dim + dim_action),
            Linear(dim + dim_action, dim),
            SiLU(),
            Linear(dim, dim_out)
        )

        self.critic_head = Sequential(
            RMSNorm(dim_critic),
            Linear(dim_critic, dim_critic),
            SiLU(),
            Linear(dim_critic, dim_out)
        )

        self.register_buffer('bins', torch.arange(num_bins), persistent = False)

    @classmethod
    def from_supermimic(cls, supermimic, num_contacts: int, **kwargs) -> AnticipatoryContactHead:
        return cls(
            dim = supermimic.actor.dim_hidden,
            num_actions = supermimic.actor.dim_action,
            num_contacts = num_contacts,
            dim_critic = supermimic.critic.dim_hidden,
            **kwargs
        )

    def actor_parameters(self):
        return chain(
            self.action_proj.parameters(),
            self.film.parameters(),
            self.state_head.parameters(),
            self.action_head.parameters()
        )

    def critic_parameters(self):
        return self.critic_head.parameters()

    def targets(
        self,
        contacts: Tensor,
        *,
        current_contacts: Tensor | None = None,
        step_mask: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        if self.first_contact:
            return first_contact_bins(
                contacts,
                num_bins = self.num_bins,
                bin_width = self.bin_width,
                onset_only = self.onset_only,
                current_contacts = current_contacts,
                step_mask = step_mask
            )
        return future_contact_bins(
            contacts,
            num_bins = self.num_bins,
            bin_width = self.bin_width,
            mode = self.bin_mode,
            step_mask = step_mask
        )

    def predict(self, hidden: Tensor, action: Tensor) -> Tensor:
        action_emb = self.action_proj(action)
        hidden_cond = self.film(hidden, action_emb)
        logits = self.state_head(hidden) + self.action_head(cat((hidden_cond, action_emb), dim = -1))
        return self.to_bins(logits)

    def predict_critic(self, hidden: Tensor) -> Tensor:
        return self.to_bins(self.critic_head(hidden))

    def log_survival(self, logits: Tensor) -> Tensor:
        if self.competitive:
            return competitive_log_survival(logits, dim = -2, zero_tail_logit = self.zero_tail_logit)
        return hazard_log_survival(logits, dim = -2)

    def event_probs(self, logits: Tensor) -> Tensor:
        if self.competitive:
            return competitive_logits_to_event_probs(logits, dim = -2, zero_tail_logit = self.zero_tail_logit)
        return hazard_logits_to_event_probs(logits, dim = -2)

    def _resolve_cutoff(self, reach_index: Tensor, cutoff: Tensor | int | None) -> Tensor:
        if torch.is_tensor(cutoff) and cutoff.dtype == torch.bool:
            cutoff = cutoff.long().sum(dim = -1)
        return resolve_horizon_cutoff(reach_index, cutoff, self.num_bins)

    def _reduce_channels(self, per_ch: Tensor) -> Tensor:
        foot = per_ch[:self.num_feet].mean()
        return torch.lerp(foot, per_ch[self.num_feet:].mean(), self.body_loss_share) if self.has_body else foot

    def _pack_stats(self, loss: Tensor, per_ch: Tensor, per_bin: Tensor) -> ContactAuxStats:
        return ContactAuxStats(
            loss = float(loss.detach()),
            foot_acc = float(per_ch[:self.num_feet].mean()),
            body_acc = float(per_ch[self.num_feet:].mean()) if self.has_body else float('nan'),
            bin_acc = per_bin.tolist()
        )

    @torch.no_grad()
    def _stats(self, logits: Tensor, targets: Tensor, mask: Tensor | None, loss: Tensor) -> ContactAuxStats:
        correct = ((logits >= 0.) == (targets >= 0.5)).float()
        per_ch = masked_mean(correct, mask, '... c -> c')
        per_bin = masked_mean(correct, mask, '... k c -> k')
        return self._pack_stats(loss, per_ch, per_bin)

    @torch.no_grad()
    def _first_contact_stats(
        self,
        logits: Tensor,
        reach_index: Tensor,
        cutoff: Tensor,
        loss: Tensor
    ) -> ContactAuxStats:
        event_probs = self.event_probs(logits)
        log_survival = self.log_survival(logits)

        pred_bin = event_probs.argmax(dim = -2)
        reached = (reach_index >= 0) & (reach_index < cutoff)
        correct_event = torch.where(reached, pred_bin == reach_index, pred_bin >= cutoff).float()
        per_ch = masked_mean(correct_event, cutoff > 0, '... c -> c')

        bins = self.bins
        contacted_by_k = einx.less_equal('... c, k -> ... k c', reach_index, bins) & rearrange(reached, '... c -> ... 1 c')
        pred_contacted_by_k = log_survival <= -math.log(2.)
        bin_valid = einx.less('k, ... c -> ... k c', bins, cutoff)
        per_bin = masked_mean((pred_contacted_by_k == contacted_by_k).float(), bin_valid, '... k c -> k')
        return self._pack_stats(loss, per_ch, per_bin)

    def _first_contact_forward(
        self,
        logits: Tensor,
        reach_index: Tensor,
        cutoff: Tensor | int | None = None,
        *,
        return_stats: bool = False
    ):
        reach_index = as_tensor(reach_index, device = logits.device, dtype = torch.long)
        cutoff = self._resolve_cutoff(reach_index, cutoff)

        if self.competitive:
            nll = competitive_hazard_nll(
                logits,
                reach_index,
                cutoff,
                dim = -2,
                zero_tail_logit = self.zero_tail_logit,
                reduction = 'none'
            )
        else:
            nll = hazard_nll(logits, reach_index, cutoff, dim = -2, reduction = 'none')

        loss = self._reduce_channels(masked_mean(nll, cutoff > 0, '... c -> c'))

        if not return_stats:
            return loss

        return loss, self._first_contact_stats(logits, reach_index, cutoff, loss)

    def forward(
        self,
        hidden: Tensor,
        action: Tensor | None = None,
        *,
        targets: Tensor | None = None,
        mask: Tensor | None = None,
        reach_event_index: Tensor | None = None,
        horizon_cutoff: Tensor | int | None = None,
        critic: bool = False,
        return_stats: bool = False,
        return_log_survival: bool = False
    ):
        assert critic or exists(action), 'action required for actor contact prediction'
        logits = self.predict_critic(hidden) if critic else self.predict(hidden, action)

        if self.first_contact:
            reach_index = default(reach_event_index, targets)
            if not exists(reach_index):
                return (logits, self.log_survival(logits)) if return_log_survival else logits

            cutoff = default(horizon_cutoff, mask)
            return self._first_contact_forward(logits, reach_index, cutoff, return_stats = return_stats)

        if not exists(targets):
            return logits

        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction = 'none')
        loss = self._reduce_channels(masked_mean(bce, mask, '... c -> c'))

        if not return_stats:
            return loss

        return loss, self._stats(logits, targets, mask, loss)

    def actor_critic_losses(
        self,
        supermimic,
        states: Tensor,
        actions: Tensor,
        contacts: Tensor,
        *,
        t0: int,
        sim_context: Tensor | None = None
    ) -> tuple[Tensor, Tensor, ContactAuxStats]:
        feat = actor_window_features(supermimic, states, actions, t0, sim_context = sim_context)
        current_contacts = contacts[:, t0 - 1] if (self.first_contact and self.onset_only and t0 > 0) else None
        targets, mask = self.targets(contacts[:, t0 : t0 + self.horizon], current_contacts = current_contacts)

        actor_loss, stats = self(supermimic.actor.latent(feat), actions[:, t0], targets = targets, mask = mask, return_stats = True)
        critic_latent = (
            supermimic.critic.latent(states[:, t0], sim_context = sim_context)
            if exists(sim_context)
            else supermimic.critic.latent(states[:, t0])
        )
        critic_loss = self(critic_latent, targets = targets, mask = mask, critic = True)
        return actor_loss, critic_loss, stats
