from __future__ import annotations
from contextlib import nullcontext
from typing import Callable, Literal, Sequence

import torch
from torch import Tensor
from torch.nn import Module, ModuleList

from einops import reduce
from torch_einops_utils import tree_map_tensor

from supermimic_pytorch.latent_world_model import LatentWorldModel
from supermimic_pytorch.supermimic import (
    EnsemblePredictions,
    State,
    WorldModelEmbedMixin,
    batch_size_of,
    default,
    exists,
    flatten_state_with_inverse
)

# helpers

def ensemble_std(stacked: Tensor, eps: float = 1e-12) -> Tensor:
    return (stacked.var(dim = 0, unbiased = True) + eps).sqrt()

def maybe_bootstrap(enabled: bool, batch: int, device, *trees):
    if not enabled:
        return trees

    idx = torch.randint(0, batch, (batch,), device = device)
    return tuple(tree_map_tensor(lambda t: t[idx], tree) if exists(tree) else None for tree in trees)

def gru_kwargs(member, hidden, return_hidden, **extra):
    if member.has_gru:
        return dict(hidden = hidden, return_hidden = return_hidden, **extra)
    assert not exists(hidden), '`hidden` passed to a non-recurrent world model member'
    return dict()

# ensemble world model - Yu et al. (2020, MOPO); Li, Krause & Hutter (2026, RWM-U)

class WorldModelEnsemble(WorldModelEmbedMixin, Module):
    is_latent = False

    def __init__(
        self,
        world_models: Sequence[Module] | Callable[[], Module],
        *,
        num_members: int | None = None,
        rollout_mode: Literal['mean', 'random'] = 'mean',
        state_uncertainty_weight: float = 1.,
        reward_uncertainty_weight: float = 1.,
        bootstrap_resample: bool = True,
        std_eps: float = 1e-12
    ):
        super().__init__()

        if callable(world_models):
            assert exists(num_members) and num_members >= 2
            members = [world_models() for _ in range(num_members)]
        else:
            members = list(world_models)
            assert len(members) >= 2
            assert not exists(num_members) or num_members == len(members)

        assert rollout_mode in ('mean', 'random')
        assert state_uncertainty_weight >= 0. and reward_uncertainty_weight >= 0. and std_eps > 0.

        self.members = ModuleList(members)
        self.num_members = len(members)
        self.rollout_mode = rollout_mode
        self.state_uncertainty_weight = state_uncertainty_weight
        self.reward_uncertainty_weight = reward_uncertainty_weight
        self.bootstrap_resample = bootstrap_resample
        self.std_eps = std_eps

        first = self.members[0]
        self.dim_state = first.dim_state
        self.dim_obs = first.dim_obs
        self.has_privileged_state = first.has_privileged_state
        self.privileged_state_mask = first.privileged_state_mask
        self.dim_embed = first.dim_embed
        self.dim_action = first.dim_action
        self.num_discrete_actions = first.num_discrete_actions
        self.has_discrete_actions = first.has_discrete_actions
        self.dim_step_context = first.dim_step_context
        self.has_step_context = self.dim_step_context > 0
        self.dim_explorative_latent = first.dim_explorative_latent
        self.num_contacts = first.num_contacts
        self.structured_input = first.structured_input
        self.state_normalizer = None
        self.has_gru = any(member.has_gru for member in self.members)

    def can_drop_privileged(self) -> bool:
        return all(member.can_drop_privileged() for member in self.members)

    def unpack_hidden(self, hidden):
        if not exists(hidden):
            return [None] * self.num_members
        assert isinstance(hidden, (list, tuple)) and len(hidden) == self.num_members
        return list(hidden)

    def init_hidden(self, batch_size: int, *, device = None, dtype = None):
        return [member.init_hidden(batch_size, device = device, dtype = dtype) if member.has_gru else None for member in self.members] if self.has_gru else None

    def reset_hidden(self, hidden, done: Tensor):
        return [member.reset_hidden(h, done) if member.has_gru else None for member, h in zip(self.members, self.unpack_hidden(hidden))] if exists(hidden) else None

    def warmup_hidden(self, past_states: State, past_actions: Tensor, sim_context: Tensor | None = None, *, hidden = None, **kwargs):
        if not self.has_gru:
            return None
        return [member.warmup_hidden(past_states, past_actions, sim_context, hidden = h, **kwargs) if member.has_gru else None for member, h in zip(self.members, self.unpack_hidden(hidden))]

    def step_embed(
        self,
        state_or_obs: State,
        action: Tensor,
        *,
        step_context: State | None = None,
        hidden = None,
        reset: Tensor | None = None,
        mask: Tensor | None = None,
        return_hidden: bool = False
    ):
        embeds, next_hiddens = zip(*(
            member.step_embed(
                state_or_obs, action,
                step_context = step_context,
                hidden = m_h if member.has_gru else None,
                reset = reset,
                mask = mask,
                return_hidden = True
            )
            for member, m_h in zip(self.members, self.unpack_hidden(hidden))
        ))
        mean_embed = reduce(torch.stack(embeds), 'm b d -> b d', 'mean')
        out_hidden = list(next_hiddens) if self.has_gru else None
        return (mean_embed, out_hidden) if return_hidden else mean_embed

    @torch.no_grad()
    def update_ema(self):
        for member in self.members:
            if isinstance(member, LatentWorldModel):
                member.update_ema()
        return self

    def aggregate_predictions(self, preds: Sequence) -> EnsemblePredictions:
        flat_states, inverses = zip(*(flatten_state_with_inverse(p.state) for p in preds))

        stacked_states = torch.stack(flat_states, dim = 0)
        mean_state = inverses[0](stacked_states.mean(dim = 0))
        state_std = reduce(ensemble_std(stacked_states, self.std_eps), 'b d -> b', 'mean')

        mean_terminal = torch.stack([p.terminal for p in preds], dim = 0).mean(dim = 0) if exists(preds[0].terminal) else None

        mean_reward = reward_std = None
        if exists(preds[0].reward):
            stacked_rewards = torch.stack([p.reward for p in preds], dim = 0)
            mean_reward = stacked_rewards.mean(dim = 0)
            reward_std = ensemble_std(stacked_rewards, self.std_eps)

        mean_contacts = torch.stack([p.contacts for p in preds], dim = 0).mean(dim = 0) if exists(preds[0].contacts) else None
        mean_embed = torch.stack([p.embed for p in preds], dim = 0).mean(dim = 0) if exists(preds[0].embed) else None

        epistemic = self.state_uncertainty_weight * state_std
        if exists(reward_std) and self.reward_uncertainty_weight > 0.:
            epistemic = epistemic + self.reward_uncertainty_weight * reward_std

        return EnsemblePredictions(mean_state, mean_terminal, mean_reward, state_std, reward_std, epistemic, mean_contacts, mean_embed)

    def rollout(
        self,
        state: State,
        actions,
        next_states: State,
        sim_context: Tensor | None = None,
        next_terminals: Tensor | None = None,
        next_rewards: Tensor | None = None,
        next_contacts: Tensor | None = None,
        *,
        step_context: State | None = None,
        contact_mask: Tensor | None = None,
        hidden = None,
        past_states: State | None = None,
        past_actions: Tensor | None = None,
        past_step_context: State | None = None,
        past_mask: Tensor | None = None,
        past_episode_starts: Tensor | None = None,
        episode_starts: Tensor | None = None,
        bootstrap_resample: bool | None = None,
        return_hidden: bool = False,
        **kwargs
    ):
        use_bootstrap = default(bootstrap_resample, self.bootstrap_resample) and self.training
        batch, device = batch_size_of(state), actions.device

        member_losses, member_preds, member_step_losses, next_hiddens = [], [], [], []

        for member, m_h in zip(self.members, self.unpack_hidden(hidden)):
            m_s, m_a, m_ns, m_ctx, m_sc, m_nt, m_nr, m_nc, m_cm, m_h, m_ps, m_pa, m_psc, m_pm, m_pes, m_es = maybe_bootstrap(
                use_bootstrap, batch, device,
                state, actions, next_states, sim_context, step_context, next_terminals, next_rewards, next_contacts, contact_mask,
                m_h, past_states, past_actions, past_step_context, past_mask, past_episode_starts, episode_starts
            )
            gru_kw = gru_kwargs(member, m_h, return_hidden, past_states = m_ps, past_actions = m_pa, past_step_context = m_psc, past_mask = m_pm, past_episode_starts = m_pes, episode_starts = m_es)
            res = member.rollout(m_s, m_a, m_ns, sim_context = m_ctx, next_terminals = m_nt, next_rewards = m_nr, next_contacts = m_nc, step_context = m_sc, contact_mask = m_cm, **kwargs, **gru_kw)
            loss, preds, losses, m_nh = res if (gru_kw and return_hidden) else (*res, None)
            member_losses.append(loss)
            member_preds.append(preds)
            member_step_losses.append(losses)
            next_hiddens.append(m_nh)

        out = (torch.stack(member_losses).mean(dim = 0), [self.aggregate_predictions(s) for s in zip(*member_preds)], member_step_losses)
        return (*out, next_hiddens) if return_hidden else out

    def forward(
        self,
        state: State,
        action,
        sim_context: Tensor | None = None,
        next_state: State | None = None,
        next_terminal: Tensor | None = None,
        next_reward: Tensor | None = None,
        next_contacts: Tensor | None = None,
        *,
        step_context: State | None = None,
        contact_mask: Tensor | None = None,
        hidden = None,
        reset: Tensor | None = None,
        return_hidden: bool = False,
        rollout_mode: Literal['mean', 'random'] | None = None,
        bootstrap_resample: bool | None = None,
        **kwargs
    ):
        need_loss = exists(next_state) or exists(next_terminal) or exists(next_reward) or exists(next_contacts)
        hiddens = self.unpack_hidden(hidden)

        if need_loss:
            use_bootstrap = default(bootstrap_resample, self.bootstrap_resample) and self.training
            batch, device = batch_size_of(state), action.device
            member_losses, preds, losses_list, next_hiddens = [], [], [], []

            for member, m_h in zip(self.members, hiddens):
                m_s, m_a, m_ctx, m_sc, m_ns, m_nt, m_nr, m_nc, m_cm, m_h, m_rst = maybe_bootstrap(
                    use_bootstrap, batch, device,
                    state, action, sim_context, step_context, next_state, next_terminal, next_reward, next_contacts, contact_mask, m_h, reset
                )
                gru_kw = gru_kwargs(member, m_h, return_hidden, reset = m_rst)
                res = member(m_s, m_a, m_ctx, m_ns, m_nt, m_nr, m_nc, step_context = m_sc, contact_mask = m_cm, **kwargs, **gru_kw)
                loss, pred, losses, m_nh = res if (gru_kw and return_hidden) else (*res, None)
                member_losses.append(loss)
                preds.append(pred)
                losses_list.append(losses)
                next_hiddens.append(m_nh)

            out = (torch.stack(member_losses).mean(dim = 0), self.aggregate_predictions(preds), losses_list)
            return (*out, next_hiddens) if return_hidden else out

        mode = default(rollout_mode, self.rollout_mode)
        random_idx = int(torch.randint(0, self.num_members, ()).item()) if (mode == 'random' and torch.is_grad_enabled()) else None

        # keep non-selected members' GRU hidden synced under no_grad when sampling a random member

        if exists(random_idx) and not (return_hidden and self.has_gru):
            member, m_h = self.members[random_idx], hiddens[random_idx]
            pred = member(state, action, sim_context, step_context = step_context, **kwargs, **gru_kwargs(member, m_h, False, reset = reset))
            out = EnsemblePredictions(pred.state, pred.terminal, pred.reward, None, None, None, pred.contacts, pred.embed)
            return (out, [None] * self.num_members) if return_hidden else out

        preds, next_hiddens = [], []
        for i, (member, m_h) in enumerate(zip(self.members, hiddens)):
            gru_kw = gru_kwargs(member, m_h, return_hidden, reset = reset)
            with (torch.no_grad() if (exists(random_idx) and i != random_idx) else nullcontext()):
                res = member(state, action, sim_context, step_context = step_context, **kwargs, **gru_kw)
            m_pred, m_nh = res if (gru_kw and return_hidden) else (res, None)
            preds.append(m_pred)
            next_hiddens.append(m_nh)

        if exists(random_idx):
            p = preds[random_idx]
            return EnsemblePredictions(p.state, p.terminal, p.reward, None, None, None, p.contacts, p.embed), next_hiddens

        agg = self.aggregate_predictions(preds)
        return (agg, next_hiddens) if return_hidden else agg
