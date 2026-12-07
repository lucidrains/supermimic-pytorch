from __future__ import annotations
from contextlib import nullcontext
import math
from typing import Callable, NamedTuple

import torch
from torch import Tensor, arange, as_tensor, cat, full, randn, stack, zeros
from torch.nn import Module
import torch.nn.functional as F

from einops import rearrange, repeat
from torch_einops_utils import (
    batched_index_select,
    exclusive_cumprod,
    safe_cat,
    temp_eval,
    tree_map_tensor
)

from supermimic_pytorch.epistemic import RunningUncertaintyNormalizer, ac_trust_gains, epistemic_trust
from supermimic_pytorch.supermimic import (
    State,
    batch_size_of,
    default,
    exists,
    flatten_state,
    repeat_batch
)

# helpers

def repeat_hidden(hidden, num_samples: int):
    return tree_map_tensor(
        lambda tensor: repeat(tensor, 'l b d -> l (b k) d' if tensor.ndim == 3 else 'b ... -> (b k) ...', k = num_samples).contiguous(),
        hidden
    )

def sample_ar1_noise(shape: tuple[int, ...], correlation: float, *, device, dtype) -> Tensor:
    noise = randn(shape, device = device, dtype = dtype)
    if correlation <= 0.:
        return noise

    innovation_scale = math.sqrt(max(0., 1. - correlation ** 2))
    current = noise[:, :, 0]
    steps = [current]

    for step in range(1, shape[2]):
        current = correlation * current + innovation_scale * noise[:, :, step]
        steps.append(current)

    return stack(steps, dim = 2)

# output container

class CEMPlanOutput(NamedTuple):
    actions: Tensor
    full_plan: Tensor
    best_score: Tensor
    advantage: Tensor
    mean_uncertainty: Tensor
    elite_scores: Tensor

# world-model CEM planner with AC-Trust pessimism and epistemic UCB exploration

class WorldModelCEM(Module):
    def __init__(
        self,
        dim_action: int,
        *,
        horizon: int = 16,
        num_samples: int = 64,
        num_elites: int = 8,
        num_iters: int = 2,
        discount_factor: float = 0.985,
        temperature: float = 2.,
        action_bounds: tuple[float, float] = (-1., 1.),
        ar_correlation: float = 0.72,
        init_std: float = 0.55,
        min_std: float = 0.04,
        max_std: float = 0.50,
        num_actor_proposals: int = 8,
        actor_noise_std: float = 0.25,
        epistemic_margin: float = 2.5,
        uncertainty_tanh_scale: float = 2.5,
        sigma_ref_ema_decay: float = 0.95,
        sigma_ref_init: float = 1.,
        score_std_eps: float = 1e-3,
        eps: float = 1e-4
    ):
        super().__init__()
        action_low, action_high = action_bounds
        assert dim_action >= 1 and horizon >= 1 and num_samples >= 2 and num_elites >= 1 and num_iters >= 1 and action_high > action_low

        self.dim_action = dim_action
        self.horizon = horizon
        self.num_samples = num_samples
        self.num_elites = min(num_elites, num_samples)
        self.num_iters = num_iters
        self.discount_factor = discount_factor
        self.temperature = temperature
        self.action_low = action_low
        self.action_high = action_high
        self.action_center = 0.5 * (action_low + action_high)
        self.ar_correlation = ar_correlation
        self.init_std = init_std
        self.min_std = min_std
        self.max_std = max_std
        self.num_actor_proposals = num_actor_proposals
        self.actor_noise_std = actor_noise_std
        self.epistemic_margin = epistemic_margin
        self.uncertainty_tanh_scale = uncertainty_tanh_scale
        self.score_std_eps = score_std_eps
        self.eps = eps

        self.uncertainty_normalizer = RunningUncertaintyNormalizer(ema_decay = sigma_ref_ema_decay, init_ref = sigma_ref_init, eps = eps)
        self.prev_mean: Tensor | None = None

    @property
    def sigma_ref(self) -> Tensor:
        return self.uncertainty_normalizer.sigma_ref

    @torch.no_grad()
    def update_sigma_ref(self, uncertainty: Tensor) -> Tensor:
        return self.uncertainty_normalizer.update(uncertainty, use_median = False)

    def reset_warmstart(self, done_mask: Tensor | None = None):
        if not exists(self.prev_mean):
            return
        if not exists(done_mask):
            self.prev_mean = None
            return

        done_mask = done_mask.to(device = self.prev_mean.device, dtype = torch.bool)
        if done_mask.shape[0] == self.prev_mean.shape[0]:
            self.prev_mean[done_mask] = self.action_center

    def step_world_model(
        self,
        world_model: Module,
        state: State,
        action: Tensor,
        *,
        sim_context: Tensor | None = None,
        hidden = None,
        step_fn: Callable | None = None
    ):
        if exists(step_fn):
            output = step_fn(state, action)
            return (*output, hidden) if len(output) == 4 else output

        has_gru = bool(getattr(world_model, 'has_gru', False))
        gru_kwargs = dict(hidden = hidden, return_hidden = True) if has_gru else dict()
        result = world_model(state, action, sim_context, **gru_kwargs)
        prediction, next_hidden = result if has_gru else (result, None)

        epistemic = default(getattr(prediction, 'epistemic_uncertainty', None), getattr(prediction, 'epistemic', None))
        epistemic = default(epistemic, action.new_zeros(action.shape[0]))
        return prediction.state, prediction.reward, prediction.terminal, epistemic, next_hidden

    @torch.no_grad()
    def rollout_actor(
        self,
        world_model: Module,
        actor: Module,
        initial_state: State,
        num_proposals: int,
        horizon: int,
        *,
        goal: Tensor | None = None,
        sim_context: Tensor | None = None,
        hidden = None,
        step_fn: Callable | None = None
    ) -> Tensor:
        batch_size = batch_size_of(initial_state)
        flat_state = flatten_state(initial_state)
        device, dtype = flat_state.device, flat_state.dtype

        state = repeat_batch(initial_state, num_proposals)
        expanded_goal = repeat_batch(goal, num_proposals) if exists(goal) else None
        expanded_context = repeat_batch(sim_context, num_proposals) if exists(sim_context) else None
        expanded_hidden = repeat_hidden(hidden, num_proposals)

        actor_kwargs = {key: value for key, value in dict(goal = expanded_goal, sim_context = expanded_context).items() if exists(value)}

        noise = sample_ar1_noise((batch_size, num_proposals, horizon, self.dim_action), self.ar_correlation, device = device, dtype = dtype) * self.actor_noise_std
        noise[:, 0] = 0.

        planned_actions = []
        for step in range(horizon):
            actor_output = actor(state, **actor_kwargs)
            mean_action = actor_output[0] if isinstance(actor_output, tuple) else actor_output
            mean_action = rearrange(mean_action, '(b k) d -> b k d', b = batch_size)

            action = (mean_action + noise[:, :, step]).clamp(self.action_low, self.action_high)
            planned_actions.append(action)

            state, _, _, _, expanded_hidden = self.step_world_model(
                world_model, state, rearrange(action, 'b k d -> (b k) d'),
                sim_context = expanded_context, hidden = expanded_hidden, step_fn = step_fn
            )

        return stack(planned_actions, dim = 2)

    @torch.no_grad()
    def evaluate(
        self,
        world_model: Module,
        initial_state: State,
        action_sequences: Tensor,
        *,
        critic: Module | None = None,
        reward_fn: Callable | None = None,
        goal: Tensor | None = None,
        sim_context: Tensor | None = None,
        hidden = None,
        beta_explore: Tensor | float = 0.,
        lambda_pess: Tensor | float = 0.,
        sigma_ref: Tensor | float | None = None,
        step_fn: Callable | None = None
    ) -> tuple[Tensor, Tensor]:
        batch_size, num_candidates, horizon, dim_action = action_sequences.shape
        total_candidates = batch_size * num_candidates
        device, dtype = action_sequences.device, action_sequences.dtype

        state = repeat_batch(initial_state, num_candidates)
        expanded_context = repeat_batch(sim_context, num_candidates) if exists(sim_context) else None
        expanded_hidden = repeat_hidden(hidden, num_candidates)

        step_rewards, step_uncertainties, step_terminals = [], [], []
        for step in range(horizon):
            action = rearrange(action_sequences[:, :, step], 'b k d -> (b k) d')
            next_state, pred_reward, pred_terminal, uncertainty, expanded_hidden = self.step_world_model(
                world_model, state, action, sim_context = expanded_context, hidden = expanded_hidden, step_fn = step_fn
            )

            reward = reward_fn(state, action, next_state) if exists(reward_fn) else pred_reward
            assert exists(reward), 'Either `reward_fn` must be provided or `world_model` must predict rewards.'

            step_rewards.append(reward.reshape(total_candidates))
            step_uncertainties.append(uncertainty.reshape(total_candidates))
            terminal = pred_terminal.reshape(total_candidates).clamp(0., 1.) if exists(pred_terminal) else zeros(total_candidates, device = device, dtype = dtype)
            step_terminals.append(terminal)
            state = next_state

        rewards = stack(step_rewards, dim = 1)
        ref_scale = default(sigma_ref, default(getattr(world_model, 'sigma_ref', None), self.sigma_ref))
        uncertainty_ratios = stack(step_uncertainties, dim = 1) / as_tensor(ref_scale, device = device, dtype = dtype).detach().clamp_min(self.eps)

        survivals = 1. - stack(step_terminals, dim = 1)
        alive = exclusive_cumprod(survivals, dim = 1)
        final_alive = alive[:, -1] * survivals[:, -1]

        neutral_action = full((batch_size, dim_action), self.action_center, device = device, dtype = dtype)
        if exists(reward_fn):
            initial_reward = reward_fn(initial_state, neutral_action, initial_state)
        else:
            initial_reward = self.step_world_model(world_model, initial_state, neutral_action, sim_context = sim_context, hidden = hidden, step_fn = step_fn)[1]

        base_reward = repeat(initial_reward.reshape(batch_size), 'b -> (b k)', k = num_candidates) if exists(initial_reward) else zeros(total_candidates, device = device, dtype = dtype)

        pessimism = as_tensor(lambda_pess, device = device, dtype = dtype)
        if pessimism.ndim > 0:
            pessimism = repeat(pessimism.reshape(-1), 'b -> (b k) 1', k = num_candidates)

        exploration = as_tensor(beta_explore, device = device, dtype = dtype)
        if exploration.ndim > 0:
            exploration = repeat(exploration.reshape(-1), 'b -> (b k) 1', k = num_candidates)

        trust = epistemic_trust(uncertainty_ratios, pessimism, margin = self.epistemic_margin, cumulative = True, detach = True)
        step_values = ac_trust_gains(rewards, base_reward, trust) + exploration * torch.tanh(uncertainty_ratios / self.uncertainty_tanh_scale)

        discounts = self.discount_factor ** arange(horizon, device = device, dtype = dtype)
        total_scores = (discounts * alive * step_values).sum(dim = 1)

        if exists(critic):
            base_critic_kwargs = {key: value for key, value in dict(goal = goal, sim_context = sim_context).items() if exists(value)}
            end_critic_kwargs = {key: repeat_batch(value, num_candidates) for key, value in base_critic_kwargs.items()}

            initial_value = critic(initial_state, **base_critic_kwargs).reshape(batch_size)
            final_value = critic(state, **end_critic_kwargs).reshape(total_candidates)
            base_value = repeat(initial_value, 'b -> (b k)', k = num_candidates)

            total_scores = total_scores + (self.discount_factor ** horizon) * final_alive * ac_trust_gains(final_value, base_value, trust[:, -1])

        scores = rearrange(total_scores, '(b k) -> b k', b = batch_size)
        mean_uncertainties = rearrange(uncertainty_ratios.mean(dim = 1), '(b k) -> b k', b = batch_size)
        return scores, mean_uncertainties

    def fit_elites(self, candidates: Tensor, scores: Tensor, mean_uncertainties: Tensor, num_elites: int):
        elite_scores, elite_indices = torch.topk(scores, k = num_elites, dim = 1)
        elites = batched_index_select(candidates, elite_indices, dim = 1)
        elite_uncertainties = batched_index_select(mean_uncertainties, elite_indices, dim = 1)

        score_std = elite_scores.std(dim = 1, unbiased = False, keepdim = True).clamp_min(self.score_std_eps)
        elite_weights = F.softmax(self.temperature * (elite_scores - elite_scores[:, :1]) / score_std, dim = 1)
        elite_weights = rearrange(elite_weights, 'b e -> b e 1 1')

        mean = (elite_weights * elites).sum(dim = 1)
        variance = (elite_weights * (elites - mean.unsqueeze(1)).pow(2)).sum(dim = 1)
        std = variance.clamp(self.min_std ** 2, self.max_std ** 2).sqrt()
        return elites, elite_scores, elite_uncertainties, mean, std

    @torch.no_grad()
    def plan(
        self,
        world_model: Module,
        state: State,
        *,
        actor: Module | None = None,
        critic: Module | None = None,
        reward_fn: Callable[[State, Tensor, State], Tensor] | None = None,
        goal: Tensor | None = None,
        sim_context: Tensor | None = None,
        hidden = None,
        beta_explore: Tensor | float = 0.,
        lambda_pess: Tensor | float = 0.,
        use_warmstart: bool = True,
        commit_steps: int = 1,
        elitist_margin: float = 0.,
        horizon: int | None = None,
        num_samples: int | None = None,
        num_iters: int | None = None,
        sigma_ref: Tensor | float | None = None,
        step_fn: Callable | None = None
    ) -> CEMPlanOutput:
        with temp_eval(world_model), (temp_eval(actor) if exists(actor) else nullcontext()), (temp_eval(critic) if exists(critic) else nullcontext()):
            batch_size = batch_size_of(state)
            flat_state = flatten_state(state)
            device, dtype = flat_state.device, flat_state.dtype

            horizon = default(horizon, self.horizon)
            num_samples = default(num_samples, self.num_samples)
            num_iters = default(num_iters, self.num_iters)
            assert horizon >= 1 and num_samples >= 2 and num_iters >= 1 and commit_steps >= 1
            num_elites = min(self.num_elites, num_samples)

            # 1. initial proposals: optional closed-loop actor rollouts + warm-started AR(1) samples
            num_actor = min(self.num_actor_proposals, num_samples - 1) if exists(actor) else 0
            actor_proposals = self.rollout_actor(
                world_model, actor, state, num_actor, horizon,
                goal = goal, sim_context = sim_context, hidden = hidden, step_fn = step_fn
            ) if num_actor > 0 else None
            actor_plan = actor_proposals[:, 0] if exists(actor_proposals) else None

            warmstart_base = default(actor_plan, full((batch_size, horizon, self.dim_action), self.action_center, device = device, dtype = dtype))
            if use_warmstart and exists(self.prev_mean) and self.prev_mean.shape == (batch_size, horizon, self.dim_action):
                warmstart_base = self.prev_mean.to(device = device, dtype = dtype)

            num_warmstart = num_samples - num_actor
            init_noise = sample_ar1_noise((batch_size, num_warmstart, horizon, self.dim_action), self.ar_correlation, device = device, dtype = dtype) * self.init_std
            warmstart_proposals = (warmstart_base.unsqueeze(1) + init_noise).clamp(self.action_low, self.action_high)
            warmstart_proposals[:, 0] = warmstart_base

            # 2. score initial population and fit initial elites
            candidates = safe_cat((actor_proposals, warmstart_proposals), dim = 1)
            scores, mean_uncertainties = self.evaluate(
                world_model, state, candidates,
                critic = critic, reward_fn = reward_fn, goal = goal, sim_context = sim_context,
                hidden = hidden, beta_explore = beta_explore, lambda_pess = lambda_pess,
                sigma_ref = sigma_ref, step_fn = step_fn
            )
            actor_score = scores[:, 0] if exists(actor_plan) else scores.mean(dim = 1)
            actor_uncertainty = mean_uncertainties[:, 0] if exists(actor_plan) else mean_uncertainties.mean(dim = 1)
            elites, elite_scores, elite_uncertainties, mean, std = self.fit_elites(candidates, scores, mean_uncertainties, num_elites)

            # 3. iterative CEM refinement
            for _ in range(num_iters - 1):
                noise = sample_ar1_noise((batch_size, num_samples, horizon, self.dim_action), self.ar_correlation, device = device, dtype = dtype)
                sampled_actions = (mean.unsqueeze(1) + std.unsqueeze(1) * noise).clamp(self.action_low, self.action_high)
                candidates = safe_cat((elites, actor_plan.unsqueeze(1) if exists(actor_plan) else None, sampled_actions), dim = 1)

                scores, mean_uncertainties = self.evaluate(
                    world_model, state, candidates,
                    critic = critic, reward_fn = reward_fn, goal = goal, sim_context = sim_context,
                    hidden = hidden, beta_explore = beta_explore, lambda_pess = lambda_pess,
                    sigma_ref = sigma_ref, step_fn = step_fn
                )
                elites, elite_scores, elite_uncertainties, mean, std = self.fit_elites(candidates, scores, mean_uncertainties, num_elites)

            # 4. select plan (with optional elitist fallback to deterministic actor) and shift warmstart
            best_score = elite_scores[:, 0]
            best_plan = elites[:, 0]
            best_uncertainty = elite_uncertainties[:, 0]
            advantage = best_score - actor_score

            if exists(actor_plan) and elitist_margin > 0.:
                use_cem = advantage > elitist_margin
                chosen_plan = torch.where(rearrange(use_cem, 'b -> b 1 1'), best_plan, actor_plan)
                chosen_uncertainty = torch.where(use_cem, best_uncertainty, actor_uncertainty)
            else:
                chosen_plan = best_plan
                chosen_uncertainty = best_uncertainty

            if use_warmstart:
                shift = min(commit_steps, horizon)
                tail = repeat(best_plan[:, -1:], 'b 1 d -> b s d', s = shift)
                self.prev_mean = cat((best_plan[:, shift:], tail), dim = 1).detach()

            return CEMPlanOutput(
                actions = chosen_plan[:, :commit_steps].clamp(self.action_low, self.action_high),
                full_plan = chosen_plan.clamp(self.action_low, self.action_high),
                best_score = best_score,
                advantage = advantage,
                mean_uncertainty = chosen_uncertainty,
                elite_scores = elite_scores
            )
