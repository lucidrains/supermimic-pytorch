# /// script
# requires-python = ">= 3.10"
# dependencies = [
#     "supermimic-pytorch",
#     "memmap-replay-buffer>=0.3.0",
#     "gym-pusht>=0.1.8",
#     "ema-pytorch>=0.8.3",
#     "einops>=0.8.1",
#     "fire",
#     "imageio[ffmpeg]",
#     "matplotlib",
#     "numpy",
#     "pillow",
# ]
# ///

"""
Self-contained PushT-2D training script for SuperMimic with world-model epistemic
uncertainty conditioning (ZERO CEM during training).
"""

from __future__ import annotations

import copy, json, math, os, time
from pathlib import Path

os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')

import fire
import gymnasium as gym
import gym_pusht  # noqa: F401
import imageio.v2 as imageio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import torch
from torch import Tensor, arange, as_tensor, cat, full, randn_like, stack, tensor, zeros
from torch.nn import Linear, Module, ModuleList, Parameter, RMSNorm, Sequential, SiLU, init
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_, clip_grad_value_
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from einops import einsum, rearrange, repeat
from ema_pytorch import EMA
from memmap_replay_buffer import StreamReplayBuffer
from torch_einops_utils import freeze, frozen, log_table, temp_eval

from supermimic_pytorch import (
    Critic,
    EpistemicConditioner,
    FiLM,
    RunningUncertaintyNormalizer,
    ac_trust_gains,
    ac_trust_rewards,
    beta_aware_td_weights,
    epistemic_trust,
    median_clip_rollout_losses,
    telescoping_lambda_return
)
from supermimic_pytorch.supermimic import default, exists

# PushT geometry and 8D state: [agent_x, agent_y, vel_x, vel_y, cog_x, cog_y, cos_theta, sin_theta]

DIM_STATE, DIM_KINEMATIC, DIM_ACTION = 8, 12, 2
ARENA_HALF, ARENA_MIN, ARENA_MAX = 256., 18., 494.
ACTION_SCALE, VEL_NORM = 64., 400.

BLOCK_CORNERS = np.array([
    [-60., 0.], [60., 0.], [60., 30.], [-60., 30.],
    [-15., 30.], [15., 30.], [15., 120.], [-15., 120.]
], dtype = np.float32)
REL_CORNERS = BLOCK_CORNERS - np.array([0., 45.], dtype = np.float32)

_GOAL_COS, _GOAL_SIN = math.cos(math.pi / 4.), math.sin(math.pi / 4.)
GOAL_KEYPOINTS = np.stack((
    256. + _GOAL_COS * BLOCK_CORNERS[:, 0] - _GOAL_SIN * BLOCK_CORNERS[:, 1],
    256. + _GOAL_SIN * BLOCK_CORNERS[:, 0] + _GOAL_COS * BLOCK_CORNERS[:, 1]
), axis = -1).astype(np.float32)

# helpers

def divisible_by(num: int, den: int) -> bool:
    return (num % den) == 0

def unit_angle(state: Tensor) -> Tensor:
    return F.normalize(state[..., 6:8], dim = -1, eps = 1e-4)

def project_angle(state: Tensor) -> Tensor:
    return cat((state[..., :6], unit_angle(state)), dim = -1)

def rotate_2d(vectors: Tensor, unit_cs: Tensor, *, inverse: bool = False) -> Tensor:
    cos_a, sin_a = unit_cs[..., 0:1], unit_cs[..., 1:2]
    vx, vy = vectors[..., 0:1], vectors[..., 1:2]
    if inverse:
        return cat((cos_a * vx + sin_a * vy, -sin_a * vx + cos_a * vy), dim = -1)
    return cat((cos_a * vx - sin_a * vy, sin_a * vx + cos_a * vy), dim = -1)

def encode_kinematics(state: Tensor) -> Tensor:
    unit_cs = unit_angle(state)
    rel_body = rotate_2d(state[..., 0:2] - state[..., 4:6], unit_cs, inverse = True)
    vel_body = rotate_2d(state[..., 2:4], unit_cs, inverse = True)
    return cat((state, rel_body, vel_body), dim = -1)

def object_goal_reward(state: Tensor) -> Tensor:
    block_cog = (state[..., 4:6] + 1.) * ARENA_HALF
    rel = as_tensor(REL_CORNERS, device = state.device, dtype = state.dtype)
    goal = as_tensor(GOAL_KEYPOINTS, device = state.device, dtype = state.dtype)
    keypoints = block_cog.unsqueeze(-2) + rotate_2d(rel, unit_angle(state).unsqueeze(-2))
    rmse = (keypoints - goal).pow(2).sum(dim = -1).mean(dim = -1).clamp_min(1e-6).sqrt()
    return 0.45 * torch.exp(-rmse / 120.) + 0.35 * torch.exp(-rmse / 35.) + 0.20 * torch.exp(-rmse / 10.)

def ar1_step(noise: Tensor, correlation: float) -> Tensor:
    return correlation * noise + math.sqrt(max(0., 1. - correlation ** 2)) * randn_like(noise)

def epistemic_std(member_deltas: Tensor) -> Tensor:
    return member_deltas.var(dim = 0, unbiased = True).clamp_min(1e-10).sqrt().mean(dim = -1)

def state_window(batch: dict[str, Tensor]) -> Tensor:
    return cat((batch['state'], batch['next_state'][:, -1:]), dim = 1)

def optim_step(loss: Tensor, opt: AdamW, module: Module, *, max_norm: float = 1., max_value: float | None = None, sched = None, ema = None):
    opt.zero_grad(set_to_none = True)
    loss.backward()
    clip_grad_norm_(module.parameters(), max_norm)
    if exists(max_value):
        clip_grad_value_(module.parameters(), max_value)
    opt.step()
    if exists(sched):
        sched.step()
    if exists(ema):
        ema.update()

def make_heldout_states(num_states: int = 64, seed: int = 999_999) -> np.ndarray:
    rng = np.random.default_rng(seed)
    agent = rng.integers(50, 450, size = (num_states, 2)).astype(np.float32)
    block = rng.integers(100, 400, size = (num_states, 2)).astype(np.float32)
    angle = rng.uniform(-math.pi, math.pi, size = (num_states, 1)).astype(np.float32)
    return np.concatenate((agent, block, angle), axis = -1)

# vectorized gym-pusht environment

def pack_env_state(env) -> np.ndarray:
    base = env.unwrapped
    agent_pos = np.asarray(base.agent.position, dtype = np.float32) / ARENA_HALF - 1.
    agent_vel = np.asarray(base.agent.velocity, dtype = np.float32) / VEL_NORM
    block_cog = np.asarray(base.block.local_to_world(base.block.center_of_gravity), dtype = np.float32) / ARENA_HALF - 1.
    theta = float(base.block.angle)
    return np.array([*agent_pos, *agent_vel, *block_cog, math.cos(theta), math.sin(theta)], dtype = np.float32)

class PushTVectorEnv:
    def __init__(self, num_envs: int, *, max_episode_steps: int = 150, gamma: float = 0.985, auto_reset: bool = True, render_mode: str | None = None):
        self.num_envs = num_envs
        self.absorbing_bonus = gamma / (1. - gamma)
        self.auto_reset = auto_reset
        self.envs = [gym.make('gym_pusht/PushT-v0', obs_type = 'state', render_mode = render_mode, max_episode_steps = max_episode_steps) for _ in range(num_envs)]
        self.states = zeros((num_envs, DIM_STATE))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        for env in self.envs:
            env.close()

    def coverages(self) -> Tensor:
        return tensor([float(env.unwrapped._get_coverage()) for env in self.envs], dtype = torch.float32)

    def reset(self, seed: int | None = None, reset_to_state: np.ndarray | None = None) -> Tensor:
        packed = []
        for idx, env in enumerate(self.envs):
            env.reset(
                seed = (seed + idx) if exists(seed) else None,
                options = dict(reset_to_state = reset_to_state[idx].tolist()) if exists(reset_to_state) else None
            )
            packed.append(pack_env_state(env))
        self.states = as_tensor(np.stack(packed), dtype = torch.float32)
        return self.states.clone()

    @torch.no_grad()
    def step(self, actions: Tensor):
        actions_np = actions.detach().cpu().clamp(-1., 1.).numpy()
        prev_states = self.states
        next_list, term_list, done_list, cov_list, post_list = [], [], [], [], []

        for idx, env in enumerate(self.envs):
            target_px = np.clip(np.asarray(env.unwrapped.agent.position, dtype = np.float32) + ACTION_SCALE * actions_np[idx], ARENA_MIN, ARENA_MAX)
            _, _, term, trunc, info = env.step(target_px)
            next_state = pack_env_state(env)
            is_done = bool(term or trunc)

            next_list.append(next_state)
            term_list.append(float(term))
            done_list.append(is_done)
            cov_list.append(float(info['coverage']))

            if self.auto_reset and is_done:
                env.reset()
                post_list.append(pack_env_state(env))
            else:
                post_list.append(next_state)

        next_states = as_tensor(np.stack(next_list), dtype = torch.float32)
        terminals = tensor(term_list, dtype = torch.float32)
        dones = tensor(done_list, dtype = torch.bool)
        coverages = tensor(cov_list, dtype = torch.float32)
        block_moved = (next_states[:, 4:8] - prev_states[:, 4:8]).pow(2).sum(dim = -1) > 1e-6

        reward_step = object_goal_reward(next_states)
        reward_rl = reward_step + terminals * self.absorbing_bonus
        self.states = as_tensor(np.stack(post_list), dtype = torch.float32)
        return next_states, reward_step, reward_rl, terminals, dones, dict(coverage = coverages, block_moved = block_moved)

    def render_frames(self, size: int = 160) -> np.ndarray:
        return np.stack([np.asarray(Image.fromarray(env.render()).resize((size, size), Image.Resampling.BILINEAR)) for env in self.envs])

# SE(2) equivariant GLU-gated randomized-prior ensemble world model

class EnsembleLinear(Module):
    def __init__(self, num_members: int, dim_in: int, dim_out: int):
        super().__init__()
        self.weight = Parameter(torch.empty(num_members, dim_in, dim_out))
        self.bias = Parameter(zeros(num_members, 1, dim_out))
        for member in range(num_members):
            init.kaiming_uniform_(self.weight[member].T, a = math.sqrt(5))

    def forward(self, x: Tensor) -> Tensor:
        return einsum(x, self.weight, 'm b i, m i o -> m b o') + self.bias

class EnsembleLayerNorm(Module):
    def __init__(self, num_members: int, dim: int, eps: float = 1e-5):
        super().__init__()
        self.dim, self.eps = dim, eps
        self.weight = Parameter(torch.ones(num_members, 1, dim))
        self.bias = Parameter(zeros(num_members, 1, dim))

    def forward(self, x: Tensor) -> Tensor:
        return F.layer_norm(x, (self.dim,), eps = self.eps) * self.weight + self.bias

class PushTWorldModel(Module):
    def __init__(
        self,
        *,
        num_members: int = 4,
        dim_hidden: int = 256,
        dim_prior_hidden: int = 64,
        prior_scale: float = 0.25,
        rollout_loss_decay: float = 0.90,
        state_noise_scale: float = 0.005,
        reward_loss_weight: float = 0.5,
        terminal_loss_weight: float = 0.5,
        gate_loss_weight: float = 0.05,
        sigma_ref_ema_decay: float = 0.95,
        sigma_ref_init: float = 0.20,
        max_delta_theta: float = 1.5,
        terminal_bias_init: float = -4.,
        min_angle_std: float = 0.015,
        gate_rel_thresh: float = 0.05,
        gate_angle_thresh: float = 0.002
    ):
        super().__init__()
        dim_in, dim_delta = 16, 7
        self.num_members = num_members
        self.prior_scale = prior_scale
        self.rollout_loss_decay = rollout_loss_decay
        self.state_noise_scale = state_noise_scale
        self.reward_loss_weight = reward_loss_weight
        self.terminal_loss_weight = terminal_loss_weight
        self.gate_loss_weight = gate_loss_weight
        self.max_delta_theta = max_delta_theta
        self.min_angle_std = min_angle_std
        self.gate_rel_thresh = gate_rel_thresh
        self.gate_angle_thresh = gate_angle_thresh

        self.in_net = Sequential(EnsembleLinear(num_members, dim_in, dim_hidden), EnsembleLayerNorm(num_members, dim_hidden), SiLU())
        self.res_blocks = ModuleList([Sequential(EnsembleLinear(num_members, dim_hidden, dim_hidden), EnsembleLayerNorm(num_members, dim_hidden), SiLU()) for _ in range(2)])

        self.to_state = EnsembleLinear(num_members, dim_hidden, dim_delta * 2)
        self.to_reward = EnsembleLinear(num_members, dim_hidden, 1)
        self.to_terminal = EnsembleLinear(num_members, dim_hidden, 1)
        init.zeros_(self.to_state.weight)
        init.zeros_(self.to_state.bias)
        init.constant_(self.to_terminal.bias, terminal_bias_init)

        self.prior = Sequential(EnsembleLinear(num_members, dim_in, dim_prior_hidden), SiLU(), EnsembleLinear(num_members, dim_prior_hidden, dim_delta))
        freeze(self.prior)

        self.uncertainty_normalizer = RunningUncertaintyNormalizer(ema_decay = sigma_ref_ema_decay, init_ref = sigma_ref_init, eps = 1e-3)
        self.register_buffer('delta_std', torch.ones(DIM_STATE))
        self.register_buffer('delta7_std', tensor([0.06, 0.06, 0.25, 0.25, 0.015, 0.015, 0.035]))

    @property
    def sigma_ref(self) -> Tensor:
        return self.uncertainty_normalizer.sigma_ref

    @torch.no_grad()
    def set_delta_std(self, delta_std: Tensor):
        delta_std = delta_std.to(self.delta_std)
        self.delta_std.copy_(delta_std)
        angle_std = (0.5 * delta_std[6:8].pow(2).sum()).sqrt().clamp_min(self.min_angle_std)
        self.delta7_std.copy_(cat((delta_std[:6], angle_std.unsqueeze(0))))

    def step_members(self, state: Tensor, action: Tensor):
        unit_cs = unit_angle(state)
        body_rel = rotate_2d(state[..., 0:2] - state[..., 4:6], unit_cs, inverse = True)
        body_vel = rotate_2d(state[..., 2:4], unit_cs, inverse = True)
        body_act = rotate_2d(action, unit_cs, inverse = True)
        features = cat((body_rel, body_vel, body_act, state[..., :6], unit_cs, action), dim = -1)

        hidden = self.in_net(features)
        for block in self.res_blocks:
            hidden = hidden + block(hidden)

        delta_value, gate_logits = self.to_state(hidden).chunk(2, dim = -1)
        delta_norm = torch.sigmoid(gate_logits) * (delta_value + self.prior(features) * self.prior_scale)
        delta_raw = delta_norm * self.delta7_std

        next_cog = state[..., 4:6] + rotate_2d(delta_raw[..., 4:6], unit_cs)
        delta_theta = delta_raw[..., 6:7].clamp(-self.max_delta_theta, self.max_delta_theta)
        next_cs = F.normalize(rotate_2d(unit_cs, cat((delta_theta.cos(), delta_theta.sin()), dim = -1)), dim = -1, eps = 1e-4)

        next_state = cat((state[..., :4] + delta_raw[..., :4], next_cog, next_cs), dim = -1)
        return next_state, delta_norm, self.to_reward(hidden).squeeze(-1), self.to_terminal(hidden).squeeze(-1), gate_logits

    def step_imagine(self, state: Tensor, action: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        next_states, delta_norms, rewards, term_logits, _ = self.step_members(
            repeat(state, 'b d -> m b d', m = self.num_members),
            repeat(action, 'b d -> m b d', m = self.num_members)
        )
        return project_angle(next_states.mean(dim = 0)), rewards.mean(dim = 0).clamp(0., 1.), torch.sigmoid(term_logits).mean(dim = 0), epistemic_std(delta_norms)

    def train_loss(self, states: Tensor, actions: Tensor, next_states: Tensor, rewards: Tensor, terminals: Tensor) -> Tensor:
        batch_size, horizon, _ = states.shape
        boot_idx = torch.randint(0, batch_size, (self.num_members, batch_size), device = states.device)

        cur_state = states[:, 0][boot_idx]
        if self.state_noise_scale > 0.:
            cur_state = project_angle(cur_state + randn_like(cur_state) * self.state_noise_scale)

        boot_actions, boot_next, boot_rewards, boot_terms = actions[boot_idx], next_states[boot_idx], rewards[boot_idx], terminals[boot_idx]
        step_weights = self.rollout_loss_decay ** arange(horizon, device = states.device, dtype = states.dtype)
        step_weights = step_weights * (horizon / step_weights.sum())
        inv_scale = 1. / self.delta_std.clamp_min(1e-4)

        total_loss = cur_state.new_zeros(())
        for step in range(horizon):
            pred_next, _, pred_reward, pred_term_logit, gate_logits = self.step_members(cur_state, boot_actions[:, :, step])
            target_next = boot_next[:, :, step]

            moved_agent = (target_next[..., :4] - cur_state[..., :4]).abs() > self.gate_rel_thresh * self.delta7_std[:4]
            moved_cog = rotate_2d(target_next[..., 4:6] - cur_state[..., 4:6], unit_angle(cur_state), inverse = True).abs() > self.gate_rel_thresh * self.delta7_std[4:6]
            moved_angle = (target_next[..., 6:8] - cur_state[..., 6:8]).norm(dim = -1, keepdim = True) > self.gate_angle_thresh
            gate_targets = cat((moved_agent, moved_cog, moved_angle), dim = -1).float()

            step_loss = (
                ((pred_next - target_next) * inv_scale).pow(2).mean()
                + self.reward_loss_weight * F.mse_loss(pred_reward, boot_rewards[:, :, step])
                + self.terminal_loss_weight * F.binary_cross_entropy_with_logits(pred_term_logit, boot_terms[:, :, step])
                + self.gate_loss_weight * F.binary_cross_entropy_with_logits(gate_logits, gate_targets)
            )
            total_loss = total_loss + step_weights[step] * step_loss
            cur_state = pred_next

        with torch.no_grad():
            eval_state = repeat(states[:, 0], 'b d -> m b d', m = self.num_members)
            sigmas = []
            for step in range(min(horizon, 2)):
                eval_state, delta_norms, _, _, _ = self.step_members(eval_state, repeat(actions[:, step], 'b d -> m b d', m = self.num_members))
                sigmas.append(epistemic_std(delta_norms))
            self.uncertainty_normalizer.update(stack(sigmas), use_median = False)

        return total_loss / horizon

# beta-conditioned FiLM actor and shared twin critic

class FiLMNormLayer(Module):
    def __init__(self, dim_in: int, dim_out: int, dim_cond: int):
        super().__init__()
        self.proj = Linear(dim_in, dim_out)
        self.norm = RMSNorm(dim_out)
        self.film = FiLM(dim_out, dim_cond)

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        return F.silu(self.film(self.norm(self.proj(x)), cond))

class BetaPushTActor(Module):
    def __init__(self, conditioner: EpistemicConditioner, *, dim_state: int = DIM_KINEMATIC, dim_action: int = DIM_ACTION, dim_hidden: int = 256, depth: int = 3, default_beta: float = -0.75):
        super().__init__()
        self.conditioner = conditioner
        self.dim_action = dim_action
        self.default_beta = default_beta

        dims = [dim_state + conditioner.dim_out] + [dim_hidden] * depth
        self.layers = ModuleList([FiLMNormLayer(dims[i], dims[i + 1], conditioner.dim_out) for i in range(depth)])
        self.to_out = Linear(dim_hidden, dim_action)
        init.orthogonal_(self.to_out.weight, gain = 0.01)
        init.zeros_(self.to_out.bias)

    def forward(self, state: Tensor, beta: Tensor | float | None = None, *, beta_embed: Tensor | None = None, return_pre_tanh: bool = False):
        if not exists(beta_embed):
            beta_tensor = as_tensor(default(beta, self.default_beta), device = state.device, dtype = state.dtype)
            if beta_tensor.ndim == 0:
                beta_tensor = beta_tensor.expand(*state.shape[:-1])
            beta_embed = self.conditioner(beta_tensor)

        hidden = cat((encode_kinematics(state), beta_embed), dim = -1)
        for layer in self.layers:
            hidden = layer(hidden, beta_embed)

        pre_tanh = self.to_out(hidden)
        return (pre_tanh.tanh(), pre_tanh) if return_pre_tanh else pre_tanh.tanh()

class SharedTwinCritic(Module):
    def __init__(self, *, dim_state: int = DIM_KINEMATIC, dim_hidden: int = 256, pessimism_beta: float = 0.75, huber_beta: float = 5., ema_decay: float = 0.97):
        super().__init__()
        self.pessimism_beta = pessimism_beta
        self.huber_beta = huber_beta

        self.critics = ModuleList([
            Critic(dim_state = dim_state, dim_goal = 0, dim_sim_context = 0, dim_hiddens = (dim_hidden, dim_hidden), activation = SiLU(), normed_mlp = True)
            for _ in range(2)
        ])
        self.ema = EMA(self.critics, beta = ema_decay, include_online_model = False, update_after_step = 0, update_every = 1)
        freeze(self.ema.ema_model)
        self.ema.ema_model.eval()

    def value(self, states: Tensor, *, use_target: bool = True, pessimistic: bool = True) -> Tensor:
        kinematics = encode_kinematics(states)
        critics = self.ema.ema_model if use_target else self.critics
        v1, v2 = (critic(kinematics) for critic in critics)
        penalty = self.pessimism_beta * 0.5 * (v1 - v2).abs() if (pessimistic and self.pessimism_beta > 0.) else 0.
        return 0.5 * (v1 + v2) - penalty

    def td_loss(self, states: Tensor, rewards: Tensor, terminals: Tensor | None, *, betas: Tensor | None = None, gamma: float = 0.985, lam: float = 0.95, expectile: float = 0.5, beta_aware: bool = False) -> Tensor:
        with torch.no_grad():
            returns = Critic.calc_returns(rewards, self.value(states, use_target = True, pessimistic = True), terminals, discount_factor = gamma, lam = lam)

        kinematics = encode_kinematics(states[:, :-1])
        losses = []
        for critic in self.critics:
            pred = critic(kinematics)
            raw = F.smooth_l1_loss(pred, returns, beta = self.huber_beta, reduction = 'none')
            if beta_aware and exists(betas):
                raw = beta_aware_td_weights(pred, returns, betas) * raw
            elif expectile != 0.5:
                raw = torch.where(returns > pred, expectile, 1. - expectile) * raw
            losses.append(raw.mean())

        return 0.5 * (losses[0] + losses[1])

# epistemic beta-conditioned BPTT

def epistemic_beta_bptt_loss(
    actor: BetaPushTActor,
    world_model: PushTWorldModel,
    task_critic: SharedTwinCritic,
    intr_critic: SharedTwinCritic,
    initial_states: Tensor,
    betas: Tensor,
    *,
    horizon: int = 16,
    gamma: float = 0.985,
    gamma_intr: float = 0.95,
    obs_noise: float = 0.005,
    lambda_bptt: float = 0.98,
    ac_trust_pess: float = 0.35,
    epistemic_damp_kappa: float = 1.2,
    epistemic_margin: float = 2.,
    curiosity_scale: float = 0.25,
    curiosity_peak_ratio: float = 2.2,
    explore_task_tradeoff: float = 0.90,
    old_actor: BetaPushTActor | None = None,
    trust_region_weight: float = 0.015,
    pre_tanh_weight: float = 0.01,
    grad_clip_mult: float = 10.
) -> tuple[Tensor, dict[str, Tensor]]:
    batch_size, device = initial_states.shape[0], initial_states.device
    beta_embed = actor.conditioner(betas)
    action_probe = zeros((batch_size, horizon, actor.dim_action), device = device, requires_grad = True)
    sigma_ref = world_model.sigma_ref.detach().clamp_min(1e-3)

    state = initial_states
    rollout_states, rollout_actions, rollout_pre_tanh, rollout_sigmas = [initial_states], [], [], []
    with frozen(world_model, eval = True):
        for step in range(horizon):
            obs = state + randn_like(state) * obs_noise if obs_noise > 0. else state
            action, pre_tanh = actor(obs, beta_embed = beta_embed, return_pre_tanh = True)
            action = action + action_probe[:, step]
            state, _, _, sigma = world_model.step_imagine(state, action)
            rollout_states.append(state)
            rollout_actions.append(action)
            rollout_pre_tanh.append(pre_tanh)
            rollout_sigmas.append(sigma)

    states_seq = stack(rollout_states, dim = 1)
    actions_seq = stack(rollout_actions, dim = 1)
    pre_tanh_seq = stack(rollout_pre_tanh, dim = 1)
    uncertainty_ratio = stack(rollout_sigmas, dim = 1) / sigma_ref

    pessimism_weight = F.relu(-betas)
    pessimism_strength = pessimism_weight * ac_trust_pess
    damp_kappa = epistemic_damp_kappa * (0.25 + 0.75 * pessimism_weight)

    native_rewards = object_goal_reward(states_seq[:, 1:])
    base_reward = object_goal_reward(initial_states).detach()
    task_rewards = ac_trust_rewards(native_rewards, uncertainty_ratio, pessimism_strength, margin = epistemic_margin, base_reward = base_reward)

    values = task_critic.value(states_seq[:, 1:], use_target = True, pessimistic = True)
    base_value = task_critic.value(initial_states, use_target = True, pessimistic = True).detach()
    cum_trust = epistemic_trust(uncertainty_ratio, pessimism_strength, margin = epistemic_margin, cumulative = True, detach = True)
    alphas = lambda_bptt * epistemic_trust(uncertainty_ratio[:, :-1], damp_kappa, margin = epistemic_margin, cumulative = False, detach = True)
    task_return = telescoping_lambda_return(task_rewards, ac_trust_gains(values, base_value, cum_trust), alphas, gamma = gamma)

    explore_weight = F.relu(betas)
    intr_discounts = gamma_intr ** arange(horizon, device = device, dtype = task_rewards.dtype)
    curiosity_return = (intr_discounts * torch.tanh(uncertainty_ratio / curiosity_peak_ratio)).sum(dim = 1) + (gamma_intr ** horizon) * intr_critic.value(states_seq[:, -1], use_target = True, pessimistic = False)

    task_weight = 1. - explore_task_tradeoff * explore_weight.clamp(0., 1.).pow(2)
    per_rollout_loss = -(task_weight * task_return + explore_weight * curiosity_scale * curiosity_return)
    if per_rollout_loss.requires_grad:
        per_rollout_loss = median_clip_rollout_losses(per_rollout_loss, action_probe, clip_mult = grad_clip_mult)

    loss = per_rollout_loss.mean()

    if exists(old_actor) and trust_region_weight > 0.:
        exploit_mask = betas <= 0.
        if bool(exploit_mask.any()):
            with torch.no_grad():
                old_embed = repeat(old_actor.conditioner(betas[exploit_mask]), 'b d -> b h d', h = horizon)
                old_actions = old_actor(states_seq[exploit_mask, :-1].detach(), beta_embed = old_embed)
            loss = loss + trust_region_weight * (actions_seq[exploit_mask] - old_actions).pow(2).mean()

    if pre_tanh_weight > 0.:
        loss = loss + pre_tanh_weight * pre_tanh_seq.pow(2).mean()

    return loss, dict(states = states_seq.detach(), native_rewards = native_rewards.detach())

# evaluation, video, and summary plot

@torch.no_grad()
def evaluate_at_beta(eval_vec: PushTVectorEnv, heldout_states: np.ndarray, actor: BetaPushTActor, world_model: PushTWorldModel, device: torch.device, beta_val: float, *, max_steps: int = 150, gamma: float = 0.985, imag_horizon: int = 16) -> dict[str, float]:
    with temp_eval(actor), temp_eval(world_model):
        num_eval = len(heldout_states)
        states = eval_vec.reset(reset_to_state = heldout_states)
        initial_cog = states[:, 4:6].clone()

        done = torch.zeros(num_eval, dtype = torch.bool)
        succeeded = torch.zeros(num_eval, dtype = torch.bool)
        contacted = torch.zeros(num_eval, dtype = torch.bool)
        max_cov = eval_vec.coverages()
        final_cov = max_cov.clone()
        u_sum, u_cnt, block_disp = zeros(num_eval), zeros(num_eval), zeros(num_eval)
        sigma_ref = world_model.sigma_ref.detach().clamp_min(1e-3).cpu()

        for _ in range(max_steps):
            if bool(done.all()):
                break
            state_dev = states.to(device)
            action_dev = actor(state_dev, beta = beta_val)
            _, _, _, sigma = world_model.step_imagine(state_dev, action_dev)
            action = torch.where(done.unsqueeze(-1), zeros((num_eval, DIM_ACTION)), action_dev.cpu())

            active = ~done
            u_sum = torch.where(active, u_sum + sigma.cpu() / sigma_ref, u_sum)
            u_cnt = torch.where(active, u_cnt + 1., u_cnt)

            states, _, _, terminals, step_done, info = eval_vec.step(action)
            cov = info['coverage']
            succeeded = succeeded | ((terminals > 0.5) & active)
            max_cov = torch.where(active, torch.maximum(max_cov, cov), max_cov)
            final_cov = torch.where(active, cov, final_cov)
            contacted = contacted | (info['block_moved'] & active)
            block_disp = torch.where(active, torch.maximum(block_disp, (states[:, 4:6] - initial_cog).norm(dim = -1)), block_disp)
            done = done | step_done

        imag_state = eval_vec.reset(reset_to_state = heldout_states).to(device)
        imag_states, imag_actions = [], []
        for _ in range(imag_horizon):
            action = actor(imag_state, beta = beta_val)
            imag_state, _, _, _ = world_model.step_imagine(imag_state, action)
            imag_states.append(imag_state)
            imag_actions.append(action)

        discounts = gamma ** arange(imag_horizon, device = device, dtype = torch.float32)
        imag_return = (discounts * object_goal_reward(stack(imag_states, dim = 1))).sum(dim = 1)
        real_return = (discounts * stack([object_goal_reward(eval_vec.step(a.cpu())[0].to(device)) for a in imag_actions], dim = 1)).sum(dim = 1)

        return dict(
            beta = float(beta_val),
            max_cov = float(max_cov.mean().item()),
            final_cov = float(final_cov.mean().item()),
            succ = float(succeeded.float().mean().item()),
            contact = float(contacted.float().mean().item()),
            visited_u = float((u_sum / u_cnt.clamp_min(1.)).mean().item()),
            blk_disp = float(block_disp.mean().item()),
            imag_gap = float((imag_return - real_return).mean().item())
        )

@torch.no_grad()
def render_beta_video(heldout_states: np.ndarray, actor: BetaPushTActor, device: torch.device, out_mp4: Path, *, betas: tuple[float, ...] = (-1., 0., 1.), num_states: int = 4, max_steps: int = 150, frame_stride: int = 2, tile_size: int = 160):
    selected = heldout_states[:num_states]
    columns = []

    with temp_eval(actor), PushTVectorEnv(num_states, max_episode_steps = max_steps, auto_reset = False, render_mode = 'rgb_array') as vec:
        for beta_val in betas:
            states = vec.reset(reset_to_state = selected)
            done = torch.zeros(num_states, dtype = torch.bool)
            col_frames = []
            for step in range(max_steps):
                if divisible_by(step, frame_stride):
                    col_frames.append(vec.render_frames(size = tile_size))
                action = actor(states.to(device), beta = beta_val).cpu()
                action = torch.where(done.unsqueeze(-1), zeros((num_states, DIM_ACTION)), action)
                states, _, _, _, step_done, _ = vec.step(action)
                done = done | step_done
            columns.append(np.stack(col_frames))

    grid_frames = rearrange(np.stack(columns), 'c t r h w rgb -> t (r h) (c w) rgb')
    out_mp4.parent.mkdir(parents = True, exist_ok = True)
    imageio.mimsave(str(out_mp4), grid_frames, fps = 15, macro_block_size = 1)

def save_summary_figure(history: list[dict], sweep: list[dict], out_png: Path):
    fig, (ax_train, ax_sweep) = plt.subplots(1, 2, figsize = (12., 4.5), dpi = 150)

    steps_k = [row['env_steps'] / 1000. for row in history]
    ax_train.plot(steps_k, [row['pess_cov'] for row in history], '-o', color = '#1d3557', lw = 2.2, label = 'Exploiter (b=-0.75) Max Cov')
    ax_train.plot(steps_k, [row['pess_fin'] for row in history], '--^', color = '#457b9d', lw = 1.8, label = 'Exploiter (b=-0.75) Final Cov')
    ax_train.plot(steps_k, [row['expl_cnt'] for row in history], '-s', color = '#e63946', lw = 2.0, label = 'Explorer (b=+1.0) Contact')
    ax_train.set(title = 'Epistemic Exploration -> Exploitation (ZERO CEM)', xlabel = 'Env Steps (k)', ylabel = 'Coverage / Contact', ylim = (-0.04, 1.06))
    ax_train.grid(alpha = 0.25)
    ax_train.legend(fontsize = 8.5, loc = 'lower right')

    betas = [row['beta'] for row in sweep]
    ax_sweep.plot(betas, [row['max_cov'] for row in sweep], '-o', color = '#1d3557', lw = 2.2, label = 'Max Coverage')
    ax_sweep.plot(betas, [row['final_cov'] for row in sweep], '--^', color = '#2a9d8f', lw = 2.0, label = 'Final Coverage')
    ax_sweep.set(title = 'Single Policy pi(s | beta) Swept at Test Time', xlabel = 'beta (-1 = Exploit, +1 = Explore)', ylabel = 'PushT Coverage', ylim = (0., 1.), xticks = betas)
    ax_sweep.grid(alpha = 0.25)

    ax_u = ax_sweep.twinx()
    ax_u.plot(betas, [row['visited_u'] for row in sweep], '-D', color = '#e63946', lw = 2.0, label = 'Visited Uncertainty u/sigma')
    ax_u.plot(betas, [row['blk_disp'] for row in sweep], ':s', color = '#f77f00', lw = 1.8, label = 'Block Displacement')
    ax_u.set_ylabel('Uncertainty / Displacement', color = '#c1121f')
    h1, l1 = ax_sweep.get_legend_handles_labels()
    h2, l2 = ax_u.get_legend_handles_labels()
    ax_sweep.legend(h1 + h2, l1 + l2, fontsize = 8, loc = 'lower left')

    fig.tight_layout()
    fig.savefig(out_png, dpi = 150, bbox_inches = 'tight')
    plt.close(fig)

# training loop

def train(
    num_iterations: int = 60,
    num_envs: int = 32,
    warmup_steps: int = 150,
    collect_steps: int = 36,
    batch_size: int = 256,
    wm_horizon: int = 8,
    critic_horizon: int = 24,
    bptt_horizon: int = 16,
    wm_warmup_updates: int = 200,
    wm_updates_per_iter: int = 16,
    critic_updates_per_iter: int = 14,
    actor_updates_per_iter: int = 10,
    eval_every: int = 10,
    num_eval_states: int = 64,
    gamma: float = 0.985,
    gamma_intr: float = 0.95,
    curiosity_peak_ratio: float = 2.2,
    seed: int = 42,
    out_dir: str = 'results_pusht_epistemic',
    device: str | None = None
):
    dev = torch.device(default(device, 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')))
    torch.manual_seed(seed)
    np.random.seed(seed)
    out_path = Path(out_dir)
    out_path.mkdir(parents = True, exist_ok = True)
    t0 = time.perf_counter()

    heldout_states = make_heldout_states(num_eval_states, seed = 999_999)
    replay = StreamReplayBuffer(
        num_streams = num_envs,
        capacity = max(512, 160_000 // num_envs),
        fields = dict(
            state = ('float', DIM_STATE), action = ('float', DIM_ACTION), next_state = ('float', DIM_STATE), delta = ('float', DIM_STATE),
            reward = 'float', reward_rl = 'float', terminal = 'float', beta = 'float', moved = 'bool', high_reward = 'bool'
        )
    )

    conditioner = EpistemicConditioner(dim_out = 16, beta_min = -1., beta_max = 1.).to(dev)
    world_model = PushTWorldModel(num_members = 4, dim_hidden = 256).to(dev)
    actor = BetaPushTActor(conditioner, default_beta = -0.75).to(dev)
    ema_actor = EMA(actor, beta = 0.94, include_online_model = False, update_after_step = 0, update_every = 1).to(dev)
    task_critic = SharedTwinCritic(pessimism_beta = 0.75, huber_beta = 5., ema_decay = 0.97).to(dev)
    intr_critic = SharedTwinCritic(pessimism_beta = 0., huber_beta = 2., ema_decay = 0.95).to(dev)

    wm_opt = AdamW(world_model.parameters(), lr = 6e-4, weight_decay = 1e-3)
    wm_sched = CosineAnnealingLR(wm_opt, T_max = wm_warmup_updates + num_iterations * wm_updates_per_iter, eta_min = 1.5e-4)
    actor_opt = AdamW(actor.parameters(), lr = 3e-4, betas = (0.9, 0.95), weight_decay = 1e-5)
    actor_sched = CosineAnnealingLR(actor_opt, T_max = max(1, num_iterations * actor_updates_per_iter), eta_min = 5e-5)
    task_critic_opt = AdamW(task_critic.parameters(), lr = 5e-4, weight_decay = 1e-5)
    intr_critic_opt = AdamW(intr_critic.parameters(), lr = 1e-3, weight_decay = 1e-5)

    env_betas = conditioner.env_beta_ladder(num_envs, torch.device('cpu'), exploit_frac = 0.50, bold_frac = 0.15)
    env_betas_np = env_betas.numpy()
    zero_betas_np = np.zeros(num_envs, dtype = np.float32)

    wm_mix = ((0.35, dict(max_age = 128)), (0.35, dict(filter_fields = dict(moved = True), window_filter_mode = 'any')), (0.30, dict()))
    val_mix = ((0.45, dict(max_age = 256)), (0.30, dict(filter_fields = dict(high_reward = True), window_filter_mode = 'any')), (0.25, dict()))

    with PushTVectorEnv(num_envs, max_episode_steps = 150, gamma = gamma, auto_reset = True) as vec, \
         PushTVectorEnv(num_eval_states, max_episode_steps = 150, gamma = gamma, auto_reset = False) as eval_vec:
        vec.reset(seed = seed * 100 + 7)

        def step_and_store(action: Tensor, betas_np: np.ndarray) -> Tensor:
            cur_state = vec.states.clone()
            next_state, reward_step, reward_rl, terminal, done, info = vec.step(action)
            replay.store_steps(
                state = cur_state.numpy(), action = action.numpy(), next_state = next_state.numpy(), delta = (next_state - cur_state).numpy(),
                reward = reward_step.numpy(), reward_rl = reward_rl.numpy(), terminal = terminal.numpy(), beta = betas_np,
                moved = info['block_moved'].numpy(), high_reward = (reward_step > 0.25).numpy(), end_episodes = done.numpy()
            )
            return done

        def fit_world_model(num_updates: int) -> float:
            delta_std = torch.maximum(replay.field_stats('delta').std.clamp_min(1e-4), 0.05 * replay.field_stats('state').std.clamp_min(1e-2))
            world_model.set_delta_std(delta_std)
            world_model.train()
            losses = []
            for _ in range(num_updates):
                batch = replay.sample(batch_size, horizon = wm_horizon, mixture = wm_mix, fallback_on_empty = True, device = dev)
                loss = world_model.train_loss(batch['state'], batch['action'], batch['next_state'], batch['reward'], batch['terminal'])
                optim_step(loss, wm_opt, world_model, sched = wm_sched)
                losses.append(float(loss.item()))
            world_model.eval()
            return float(np.mean(losses))

        # warmup collection and initial fits
        total_steps = 0
        noise = zeros((num_envs, DIM_ACTION))
        for _ in range(warmup_steps):
            noise = ar1_step(noise, 0.85)
            done = step_and_store(noise.clamp(-1., 1.), zero_betas_np)
            total_steps += num_envs
            noise[done] = 0.

        wm_loss = fit_world_model(wm_warmup_updates)
        task_critic.train()
        for _ in range(40):
            batch = replay.sample(batch_size, horizon = critic_horizon, mixture = val_mix, fallback_on_empty = True, device = dev)
            optim_step(task_critic.td_loss(state_window(batch), batch['reward_rl'], batch['terminal'], gamma = gamma), task_critic_opt, task_critic, ema = task_critic.ema)

        history, best_cov, best_ckpt = [], -1., None
        collect_noise = zeros((num_envs, DIM_ACTION))

        def log_eval(iteration: int):
            nonlocal best_cov, best_ckpt
            ev_pess = evaluate_at_beta(eval_vec, heldout_states, ema_actor.ema_model, world_model, dev, -0.75, gamma = gamma, imag_horizon = bptt_horizon)
            ev_expl = evaluate_at_beta(eval_vec, heldout_states, ema_actor.ema_model, world_model, dev, 1., gamma = gamma, imag_horizon = bptt_horizon)
            row = dict(
                iteration = iteration, env_steps = total_steps, elapsed_s = round(time.perf_counter() - t0, 1), wm_loss = round(wm_loss, 4),
                pess_cov = ev_pess['max_cov'], pess_fin = ev_pess['final_cov'], pess_succ = ev_pess['succ'], pess_gap = ev_pess['imag_gap'], pess_u = ev_pess['visited_u'],
                expl_cov = ev_expl['max_cov'], expl_cnt = ev_expl['contact'], expl_u = ev_expl['visited_u'], expl_disp = ev_expl['blk_disp']
            )
            history.append(row)
            if ev_pess['max_cov'] > best_cov:
                best_cov = ev_pess['max_cov']
                best_ckpt = {
                    name: {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
                    for name, mod in dict(actor = ema_actor.ema_model, world_model = world_model, task_critic = task_critic).items()
                }
            print(
                f'[pusht_epistemic] it {iteration:2d} ({total_steps:6d}) | '
                f'b=-0.75: cov={ev_pess["max_cov"]:.3f} (fin={ev_pess["final_cov"]:.3f}) suc={ev_pess["succ"]:.3f} gap={ev_pess["imag_gap"]:+.3f} u={ev_pess["visited_u"]:.2f}x | '
                f'b=+1.0: u={ev_expl["visited_u"]:.2f}x cnt={ev_expl["contact"]:.2f} disp={ev_expl["blk_disp"]:.2f} | {row["elapsed_s"]:5.1f}s',
                flush = True
            )

        print(f'=== SuperMimic Epistemic Beta-Conditioned PushT | device={dev} | ZERO CEM ===', flush = True)
        log_eval(0)

        for iteration in range(1, num_iterations + 1):
            frac = (iteration - 1) / max(1, num_iterations - 1)
            exploit_noise = 0.20 + (0.06 - 0.20) * frac
            noise_scale = torch.where(env_betas > 0., 0.08 + 0.08 * env_betas.clamp(0., 1.), full((num_envs,), exploit_noise)).unsqueeze(-1)

            with temp_eval(actor), torch.no_grad():
                for _ in range(collect_steps):
                    action = actor(vec.states.to(dev), beta = env_betas.to(dev)).cpu()
                    collect_noise = ar1_step(collect_noise, 0.80)
                    done = step_and_store((action + collect_noise * noise_scale).clamp(-1., 1.), env_betas_np)
                    total_steps += num_envs
                    collect_noise[done] = 0.

            wm_loss = fit_world_model(wm_updates_per_iter)

            task_critic.train()
            intr_critic.train()
            for _ in range(critic_updates_per_iter):
                batch = replay.sample(batch_size, horizon = critic_horizon, mixture = val_mix, fallback_on_empty = True, device = dev)
                optim_step(task_critic.td_loss(state_window(batch), batch['reward_rl'], batch['terminal'], betas = batch['beta'], gamma = gamma, beta_aware = True), task_critic_opt, task_critic, ema = task_critic.ema)

                intr_batch = replay.sample(batch_size, horizon = critic_horizon, mixture = wm_mix, fallback_on_empty = True, device = dev)
                with torch.no_grad():
                    _, _, _, sigma = world_model.step_imagine(rearrange(intr_batch['state'], 'b t d -> (b t) d'), rearrange(intr_batch['action'], 'b t d -> (b t) d'))
                    intr_rewards = torch.tanh(rearrange(sigma, '(b t) -> b t', b = batch_size) / (curiosity_peak_ratio * world_model.sigma_ref.detach().clamp_min(1e-3)))
                optim_step(intr_critic.td_loss(state_window(intr_batch), intr_rewards, intr_batch['terminal'], gamma = gamma_intr, expectile = 0.72), intr_critic_opt, intr_critic, ema = intr_critic.ema)

            old_actor = copy.deepcopy(actor).eval()
            freeze(old_actor)

            actor.train()
            for _ in range(actor_updates_per_iter):
                seed_states = replay.sample(batch_size, fields = ('state',), mixture = val_mix, fallback_on_empty = True, device = dev)['state']
                train_betas = conditioner.sample_train_betas(batch_size, dev, pess_frac = 0.40, zero_frac = 0.15)
                actor_loss, rollout_info = epistemic_beta_bptt_loss(
                    actor, world_model, task_critic, intr_critic, seed_states, train_betas,
                    horizon = bptt_horizon, gamma = gamma, gamma_intr = gamma_intr,
                    curiosity_peak_ratio = curiosity_peak_ratio, old_actor = old_actor
                )
                optim_step(actor_loss, actor_opt, actor, max_value = 0.25, sched = actor_sched, ema = ema_actor)

                if np.random.rand() < 0.20:
                    exploit_mask = train_betas <= 0.
                    if bool(exploit_mask.any()):
                        optim_step(task_critic.td_loss(rollout_info['states'][exploit_mask], rollout_info['native_rewards'][exploit_mask], None, gamma = gamma), task_critic_opt, task_critic, ema = task_critic.ema)

            if divisible_by(iteration, eval_every) or iteration == num_iterations:
                log_eval(iteration)

        if exists(best_ckpt):
            for name, mod in dict(actor = actor, world_model = world_model, task_critic = task_critic).items():
                mod.load_state_dict({k: v.to(dev) for k, v in best_ckpt[name].items()})
            torch.save(best_ckpt, out_path / 'checkpoint.pt')

        sweep = [evaluate_at_beta(eval_vec, heldout_states, actor, world_model, dev, beta_val, gamma = gamma, imag_horizon = bptt_horizon) for beta_val in (-1., -0.5, -0.25, 0., 0.25, 0.5, 1.)]

    log_table(sweep, float_fmt = '.3f', title = f'\nTest-Time Beta Sweep ({num_eval_states} Held-Out PushT States)')
    render_beta_video(heldout_states, actor, dev, out_path / 'beta_sweep_video.mp4')
    save_summary_figure(history, sweep, out_path / 'pusht_epistemic_summary.png')
    (out_path / 'metrics.json').write_text(json.dumps(dict(history = history, beta_sweep = sweep), indent = 2))
    print(f'\nSaved outputs -> {out_path}', flush = True)

if __name__ == '__main__':
    fire.Fire(train)
