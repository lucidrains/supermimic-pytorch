from __future__ import annotations

import math

import torch
from torch import Tensor, arange, cat, is_tensor, linspace, rand, randn, randperm, tensor, zeros, zeros_like
from torch.nn import Identity, Linear, Module, Sequential, SiLU
import torch.nn.functional as F

from torch_einops_utils import (
    exclusive_cumprod,
    pad_right_at_dim,
    pad_right_ndim_to,
    safe_cat,
    uniform
)

from supermimic_pytorch.supermimic import exists

# randomized prior - Osband et al. (2018)

class RandomizedPrior(Module):
    def __init__(
        self,
        dim_state: int,
        dim_action: int,
        *,
        dim_hidden: int = 64,
        scale: float = 0.15,
        freq: float = 3.
    ):
        super().__init__()
        self.scale = scale

        dim_in = dim_state + dim_action
        self.register_buffer('weight', randn(dim_hidden, dim_in) * (freq / math.sqrt(dim_in)))
        self.register_buffer('bias', uniform((dim_hidden,), 0., 2. * math.pi))
        self.register_buffer('out_weight', randn(dim_state, dim_hidden) / math.sqrt(dim_hidden))

    def forward(self, state: Tensor, action: Tensor) -> Tensor:
        features = F.linear(cat((state, action), dim = -1), self.weight, self.bias).sin()
        return state + self.scale * F.linear(features, self.out_weight)

# running scale-free uncertainty normalizer

class RunningUncertaintyNormalizer(Module):
    def __init__(self, ema_decay: float = 0.97, init_ref: float = 0.1, eps: float = 1e-4):
        super().__init__()
        assert 0. <= ema_decay < 1. and init_ref > 0. and eps > 0.

        self.ema_decay = ema_decay
        self.eps = eps
        self.register_buffer('sigma_ref', tensor(float(init_ref)))
        self.register_buffer('initialized', tensor(False))

    @torch.no_grad()
    def update(self, uncertainty: Tensor, *, use_median: bool = True) -> Tensor:
        flat_uncertainty = uncertainty.detach().float().reshape(-1)
        if flat_uncertainty.numel() == 0:
            return self.sigma_ref

        stat = (flat_uncertainty.median() if use_median else flat_uncertainty.mean()).clamp_min(self.eps).to(self.sigma_ref)
        if not self.initialized.item():
            self.sigma_ref.copy_(stat)
            self.initialized.fill_(True)
        else:
            self.sigma_ref.lerp_(stat, 1. - self.ema_decay)

        return self.sigma_ref

    def ratio(self, uncertainty: Tensor) -> Tensor:
        return uncertainty / self.sigma_ref.detach().clamp_min(self.eps)

# exploration / pessimism beta conditioner

class EpistemicConditioner(Module):
    def __init__(
        self,
        dim_out: int = 16,
        *,
        beta_min: float = -1.,
        beta_max: float = 1.,
        num_freqs: int = 4,
        learnable_proj: bool = True,
        max_beta_norm: float = 1.5,
        eps: float = 1e-6
    ):
        super().__init__()
        assert beta_min <= 0. <= beta_max and beta_max > beta_min and dim_out > 0 and num_freqs >= 1

        self.beta_min = beta_min
        self.beta_max = beta_max
        self.max_beta_norm = max_beta_norm
        self.eps = eps
        self.dim_out = dim_out
        self.dim_raw = 3 + 2 * num_freqs

        self.register_buffer('freqs', (2. ** arange(num_freqs, dtype = torch.float32)) * math.pi, persistent = False)
        self.proj = Sequential(Linear(self.dim_raw, dim_out), SiLU(), Linear(dim_out, dim_out)) if learnable_proj else Identity()
        assert learnable_proj or dim_out == self.dim_raw

    def encode_raw(self, beta: Tensor) -> Tensor:
        beta_float = beta.float()
        if beta_float.ndim <= 1:
            beta_float = pad_right_ndim_to(beta_float, 2)
        elif beta_float.shape[-1] != 1:
            beta_float = beta_float.unsqueeze(-1)

        scale = max(abs(self.beta_min), abs(self.beta_max), self.eps)
        beta_norm = (beta_float / scale).clamp(-self.max_beta_norm, self.max_beta_norm)
        angles = beta_norm * self.freqs.to(beta_float.device)

        features = cat((beta_norm, F.relu(beta_norm), F.relu(-beta_norm), angles.sin(), angles.cos()), dim = -1)
        return features.to(beta.dtype)

    def forward(self, beta: Tensor) -> Tensor:
        return self.proj(self.encode_raw(beta))

    @torch.no_grad()
    def sample_train_betas(
        self,
        batch_size: int,
        device: torch.device,
        *,
        pess_frac: float = 0.40,
        zero_frac: float = 0.15,
        explore_power: float = 1.25,
        dtype: torch.dtype = torch.float32
    ) -> Tensor:
        assert 0. <= pess_frac and 0. <= zero_frac and pess_frac + zero_frac <= 1.

        num_pess = int(round(batch_size * pess_frac)) if self.beta_min < 0. else 0
        num_zero = int(round(batch_size * zero_frac))
        num_explore = max(0, batch_size - num_pess - num_zero)

        betas = safe_cat((
            uniform((num_pess,), self.beta_min, 0., device = device, dtype = dtype) if num_pess > 0 else None,
            zeros(num_zero, device = device, dtype = dtype) if num_zero > 0 else None,
            (rand(num_explore, device = device, dtype = dtype) ** explore_power) * self.beta_max if num_explore > 0 else None
        ), dim = 0)[:batch_size]

        return betas[randperm(batch_size, device = device)]

    @torch.no_grad()
    def env_beta_ladder(
        self,
        num_envs: int,
        device: torch.device,
        *,
        exploit_frac: float = 0.50,
        bold_frac: float = 0.15,
        mid_range: tuple[float, float] = (0.15, 0.55),
        bold_range: tuple[float, float] = (0.70, 1.),
        dtype: torch.dtype = torch.float32
    ) -> Tensor:
        num_exploit = min(num_envs, max(1, int(round(num_envs * exploit_frac)))) if (num_envs > 1 and exploit_frac > 0.) else 0
        num_remaining = num_envs - num_exploit
        num_bold = min(num_remaining, max(1, int(round(num_envs * bold_frac)))) if (num_remaining > 0 and bold_frac > 0.) else 0
        num_mid = max(0, num_remaining - num_bold)

        return safe_cat((
            linspace(self.beta_min, 0., num_exploit, device = device, dtype = dtype) if num_exploit > 0 else None,
            linspace(*mid_range, num_mid, device = device, dtype = dtype) * self.beta_max if num_mid > 0 else None,
            linspace(*bold_range, num_bold, device = device, dtype = dtype) * self.beta_max if num_bold > 0 else None
        ), dim = 0)

# non-repulsive detached AC-Trust, telescoping epistemic lambda-return, and beta-aware TD

def epistemic_trust(
    uncertainty_ratio: Tensor,
    pess_strength: Tensor | float,
    *,
    margin: float = 2.,
    cumulative: bool = True,
    detach: bool = True
) -> Tensor:
    pessimism = pad_right_ndim_to(pess_strength, uncertainty_ratio.ndim) if is_tensor(pess_strength) else pess_strength
    excess_uncertainty = F.relu((uncertainty_ratio.detach() if detach else uncertainty_ratio) - margin)
    exponent = torch.cumsum(pessimism * excess_uncertainty, dim = -1) if cumulative else (pessimism * excess_uncertainty)
    trust = torch.exp(-exponent)
    return trust.detach() if detach else trust

def asymmetric_trust(delta: Tensor, trust: Tensor) -> Tensor:
    return trust * F.relu(delta) - F.relu(-delta)

def ac_trust_gains(values: Tensor, base: Tensor, trust: Tensor) -> Tensor:
    base = pad_right_ndim_to(base, values.ndim)
    return base + asymmetric_trust(values - base, trust)

def ac_trust_rewards(
    rewards: Tensor,
    uncertainty_ratio: Tensor,
    pess_strength: Tensor | float,
    *,
    margin: float = 2.,
    base_reward: Tensor | None = None,
    cumulative: bool = True,
    detach_trust: bool = True
) -> Tensor:
    trust = epistemic_trust(uncertainty_ratio, pess_strength, margin = margin, cumulative = cumulative, detach = detach_trust)
    base = pad_right_ndim_to(base_reward, rewards.ndim) if exists(base_reward) else zeros_like(rewards[..., :1])
    reward_deltas = rewards - cat((base, rewards[..., :-1]), dim = -1)
    return base + asymmetric_trust(reward_deltas, trust).cumsum(dim = -1)

def telescoping_lambda_return(
    rewards: Tensor,
    values: Tensor,
    alphas: Tensor,
    *,
    gamma: float = 0.985
) -> Tensor:
    continuation = pad_right_at_dim(alphas.detach().clamp(0., 1.), 1, dim = 1, value = 0.)
    survival_weights = exclusive_cumprod(continuation, dim = 1)
    bootstrap_weights = survival_weights * (1. - continuation)
    discounts = gamma ** arange(rewards.shape[1], device = rewards.device, dtype = rewards.dtype)
    return (discounts * (survival_weights * rewards + gamma * bootstrap_weights * values)).sum(dim = 1)

def beta_aware_td_weights(
    pred: Tensor,
    target: Tensor,
    betas: Tensor,
    *,
    explore_downside_decay: float = 0.85,
    min_weight: float = 0.10
) -> Tensor:
    downside_weight = (1. - explore_downside_decay * F.relu(betas)).clamp(min_weight, 1.)
    return torch.where(target > pred, torch.ones_like(downside_weight), downside_weight)
