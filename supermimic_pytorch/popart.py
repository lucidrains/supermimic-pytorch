from __future__ import annotations

import torch
import torch.distributed as dist
from torch import Tensor, cat, ones, zeros, zeros_like
from torch.amp import autocast
from torch.nn import Linear, Module, init
import torch.nn.functional as F

from einops import pack, rearrange, reduce, repeat, unpack
from torch_einops_utils import masked_mean
from x_mlps_pytorch import GroupedLinear

from supermimic_pytorch.welford_normalizer import is_distributed

# helpers

def exists(v):
    return v is not None

def calc_dtype_of(t: Tensor) -> torch.dtype:
    return torch.float64 if t.dtype == torch.float64 else torch.float32

def get_popart(module: Module | None) -> PopArt | None:
    popart = getattr(module, 'popart', None) if exists(module) else None
    return popart if isinstance(popart, PopArt) else None

def all_gather_moments(
    count: Tensor,
    mean: Tensor,
    m2: Tensor,
    eps: float = 1e-8
) -> tuple[Tensor, Tensor, Tensor]:
    local = cat((count, mean, m2))
    if dist.get_backend() == 'nccl' and not local.is_cuda:
        local = local.cuda()

    gathered = [torch.empty_like(local) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, local)

    stacked = torch.stack([g.to(mean.device) for g in gathered])
    counts, means, m2s = stacked.chunk(3, dim = -1)

    total_count = counts.sum(dim = 0)
    safe_count = total_count.clamp_min(eps)
    total_mean = (counts * means).sum(dim = 0) / safe_count
    total_m2 = (m2s + counts * (means - total_mean).square()).sum(dim = 0)
    return total_count, total_mean, total_m2

def batch_moments(
    x: Tensor,
    mask: Tensor | None = None,
    eps: float = 1e-8
) -> tuple[Tensor, Tensor, Tensor]:
    n, dim_out = x.shape

    if n == 0:
        count = x.new_zeros((dim_out,))
        mean = x.new_zeros((dim_out,))
        m2 = x.new_zeros((dim_out,))
    elif not exists(mask):
        count = x.new_full((dim_out,), float(n))
        mean = x.mean(dim = 0)
        m2 = (x - mean).square().sum(dim = 0)
    else:
        w = mask.detach().to(x).clamp_min(0.).reshape(n, -1)
        assert w.shape[-1] in (1, dim_out), f'expected mask last dim 1 or {dim_out}, got {w.shape[-1]}'
        count = w.sum(dim = 0).expand(dim_out)
        safe_count = count.clamp_min(eps)
        mean = (x * w).sum(dim = 0) / safe_count
        m2 = ((x - mean).square() * w).sum(dim = 0)

    if is_distributed():
        count, mean, m2 = all_gather_moments(count, mean, m2, eps = eps)

    return count > eps, mean, m2 / count.clamp_min(eps)

# PopArt - van Hasselt et al. (2016)
# Preserving Outputs Precisely, while Adaptively Rescaling Targets
# https://arxiv.org/abs/1602.07714

class PopArt(Module):
    STAT_BUFFERS = ('mean', 'var', 'step')

    def __init__(
        self,
        dim_in: int,
        dim_out: int = 1,
        *,
        beta: float = 1e-2,
        min_std: float = 1e-2,
        max_std: float = 1e6,
        init_gain: float = 0.01,
        squeeze_out: bool = True,
        groups: int = 1
    ):
        super().__init__()
        assert dim_in > 0 and dim_out > 0
        assert groups >= 1, '`groups` must be >= 1'
        assert groups == 1 or dim_out == 1, 'grouped PopArt requires `dim_out == 1`'
        assert 0. < beta <= 1., '`beta` must be in (0, 1]'
        assert 0. < min_std <= max_std, '`min_std` must be positive and <= `max_std`'

        self.dim_in = dim_in
        self.dim_out = dim_out
        self.groups = int(groups)
        self.beta = float(beta)
        self.min_std = float(min_std)
        self.max_std = float(max_std)
        self.squeeze_out = squeeze_out and dim_out == 1
        self.frozen = False

        if self.groups > 1:
            self.linear = GroupedLinear(dim_in * self.groups, self.groups, groups = self.groups)
            for weight in self.linear.weight:
                init.orthogonal_(weight, gain = init_gain)
        else:
            self.linear = Linear(dim_in, dim_out)
            init.orthogonal_(self.linear.weight, gain = init_gain)

        init.zeros_(self.linear.bias)

        self.register_buffer('mean', zeros(dim_out))
        self.register_buffer('var', ones(dim_out))
        self.register_buffer('step', torch.zeros(dim_out, dtype = torch.long))

    def _apply(self, fn, recurse = True):
        stats = {name: getattr(self, name) for name in ('mean', 'var')}
        super()._apply(fn, recurse = recurse)
        for name, prev in stats.items():
            cur = getattr(self, name)
            if cur.dtype in (torch.float16, torch.bfloat16):
                val = cur.float() if prev.is_meta else prev.to(device = cur.device, dtype = calc_dtype_of(prev))
                setattr(self, name, val)
        return self

    @property
    def std(self) -> Tensor:
        return self.var.clamp_min(0.).sqrt().clamp(self.min_std, self.max_std)

    def stats(self) -> tuple[Tensor, Tensor]:
        return self.mean, self.std

    def freeze(self):
        self.frozen = True
        return self

    def unfreeze(self):
        self.frozen = False
        return self

    @torch.no_grad()
    def reset(self, *, preserve_outputs: bool = False):
        old_mean, old_std = self.mean.clone(), self.std.clone()
        self.mean.zero_()
        self.var.fill_(1.)
        self.step.zero_()
        if preserve_outputs:
            self._rescale_head(old_mean, old_std, self.mean, self.std)
        return self

    def _stats_for(self, x: Tensor) -> tuple[Tensor, Tensor]:
        mean, std = self.mean.to(x), self.std.to(x)
        return (mean.squeeze(-1), std.squeeze(-1)) if self.squeeze_out else (mean, std)

    def normalize(self, targets: Tensor) -> Tensor:
        mean, std = self._stats_for(targets)
        return (targets - mean) / std

    def denormalize(self, normalized: Tensor) -> Tensor:
        mean, std = self._stats_for(normalized)
        return normalized * std + mean

    def forward_normalized(self, hidden: Tensor) -> Tensor:
        with autocast(hidden.device.type, enabled = False):
            hidden = hidden.to(self.linear.weight.dtype)

            if self.groups > 1:
                hidden, packed_shape = pack([hidden], '* d')
                out = self.linear(hidden)
                out, = unpack(out, packed_shape, '* d')
                return out

            out = self.linear(hidden)

        return rearrange(out, '... 1 -> ...') if self.squeeze_out else out

    @torch.no_grad()
    def _rescale_head(self, old_mean: Tensor, old_std: Tensor, new_mean: Tensor, new_std: Tensor):
        w, b = self.linear.weight, self.linear.bias
        calc_dtype = calc_dtype_of(w)

        old_m = old_mean.to(device = w.device, dtype = calc_dtype)
        old_s = old_std.to(device = w.device, dtype = calc_dtype)
        new_m = new_mean.to(device = w.device, dtype = calc_dtype)
        new_s = new_std.to(device = w.device, dtype = calc_dtype)
        changed = (old_m != new_m) | (old_s != new_s)

        w_calc = w.to(calc_dtype)
        b_calc = b.to(calc_dtype)

        pattern = '1 -> 1 1 1' if self.groups > 1 else 'd -> d 1'
        w_new = w_calc * rearrange(old_s / new_s, pattern)
        b_new = (b_calc * old_s + (old_m - new_m)) / new_s

        w.copy_(torch.where(rearrange(changed, pattern), w_new, w_calc).to(w.dtype))
        b.copy_(torch.where(changed, b_new, b_calc).to(b.dtype))
        torch.clear_autocast_cache()

    @torch.no_grad()
    def update_stats(self, targets: Tensor, mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        if self.frozen:
            return self.mean, self.std

        calc_dtype = calc_dtype_of(self.mean)
        t = targets.detach().to(device = self.mean.device, dtype = calc_dtype)
        if not self.squeeze_out:
            assert t.shape[-1] == self.dim_out, f'expected last dim {self.dim_out}, got {t.shape[-1]}'

        t_flat = rearrange(t, '... -> (...) 1') if self.squeeze_out else rearrange(t, '... d -> (...) d')
        if t_flat.shape[0] == 0 and not is_distributed():
            return self.mean, self.std

        valid, batch_mean, batch_var = batch_moments(t_flat, mask)
        old_mean = self.mean.to(calc_dtype, copy = True)
        old_std = self.std.to(calc_dtype)
        old_var = self.var.to(calc_dtype)

        self.step.add_(valid.to(self.step.dtype))
        eff_beta = (1. / self.step.clamp_min(1).to(calc_dtype)).clamp_min(self.beta)
        eff_beta = torch.where(valid, eff_beta, zeros_like(eff_beta))

        # cancellation-free parallel EMA variance (exact float32/MPS equivalent of second_moment - mean^2)

        delta = batch_mean - old_mean
        new_mean = old_mean.lerp(batch_mean, eff_beta)
        new_var = (
            (1. - eff_beta) * old_var
            + eff_beta * batch_var
            + eff_beta * (1. - eff_beta) * delta.square()
        )

        self.mean.copy_(new_mean.to(self.mean.dtype))
        self.var.copy_(new_var.to(self.var.dtype))

        self._rescale_head(old_mean, old_std, self.mean, self.std)
        return self.mean, self.std

    @torch.no_grad()
    def sync_stats_from(self, source: PopArt, *, preserve_outputs: bool = True):
        old_mean, old_std = self.mean.clone(), self.std.clone()

        for name in self.STAT_BUFFERS:
            buf = getattr(self, name)
            buf.copy_(getattr(source, name).to(buf))

        if preserve_outputs:
            self._rescale_head(old_mean, old_std, self.mean, self.std)

        return self

    def _reduce_loss(self, losses: Tensor, mask: Tensor | None = None) -> Tensor:
        if not self.squeeze_out and exists(mask) and mask.ndim == losses.ndim - 1:
            losses = losses.mean(dim = -1)
        return masked_mean(losses, mask)

    def mse_loss(self, values: Tensor, targets: Tensor, mask: Tensor | None = None) -> Tensor:
        _, std = self._stats_for(values)
        return self._reduce_loss(((values - targets.detach().to(values)) / std).square(), mask)

    def forward(
        self,
        hidden: Tensor,
        targets: Tensor | None = None,
        mask: Tensor | None = None,
        *,
        update_stats: bool = True,
        return_normalized: bool = False
    ) -> Tensor | tuple[Tensor, Tensor]:
        if exists(targets):
            targets = targets.detach()
            if self.training and update_stats:
                self.update_stats(targets, mask = mask)

            pred_norm = self.forward_normalized(hidden)
            norm_targets = self.normalize(targets.to(pred_norm.dtype))

            if self.groups > 1:
                norm_targets = repeat(norm_targets, '... -> ... g', g = self.groups)

            losses = F.mse_loss(pred_norm, norm_targets, reduction = 'none')

            if self.groups > 1:
                losses = reduce(losses, '... g -> ...', 'sum')

            return self._reduce_loss(losses, mask)

        normalized = self.forward_normalized(hidden)
        values = self.denormalize(normalized)
        return (values, normalized) if return_normalized else values
