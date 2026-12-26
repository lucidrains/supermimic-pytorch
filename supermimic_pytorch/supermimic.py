from __future__ import annotations
from contextlib import nullcontext
from math import ceil
from collections import namedtuple
from typing import Callable, Literal, Sequence

import torch
from torch import Tensor, as_tensor, autograd, cat, is_tensor
from torch.nn import Module, ModuleList, Parameter, Linear, Sequential, Tanh, GELU, Identity, GRUCell, RMSNorm
import torch.nn.functional as F
from torch.utils._pytree import tree_map, tree_leaves

# ein equations

import einx
from einops import rearrange, reduce, pack, unpack, repeat
from torch_einops_utils import (
    binary_cross_entropy_with_logits,
    exclusive_cumprod,
    freeze,
    frozen,
    masked_mean,
    pad_left_at_dim,
    pad_right_at_dim,
    pad_right_ndim_to,
    safe_cat,
    slice_left_at_dim,
    slice_right_at_dim,
    temp_eval,
    tree_flatten_with_inverse,
    tree_map_detach,
    tree_map_tensor,
    uniform_like,
    z_score
)
from torch_einops_utils.shape import assert_shape, is_shape, shape, size

# mlps

from x_mlps_pytorch import GroupedLinear, MLP, MimoMLP
from x_mlps_pytorch.normed_mlp import MLP as NormedMLP

from ema_pytorch import EMA
from assoc_scan import AssocScan
from discrete_continuous_embed_readout import MultiCategorical

from supermimic_pytorch.welford_normalizer import WelfordNormalizer, leaf_mask
from supermimic_pytorch.popart import PopArt, get_popart

# functions

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def divisible_by(num, den):
    return (num % den) == 0

def identity(t):
    return t

def last(arr):
    return arr[-1]

def compact(*arr):
    return tuple(filter(exists, arr))

def cast_tuple(v):
    return tuple(v) if isinstance(v, (tuple, list)) else (v,)

# state helpers (Tensor, dict[Name, Tensor], or nested dict)

Name = str
State = Tensor | dict[Name, 'State']

def state_schema(state: State):
    if is_tensor(state):
        assert state.ndim > 0, 'state leaves must have at least 1 dimension'
        return size(state, '... [d]')

    assert isinstance(state, dict) and len(state) > 0, 'state must be a Tensor or non-empty dict'
    assert all(isinstance(k, str) for k in state.keys()), 'state dict keys must be str'

    return tuple((k, state_schema(v)) for k, v in state.items())

class Unflatten:
    def __init__(self, unflatten, dims, schema):
        self.unflatten = unflatten
        self.dims = dims
        self.schema = schema

    def __call__(self, tensor: Tensor):
        return self.unflatten(tensor.split(self.dims, dim = -1))

def flatten_state_with_inverse(state: State, match = None):
    schema = None if is_tensor(state) else state_schema(state)

    if exists(match):
        expected = match.schema if isinstance(match, Unflatten) else (None if match is identity else match)
        assert expected == schema, 'state dict structure mismatch'

    if is_tensor(state):
        return state, identity

    tensors, unflatten = tree_flatten_with_inverse(state)
    dims = [size(tensor, '... [d]') for tensor in tensors]

    return cat(tensors, dim = -1), Unflatten(unflatten, dims, schema)

def flatten_state(state: State, match = None):
    flat, _ = flatten_state_with_inverse(state, match = match)
    return flat

def batch_size_of(tree) -> int:
    return size(next(t for t in tree_leaves(tree) if is_tensor(t)), '[b] ...')

def prepend_state(s0: State, next_states: State) -> State:
    return tree_map(lambda a, b: cat((rearrange(a, 'b ... -> b 1 ...'), b), dim = 1), s0, next_states)

def repeat_batch(tree, k: int):
    if k <= 1:
        return tree

    return tree_map_tensor(lambda t: repeat(t, 'b ... -> (b k) ...', k = k), tree)

def align_batch(tree, target_batch: int):
    def _align(t: Tensor):
        if t.ndim == 0:
            return t

        batch = size(t, '[b] ...')
        if batch == target_batch:
            return t

        assert divisible_by(target_batch, batch), f'cannot align batch {batch} to {target_batch}'
        return repeat(t, 'b ... -> (b k) ...', k = target_batch // batch)

    return tree_map_tensor(_align, tree)

def flatten_window(x: State | None) -> Tensor | None:
    if not exists(x):
        return None
    flat = flatten_state(x)
    return rearrange(flat, '... w d -> ... (w d)') if flat.ndim >= 3 else flat

def select_key(state: State, key: str | tuple[str, ...]) -> State:
    out = state
    for k in cast_tuple(key):
        assert isinstance(out, dict) and k in out, f'key {k!r} not found in state dict'
        out = out[k]
    return out

def add_observation_noise(obs: State, scale) -> State:
    if not exists(scale):
        return obs

    def add_noise(tensor, noise_scale):
        if not exists(noise_scale):
            return tensor

        if is_tensor(noise_scale):
            noise_scale = noise_scale.to(device = tensor.device, dtype = tensor.dtype)

        return tensor + uniform_like(tensor, noise_scale)

    if isinstance(scale, dict) or is_tensor(obs):
        return tree_map(add_noise, obs, scale)

    if is_tensor(scale) and scale.ndim > 0:
        flat, inverse = flatten_state_with_inverse(obs)
        return inverse(add_noise(flat, scale))

    return tree_map_tensor(lambda tensor: add_noise(tensor, scale), obs)

def resolve_action_dim(
    dim_action: int | None,
    num_discrete_actions: int | tuple[int, ...] | None,
    default_dim_action = 29
):
    num_discrete_actions = cast_tuple(num_discrete_actions) if num_discrete_actions else ()
    assert all(n > 0 for n in num_discrete_actions), 'discrete action counts must be positive'

    if not num_discrete_actions:
        return default(dim_action, default_dim_action), ()

    assert not (exists(dim_action) and dim_action > 0), 'cannot specify both `dim_action` and `num_discrete_actions`'
    return sum(num_discrete_actions), num_discrete_actions

def to_one_hot(indices: Tensor, num_classes: tuple[int, ...], dtype):
    indices = indices.long()

    if len(num_classes) == 1:
        if is_shape(indices, 'b 1'):
            indices = rearrange(indices, 'b 1 -> b')
        return F.one_hot(indices, num_classes[0]).to(dtype)

    assert_shape(indices, 'b ... k', k = len(num_classes))
    return cat([F.one_hot(i, n) for i, n in zip(indices.unbind(dim = -1), num_classes)], dim = -1).to(dtype)

# history window & action smoothness

PadMode = Literal['zero', 'replicate', 'learned']

HistoryCache = namedtuple('HistoryCache', ('frames', 'valid', 'inverse'))

def to_mask(mask: Tensor | None, mask_shape: tuple[int, int], device) -> Tensor:
    if not exists(mask):
        return torch.ones(mask_shape, dtype = torch.bool, device = device)
    mask = pad_right_ndim_to(mask, 2).to(device = device, dtype = torch.bool)
    assert mask.shape == mask_shape
    return mask

def to_sequence(tensor: Tensor, mask: Tensor | None = None):
    tensor = rearrange(tensor, 'b d -> b 1 d') if tensor.ndim == 2 else tensor
    assert tensor.ndim == 3
    return tensor, to_mask(mask, shape(tensor, '[b t] d').shape, tensor.device)

class HistoryWindow(Module):
    def __init__(
        self,
        window_size: int,
        dim: int | dict | None = None,
        *,
        lag: int = 0,
        future: bool = False,
        pad_mode: PadMode = 'zero',
        per_slot_pad: bool = True
    ):
        super().__init__()
        dim = sum(tree_flatten_with_inverse(dim)[0]) if isinstance(dim, dict) else dim

        assert window_size >= 1 and lag >= 0 and pad_mode in ('zero', 'replicate', 'learned')
        assert pad_mode != 'learned' or exists(dim), '`dim` required for learned pad embed'

        self.window_size = window_size
        self.dim = dim
        self.lag = lag
        self.future = future
        self.pad_mode = pad_mode
        self.per_slot_pad = per_slot_pad
        self.cache_size = window_size + max(lag - 1, 0) # trailing slots hold lag > 1 frames before read()

        pad_shape = (window_size, dim) if per_slot_pad else (dim,)
        self.pad_embed = Parameter(torch.zeros(pad_shape)) if pad_mode == 'learned' else None

    @property
    def dim_out(self) -> int:
        assert exists(self.dim)
        return self.window_size * self.dim

    def fill(self, windows: Tensor, valid: Tensor) -> Tensor:
        if exists(self.pad_embed):
            pattern = '... w, ... w d, w d -> ... w d' if self.per_slot_pad else '... w, ... w d, d -> ... w d'
            return einx.where(pattern, valid, windows, self.pad_embed.to(windows))

        if self.pad_mode == 'replicate':
            if self.future:
                anchor_idx = self.window_size - 1 - valid.flip(-1).int().argmax(dim = -1)
            else:
                anchor_idx = valid.int().argmax(dim = -1)

            anchor = einx.get_at('... [w] d, ... -> ... d', windows, anchor_idx)
            anchor = einx.where('..., ... d, -> ... d', valid.any(dim = -1), anchor, 0.)
            return einx.where('... w, ... w d, ... d -> ... w d', valid, windows, anchor)

        return einx.where('... w, ... w d, -> ... w d', valid, windows, 0.)

    def unfold(self, tensor: Tensor, pad_value = 0.) -> Tensor:
        pad_fn, slice_fn = (pad_right_at_dim, slice_right_at_dim) if self.future else (pad_left_at_dim, slice_left_at_dim)
        windows = pad_fn(tensor, self.window_size - 1 + self.lag, dim = 1, value = pad_value).unfold(1, self.window_size, 1)
        return rearrange(slice_fn(windows, size(tensor, 'b [t] ...'), dim = 1), 'b t ... w -> b t w ...')

    # streaming

    def init_cache(
        self,
        batch_size: int,
        dim: int | None = None,
        *,
        past: State | None = None,
        mask: Tensor | None = None,
        device = None,
        dtype = None
    ) -> HistoryCache:
        assert not self.future
        if exists(past):
            return self.push(past, mask = mask)

        dim = default(dim, self.dim)
        assert exists(dim), '`dim` required for empty cache'
        return HistoryCache(
            torch.zeros((batch_size, self.cache_size, dim), device = device, dtype = dtype),
            torch.zeros((batch_size, self.cache_size), device = device, dtype = torch.bool),
            None
        )

    def reset(self, cache: HistoryCache | None, done: Tensor) -> HistoryCache | None:
        if not exists(cache):
            return None
        keep = ~done.to(device = cache.valid.device, dtype = torch.bool)
        return cache._replace(valid = einx.logical_and('b w, b -> b w', cache.valid, keep))

    def push(
        self,
        frame: State,
        cache: HistoryCache | None = None,
        *,
        mask: Tensor | None = None,
        reset: Tensor | None = None
    ) -> HistoryCache:
        assert not self.future
        cache = self.reset(cache, reset) if exists(reset) else cache
        flat, inverse = flatten_state_with_inverse(frame, match = cache.inverse if exists(cache) else None)
        flat, frame_mask = to_sequence(flat, mask)

        if not exists(cache):
            batch, dim = shape(flat, '[b] t [d]')
            cache = self.init_cache(batch, dim, device = flat.device, dtype = flat.dtype)

        frames = slice_right_at_dim(cat((cache.frames.to(flat), flat), dim = 1), self.cache_size, dim = 1)
        valid = slice_right_at_dim(cat((cache.valid.to(frame_mask), frame_mask), dim = 1), self.cache_size, dim = 1)
        return HistoryCache(frames, valid, inverse)

    def read(self, cache: HistoryCache) -> State:
        filled = self.fill(cache.frames[:, :self.window_size], cache.valid[:, :self.window_size])
        return cache.inverse(filled) if exists(cache.inverse) else filled

    def step(
        self,
        frame: State,
        cache: HistoryCache | None = None,
        *,
        mask: Tensor | None = None,
        reset: Tensor | None = None
    ) -> tuple[State, HistoryCache]:
        assert self.lag == 0, 'use `read()` then `push()` for lagged windows'
        cache = self.push(frame, cache, mask = mask, reset = reset)
        return self.read(cache), cache

    # parallel unfold

    def forward(
        self,
        inputs: State,
        *,
        past: State | None = None,
        past_mask: Tensor | None = None,
        mask: Tensor | None = None,
        episode_starts: Tensor | None = None,
        return_mask: bool = False
    ):
        flat, inverse = flatten_state_with_inverse(inputs)
        seq, seq_mask = to_sequence(flat, mask)
        seq_len = size(seq, 'b [t] d')

        if exists(episode_starts):
            episode_starts = to_mask(episode_starts, shape(seq, '[b t] d').shape, seq.device)

        if exists(past):
            past_seq, past_seq_mask = to_sequence(flatten_state(past, match = inverse), past_mask)
            seq, seq_mask = cat((past_seq, seq), dim = 1), cat((past_seq_mask, seq_mask), dim = 1)
            if exists(episode_starts):
                episode_starts = pad_left_at_dim(episode_starts, size(past_seq, 'b [t] d'), dim = 1, value = False)

        windows, valid = self.unfold(seq, 0.), self.unfold(seq_mask, False)

        if exists(episode_starts):
            episode_ids = episode_starts.long().cumsum(dim = 1)
            valid = valid & einx.equal('b t w, b t -> b t w', self.unfold(episode_ids, -1), episode_ids)

        windows, valid = slice_right_at_dim(windows, seq_len, dim = 1), slice_right_at_dim(valid, seq_len, dim = 1)
        out = inverse(self.fill(windows, valid))
        return (out, valid) if return_mask else out

def resolve_history(window: HistoryWindow | int | None, **kwargs) -> HistoryWindow | None:
    return (HistoryWindow(window, **kwargs) if window > 0 else None) if isinstance(window, int) else window

def resolve_normalizer(
    normalizer: WelfordNormalizer | bool | None,
    data_shape: int | tuple[int, ...] | dict | None = None
) -> WelfordNormalizer | None:
    if isinstance(normalizer, WelfordNormalizer):
        return normalizer
    return WelfordNormalizer(data_shape = data_shape) if normalizer else None

def action_smoothness_penalty(
    actions: State,
    past_actions: State | None = None,
    *,
    past_mask: Tensor | None = None,
    mask: Tensor | None = None,
    order: int = 1,
    episode_starts: Tensor | None = None
) -> Tensor:
    assert order >= 1
    flat_actions, inverse = flatten_state_with_inverse(actions)
    flat_past = flatten_state(past_actions, match = inverse) if exists(past_actions) else None

    windows, valid = HistoryWindow(order + 1)(
        flat_actions, past = flat_past, past_mask = past_mask,
        mask = mask, episode_starts = episode_starts, return_mask = True
    )

    squared_diff = reduce(torch.diff(windows, n = order, dim = 2).square(), 'b t 1 d -> b t', 'sum')
    return einx.where('b t, b t, -> b t', valid.all(dim = -1), squared_diff, 0.)

# explorative latent sampling - Gladstone et al. (2026); antithetic pairing - Jia et al. (2025)

def sample_explorative_latent(
    batch_size: int,
    num_rollouts: int,
    dim_latent: int,
    *,
    antithetic: bool = True,
    scale: float = 0.25,
    device = None,
    dtype = torch.float32
) -> Tensor:
    if num_rollouts <= 1 or scale == 0.:
        return torch.zeros((batch_size * num_rollouts, dim_latent), device = device, dtype = dtype)

    num_samples = ceil(num_rollouts / 2) if antithetic else num_rollouts
    z = torch.randn((batch_size, num_samples, dim_latent), device = device, dtype = dtype)

    if antithetic:
        z = cat((z, -z), dim = 1)[:, :num_rollouts]

    z = z * (scale * (dim_latent ** -0.5))
    return rearrange(z, 'b k d -> (b k) d')

def resolve_explorative_latent(ref: Tensor, explorative_latent: Tensor | None, dim_latent: int) -> Tensor | None:
    if dim_latent <= 0:
        return None

    batch = size(ref, '[b] ...')
    if exists(explorative_latent):
        assert_shape(explorative_latent, 'b d', b = batch, d = dim_latent)
        return explorative_latent

    return ref.new_zeros((batch, dim_latent))

def select_explorative_loss(losses: Tensor, k: int) -> Tensor:
    if k > 1:
        assert divisible_by(size(losses, '[b]'), k), f'batch {size(losses, "[b]")} must be divisible by num_explorative_rollouts {k}'
        losses = reduce(losses, '(b k) -> b', 'min', k = k)
    return losses

def reduce_explorative_loss(losses: Tensor, k: int) -> Tensor:
    return select_explorative_loss(losses, k).mean()

# world model rollout helpers - temporal decay (Hansen et al. 2024) & training state noise (Sanchez-Gonzalez et al. 2020)

def add_state_noise(
    state: Tensor,
    scale: float,
    normalizer: WelfordNormalizer | None = None
) -> Tensor:
    assert scale >= 0., '`state_noise_scale` must be non-negative'
    if scale == 0.:
        return state

    noise_std = normalizer.std.to(state) * scale if exists(normalizer) else scale
    return state + torch.randn_like(state) * noise_std

def rollout_step_weights(num_steps: int, decay: float) -> tuple[float, ...]:
    assert 0. < decay <= 1., '`rollout_loss_decay` must be in (0, 1]'
    if decay == 1. or num_steps == 0:
        return (1.,) * num_steps

    weights = tuple(decay ** t for t in range(num_steps))
    scale = num_steps / sum(weights)
    return tuple(w * scale for w in weights)

# state-jacobian hinge reg - Fang et al. (2025)

def state_jacobian_hinge_loss(
    pred_state: Tensor,             # (b d)
    state_in: Tensor,               # (b d), requires_grad = True
    *,
    margin: float = 1.,
    num_probes: int = 1
) -> Tensor:
    assert margin >= 0. and num_probes >= 1

    if not pred_state.requires_grad:
        return pred_state.new_zeros(size(pred_state, '[b] d'))

    sq_sum = pred_state.new_zeros(size(pred_state, '[b] d'))

    for _ in range(num_probes):
        v = torch.empty_like(pred_state).bernoulli_(0.5).mul_(2.).sub_(1.)
        vjp, = autograd.grad((pred_state * v).sum(), state_in, create_graph = True, retain_graph = True)
        sq_sum = sq_sum + reduce(vjp.square(), 'b d -> b', 'mean')

    return (sq_sum / num_probes - margin).clamp(min = 0.)

# auxiliary contact loss (binary or soft-duty BCE, optional bool/weight mask)

def calc_contact_loss(pred_logits: Tensor, targets: Tensor, mask: Tensor | None = None) -> Tensor:
    targets = pad_right_ndim_to(targets, 2)
    assert targets.shape == pred_logits.shape
    return masked_mean(binary_cross_entropy_with_logits(pred_logits, targets, reduction = 'none'), mask, dim = -1)

# per-rollout median gradient clipping - Dang & Edelkamp (2026)

def median_clip_rollout_losses(
    losses: Tensor,             # (b,)
    action_probe: Tensor,       # (b * k, t, ...)
    *,
    clip_mult = 10.,
    eps = 1e-8
) -> Tensor:
    assert clip_mult > 0.

    if not losses.requires_grad:
        return losses

    action_grads, = autograd.grad(losses.sum(), action_probe, retain_graph = True, only_inputs = True, allow_unused = True)

    if not exists(action_grads):
        return losses

    grad_norms = reduce(action_grads.float().square(), '(b k) ... -> b', 'sum', b = size(losses, '[b]')).sqrt()
    cap = clip_mult * grad_norms.median()

    weights = (cap / grad_norms.clamp(min = eps)).clamp(max = 1.)
    weights = torch.where(cap > 0., weights, 1.).to(losses.dtype).detach()

    return losses * weights

# risk-averse rollout weighting (z-score exponential tilt; 0 = uniform, > 0 focuses on failures)

def risk_weight_rollout_losses(
    losses: Tensor,                         # (b,)
    risk_aversion: float = 0.,
    baseline: Tensor | None = None          # (b,) optional value baseline V(s_0)
) -> Tensor:
    if risk_aversion == 0. or losses.numel() < 2:
        return losses

    scores = losses.detach().float()
    if exists(baseline):
        scores = scores + baseline.detach().float()

    weights = (risk_aversion * z_score(scores).tanh()).softmax(dim = -1) * losses.numel()
    return losses * weights.to(losses.dtype)

# world-model feature encoder - Liu et al. (2026, WM-LOCO)

class WorldModelEmbedEncoder(Module):
    def __init__(self, dim_embed: int, dim_out: int | None = None):
        super().__init__()
        dim_out = default(dim_out, dim_embed)
        assert dim_embed > 0 and dim_out > 0
        self.dim_out = dim_out
        self.net = Sequential(RMSNorm(dim_embed), Linear(dim_embed, dim_out))

    def forward(self, wm_embed: Tensor) -> Tensor:
        return self.net(wm_embed)

def resolve_wm_embed_encoder(
    dim_embed: int,
    dim_out: int | None = None,
    encoder: Module | None = None
) -> tuple[Module | None, int]:
    if exists(encoder):
        dim_out = default(dim_out, encoder.dim_out if isinstance(encoder, WorldModelEmbedEncoder) else dim_embed)
        assert dim_out > 0, '`dim_world_model_embed_out` required for custom `world_model_embed_encoder`'
        return encoder, dim_out

    if dim_embed > 0:
        dim_out = default(dim_out, dim_embed)
        return WorldModelEmbedEncoder(dim_embed, dim_out), dim_out

    assert not exists(dim_out), '`dim_world_model_embed` required when `dim_world_model_embed_out` is set'
    return None, 0

# actor

class BaseActor(Module):
    has_gru = False
    has_wm_embed = False

    def init_wm_embed(self, dim_embed: int = 0, dim_out: int | None = None, encoder: Module | None = None) -> int:
        assert dim_embed >= 0
        self.world_model_embed_encoder, self.dim_world_model_embed_out = resolve_wm_embed_encoder(dim_embed, dim_out, encoder)
        self.dim_world_model_embed = dim_embed
        self.has_wm_embed = exists(self.world_model_embed_encoder)
        return self.dim_world_model_embed_out

    def encode_wm_embed(self, wm_embed: Tensor | None, ref: Tensor) -> Tensor:
        if exists(wm_embed):
            return self.world_model_embed_encoder(wm_embed)
        return ref.new_zeros((*ref.shape[:-1], self.dim_world_model_embed_out))

    def init_hidden(self, batch_size: int, *, device = None, dtype = None) -> Tensor | None:
        return self.gru.init_hidden(batch_size, device = device, dtype = dtype) if self.has_gru else None

    def reset_hidden(self, hidden: Tensor | None, done: Tensor) -> Tensor | None:
        return self.gru.reset_hidden(hidden, done) if self.has_gru else None

class Actor(BaseActor):
    def __init__(
        self,
        dim_in: int,
        *dims: int,
        activation: Module = GELU(),
        normed_mlp: bool = False,
        use_gru: Module | bool = False,
        gru_residual: bool = False,
        recirculate: Module | Callable[[Tensor, Tensor], Tensor] | bool | None = None,
        dim_world_model_embed: int = 0,
        dim_world_model_embed_out: int | None = None,
        world_model_embed_encoder: Module | None = None
    ):
        super().__init__()
        assert len(dims) >= 1
        *dim_hiddens, dim_out = dims
        assert not (use_gru or recirculate) or len(dim_hiddens) >= 1, '`use_gru` / `recirculate` requires at least one hidden dim'

        dim_wm_out = self.init_wm_embed(dim_world_model_embed, dim_world_model_embed_out, world_model_embed_encoder)

        mlp_klass = NormedMLP if normed_mlp else MLP
        self.gru = resolve_gru(
            use_gru,
            last(dim_hiddens),
            residual = gru_residual,
            recirculate = recirculate,
            dim_initial = dim_hiddens[0]
        ) if (use_gru or recirculate) else None
        self.has_gru = exists(self.gru)

        net_dims = dim_hiddens if self.has_gru else dims
        self.net = mlp_klass(dim_in + dim_wm_out, *net_dims, activation = activation, activate_last = self.has_gru)
        self.to_out = Linear(last(dim_hiddens), dim_out) if self.has_gru else None

    def forward(
        self,
        x,
        *,
        wm_embed: Tensor | None = None,
        hidden: Tensor | None = None,
        reset: Tensor | None = None,
        mask: Tensor | None = None,
        return_hidden: bool = False
    ):
        if self.has_wm_embed:
            ref = x[0] if isinstance(x, (list, tuple)) else x
            wm_feat = self.encode_wm_embed(wm_embed, ref)
            x = (*x, wm_feat) if isinstance(x, (list, tuple)) else cat((x, wm_feat), dim = -1)

        out, next_hidden = run_recurrent(self.net, x, self.gru, hidden = hidden, reset = reset, mask = mask)

        if self.has_gru:
            out = self.to_out(out)

        return (out, next_hidden) if return_hidden else out

class StructuredActor(BaseActor):
    pass

class HumanoidActor(StructuredActor):
    """unitree humanoid actor"""

    def __init__(
        self,
        *,
        dim_obs = 93,
        dim_action = 29,
        dim_goal = 71,
        dim_command = 3,
        num_obs_frames = 10,
        num_action_frames = 0,
        num_goal_frames = 10,
        dim_latent = 32,
        dim_explorative_latent = 0,
        dim_hiddens = (2048, 1024, 512, 256),
        dim_velocity_hiddens = (256, 256),
        activation = GELU(),
        use_gru: Module | bool = False,
        gru_residual: bool = False,
        recirculate: Module | Callable[[Tensor, Tensor], Tensor] | bool | None = None,
        dim_world_model_embed: int = 0,
        dim_world_model_embed_out: int | None = None,
        world_model_embed_encoder: Module | None = None
    ):
        super().__init__()
        assert dim_explorative_latent >= 0
        self.dim_explorative_latent = dim_explorative_latent

        dim_wm_out = self.init_wm_embed(dim_world_model_embed, dim_world_model_embed_out, world_model_embed_encoder)

        dim_obs_history = num_obs_frames * dim_obs + num_action_frames * dim_action

        motion_encoder = Sequential(
            MLP(num_goal_frames * dim_goal, *dim_hiddens, dim_latent, activation = activation),
            Tanh()
        )

        velocity_encoder = Sequential(
            MLP(dim_command + dim_obs_history, *dim_velocity_hiddens, dim_latent, activation = activation),
            Tanh()
        )

        assert not (use_gru or recirculate) or len(dim_hiddens) >= 1, '`use_gru` / `recirculate` requires at least one hidden dim'

        self.gru = resolve_gru(
            use_gru,
            last(dim_hiddens),
            residual = gru_residual,
            recirculate = recirculate,
            dim_initial = dim_hiddens[0]
        ) if (use_gru or recirculate) else None
        self.has_gru = exists(self.gru)

        net_dims = dim_hiddens if self.has_gru else (*dim_hiddens, dim_action)
        self.net = MimoMLP(
            dim_latent + dim_obs_history + dim_explorative_latent + dim_wm_out,
            *net_dims,
            inputs = (motion_encoder, velocity_encoder, Identity()),
            activation = activation,
            activate_last = self.has_gru
        )
        self.to_action = Linear(last(dim_hiddens), dim_action) if self.has_gru else None

    def forward(
        self,
        obs: State,                                # (... num_obs_frames dim_obs) or nested dict
        goal: State | None = None,                 # (... num_goal_frames dim_goal)
        command = None,                            # (... dim_command) normalized velocity command
        past_action: Tensor | None = None,         # (... num_action_frames dim_action)
        explorative_latent: Tensor | None = None,  # (... dim_explorative_latent)
        *,
        wm_embed: Tensor | None = None,            # (... dim_world_model_embed)
        hidden: Tensor | None = None,
        reset: Tensor | None = None,
        mask: Tensor | None = None,
        return_hidden: bool = False
    ):
        is_motion = exists(goal)
        assert is_motion != exists(command), 'pass either goal or command'

        obs = safe_cat((flatten_window(obs), flatten_window(past_action)), dim = -1)

        goal = flatten_window(goal) if is_motion else None

        velocity_input = (command, obs) if not is_motion else None
        select_inputs = (0 if is_motion else 1, 2)

        policy_obs = obs

        if self.dim_explorative_latent > 0:
            policy_obs = (
                cat((policy_obs, explorative_latent), dim = -1)
                if exists(explorative_latent) else
                pad_right_at_dim(policy_obs, self.dim_explorative_latent, dim = -1)
            )

        if self.has_wm_embed:
            policy_obs = cat((policy_obs, self.encode_wm_embed(wm_embed, policy_obs)), dim = -1)

        # (motion goal, (velocity command, obs history), obs history [+ explorative latent] [+ wm embed])

        inputs = (goal, velocity_input, policy_obs)
        trunk_in = self.net.combine_inputs(tuple(self.net.inputs[i](inputs[i]) for i in select_inputs))

        out, next_hidden = run_recurrent(self.net.trunk, trunk_in, self.gru, hidden = hidden, reset = reset, mask = mask)

        if self.has_gru:
            out = self.to_action(out)

        return (out, next_hidden) if return_hidden else out

# grouped multi-head blocks (via GroupedLinear from x-mlps-pytorch)

class GroupedLayerNorm(Module):
    def __init__(self, dim: int, groups: int, eps: float = 1e-5):
        super().__init__()
        self.dim = dim
        self.groups = groups
        self.eps = eps
        self.weight = Parameter(torch.ones(groups, dim))
        self.bias = Parameter(torch.zeros(groups, dim))

    def forward(self, x: Tensor) -> Tensor:
        x = rearrange(x, '... (g d) -> ... g d', g = self.groups, d = self.dim)
        x = F.layer_norm(x, (self.dim,), eps = self.eps)
        x = x * self.weight + self.bias
        return rearrange(x, '... g d -> ... (g d)')

class GroupedMLP(Module):
    def __init__(
        self,
        *dims: int,
        groups: int = 2,
        activation = GELU(),
        normed: bool = False,
        activate_last: bool = False
    ):
        super().__init__()
        assert len(dims) > 1 and groups >= 1
        self.dim_in = dims[0]
        self.dim_out = dims[-1]
        self.groups = groups

        layers = []
        pairs = tuple(zip(dims[:-1], dims[1:]))

        for ind, (dim_in, dim_out) in enumerate(pairs, start = 1):
            is_last = ind == len(pairs)
            linear = GroupedLinear(dim_in * groups, dim_out * groups, groups = groups)

            if not is_last or activate_last:
                norm = (GroupedLayerNorm(dim_out, groups),) if normed else ()
                layer = Sequential(linear, *norm, activation)
            else:
                layer = Sequential(linear)

            layers.append(layer)

        self.layers = ModuleList(layers)

    def forward(
        self,
        x: Tensor,
        *,
        stop_before_last: bool = False
    ) -> Tensor:
        x, packed_shape = pack([x], '* d')

        if x.shape[-1] == self.dim_in:
            x = repeat(x, 'n d -> n (g d)', g = self.groups)

        layers = self.layers[:-1] if stop_before_last else self.layers
        for layer in layers:
            x = layer(x)

        out, = unpack(x, packed_shape, '* d')
        return out

# critic
# clipped twin critics (`min` for actor bootstrap, `mean` for unbiased TD(lambda)) suppress value
# overestimation (van Hasselt 2010; Fujimoto et al. 2018); R1 input-gradient smoothness
# (Mescheder et al. 2018) curbs sharp spurious maxima under analytic BPTT (Wang et al. 2026)

class Critic(Module):
    assoc_scan = AssocScan(reverse = True)

    def __init__(
        self,
        *,
        dim_state = 71,
        dim_goal = 71,
        dim_sim_context = 33,
        dim_hiddens = (256, 128),
        activation = GELU(),
        normed_mlp = False,
        state_normalizer: WelfordNormalizer | bool | None = None,
        state_noise_scale: float = 0.,
        use_popart: bool = False,
        popart_beta: float = 1e-2,
        popart_kwargs: dict = dict(),
        num_heads: int = 2,
        smoothness_weight: float = 1e-3,
        smoothness_subsample: int | None = 256
    ):
        super().__init__()
        assert state_noise_scale >= 0., '`state_noise_scale` must be non-negative'
        assert num_heads >= 1, '`num_heads` must be >= 1'
        assert smoothness_weight >= 0., '`smoothness_weight` must be non-negative'
        assert not exists(smoothness_subsample) or smoothness_subsample >= 1, '`smoothness_subsample` must be >= 1'

        mlp_klass = MLP if not normed_mlp else NormedMLP

        self.dim_in = dim_state + dim_goal + dim_sim_context
        self.dim_hidden = last(dim_hiddens)
        self.state_normalizer = resolve_normalizer(state_normalizer, data_shape = dim_state)
        self.state_noise_scale = float(state_noise_scale)
        self.num_heads = int(num_heads)
        self.smoothness_weight = float(smoothness_weight)
        self.smoothness_subsample = int(smoothness_subsample) if exists(smoothness_subsample) else None

        # optional PopArt output head - van Hasselt et al. (2016)
        # multi-head critics use fused GroupedLinear layers from x-mlps-pytorch

        out_dims = () if use_popart else (1,)

        if self.num_heads > 1:
            self.net = GroupedMLP(
                self.dim_in, *dim_hiddens, *out_dims,
                groups = self.num_heads,
                activation = activation,
                normed = normed_mlp,
                activate_last = use_popart
            )
        else:
            self.net = mlp_klass(
                self.dim_in, *dim_hiddens, *out_dims,
                activation = activation,
                activate_last = use_popart
            )

        if use_popart:
            self.popart = PopArt(
                self.dim_hidden, 1,
                **(dict(beta = popart_beta, init_gain = 0.01) | popart_kwargs | dict(groups = self.num_heads))
            )
        else:
            self.popart = None
            last_layer = self.net.layers[-1]
            last_linear = last_layer[0] if isinstance(last_layer, Sequential) else last_layer
            torch.nn.init.zeros_(last_linear.bias)

            if last_linear.weight.ndim == 3:
                for weight in last_linear.weight:
                    torch.nn.init.orthogonal_(weight, gain = 0.01)
            else:
                torch.nn.init.orthogonal_(last_linear.weight, gain = 0.01)

    @property
    def use_popart(self) -> bool:
        return exists(self.popart)

    @staticmethod
    def calc_returns(
        rewards,                # (b n)
        values,                 # (b n + 1)
        pred_terminal = None,   # (b n)
        discount_factor = 0.99,
        lam = 0.95,
        truncated = None        # (b n)
    ):
        # eq 3

        num_steps = size(rewards, 'b n -> n')

        assert_shape(values, 'b n -> n', n = num_steps + 1)

        survival = 1.
        if exists(pred_terminal):
            assert_shape(pred_terminal, 'b n', n = num_steps)
            survival = 1. - pred_terminal

        trace = survival
        if exists(truncated):
            assert_shape(truncated, 'b n', n = num_steps)
            trace = trace * (1. - truncated.to(rewards.dtype))

        gates = discount_factor * lam * trace
        if not is_tensor(gates):
            gates = torch.full_like(rewards, gates)

        values, next_values = values[..., :-1], values[..., 1:]
        deltas = rewards + discount_factor * survival * next_values - values

        gae = Critic.assoc_scan(gates, deltas)
        return gae + values

    def _prepare_input(
        self,
        state: State,
        goal = None,
        sim_context = None,
        *,
        update_normalizer: bool = False,
        state_noise_scale: float | None = None
    ) -> Tensor:
        if exists(self.state_normalizer):
            state = self.state_normalizer(state, update = update_normalizer)

        state = flatten_state(state)

        if self.training:
            state = add_state_noise(state, default(state_noise_scale, self.state_noise_scale))

        num_steps = size(state, 'b t d -> t') if state.ndim == 3 else None

        def align(t):
            if not exists(t) or not exists(num_steps) or t.ndim != 2:
                return t
            return repeat(t, 'b d -> b t d', t = num_steps)

        x = safe_cat((state, align(goal), align(sim_context)), dim = -1)
        assert_shape(x, '... d', d = self.dim_in)
        return x

    def _head_values_from_input(self, x: Tensor) -> Tensor:
        if self.use_popart:
            vals = self.popart(self.net(x))
            return vals if self.num_heads > 1 else rearrange(vals, '... -> ... 1')
        return self.net(x)

    def _r1_gradient_penalty(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        x_flat, _ = pack([x.detach()], '* d')

        if exists(mask):
            x_flat = x_flat[rearrange(mask, '... -> (...)') > 0]

        if x_flat.shape[0] == 0:
            return x.new_zeros(())

        if exists(self.smoothness_subsample) and x_flat.shape[0] > self.smoothness_subsample:
            indices = torch.randint(x_flat.shape[0], (self.smoothness_subsample,), device = x_flat.device)
            x_flat = x_flat[indices]

        # independent per-group copies yield exact per-head input gradients in one autograd pass

        x_gp = repeat(x_flat, 'n d -> n (g d)', g = self.num_heads).detach().requires_grad_(True)
        values = self._head_values_from_input(x_gp)
        grads, = autograd.grad(values.float().sum(), x_gp, create_graph = True)

        grads = rearrange(grads.float(), 'n (g d) -> n g d', g = self.num_heads)
        return reduce(grads.square(), 'n g d -> n g', 'sum').mean(dim = 0).sum()

    def latent(
        self,
        state: State,
        goal = None,
        sim_context = None,
        *,
        update_normalizer: bool = False,
        state_noise_scale: float | None = None
    ) -> Tensor:
        x = self._prepare_input(
            state, goal = goal, sim_context = sim_context,
            update_normalizer = update_normalizer, state_noise_scale = state_noise_scale
        )

        if self.num_heads > 1:
            h = self.net(x, stop_before_last = not self.use_popart)
            return reduce(h, '... (g d) -> ... d', 'mean', g = self.num_heads)

        if self.use_popart:
            return self.net(x)

        for layer in self.net.layers[:-1]:
            x = layer(x)

        return x

    def actor_value(
        self,
        state: State,
        goal = None,
        sim_context = None,
        *,
        update_normalizer: bool = False,
        state_noise_scale: float | None = None
    ) -> Tensor:
        x = self._prepare_input(
            state, goal = goal, sim_context = sim_context,
            update_normalizer = update_normalizer, state_noise_scale = state_noise_scale
        )
        return reduce(self._head_values_from_input(x), '... g -> ...', 'min')

    def forward(
        self,
        state: State,                       # (b d) or (b t d)
        goal = None,                        # (b g) or (b t g)
        sim_context = None,                 # (b c)
        returns = None,                     # (b n) -> loss
        mask = None,                        # (b n)
        *,
        update_normalizer: bool | None = None,
        update_popart: bool = True,
        state_noise_scale: float | None = None
    ):
        x = self._prepare_input(
            state,
            goal = goal,
            sim_context = sim_context,
            update_normalizer = default(update_normalizer, self.training and exists(returns)),
            state_noise_scale = state_noise_scale
        )

        if not exists(returns):
            return reduce(self._head_values_from_input(x), '... g -> ...', 'mean')

        if self.use_popart:
            loss = self.popart(self.net(x), returns, mask = mask, update_stats = update_popart)
        else:
            vals = self._head_values_from_input(x)
            target = repeat(returns.detach(), '... -> ... g', g = self.num_heads)
            loss = masked_mean(reduce(F.mse_loss(vals, target, reduction = 'none'), '... g -> ...', 'sum'), mask)

        if self.smoothness_weight > 0. and torch.is_grad_enabled():
            loss = loss + self.smoothness_weight * self._r1_gradient_penalty(x, mask)

        return loss

# physics priors - Xing et al. (2026, DynaMimic)

class LagrangianPrior(Module):
    def __init__(
        self,
        dim_positions: int,
        dim_velocities: int | None = None,
        *,
        num_contacts: int = 0,
        dim_contact_wrench: int = 6,
        pred_residual_force: bool = True,
        dt: float = 0.02,
        damping: float = 1e-4,
        mass_matrix_fn: Callable | None = None,
        bias_forces_fn: Callable | None = None,
        contact_jacobian_fn: Callable | None = None,
        actuation_fn: Callable | None = None,
        integrate_fn: Callable | None = None
    ):
        super().__init__()
        dim_velocities = default(dim_velocities, dim_positions)
        assert dim_positions > 0 and dim_velocities > 0 and num_contacts >= 0 and dim_contact_wrench > 0
        assert dt > 0. and damping >= 0.
        assert dim_positions == dim_velocities or exists(integrate_fn), '`integrate_fn` required when `dim_positions != dim_velocities`'
        assert num_contacts == 0 or exists(contact_jacobian_fn), '`contact_jacobian_fn` required when `num_contacts > 0`'

        self.dim_positions = dim_positions
        self.dim_velocities = dim_velocities
        self.num_contacts = num_contacts
        self.dim_contact_wrench = dim_contact_wrench
        self.dim_wrenches = num_contacts * dim_contact_wrench
        self.has_contacts = self.dim_wrenches > 0
        self.pred_residual_force = pred_residual_force
        self.dim_in = self.dim_wrenches + (dim_velocities if pred_residual_force else 0)

        self.dt = dt
        self.damping = damping
        self.has_damping = damping > 0.

        self.mass_matrix_fn = mass_matrix_fn
        self.bias_forces_fn = bias_forces_fn
        self.contact_jacobian_fn = contact_jacobian_fn
        self.actuation_fn = actuation_fn
        self.integrate_fn = integrate_fn

    def forward(
        self,
        state: Tensor,
        action: Tensor,
        physics_params: Tensor | None = None,
        sim_context: Tensor | None = None
    ) -> Tensor:
        dim_extra = state.shape[-1] - self.dim_positions - self.dim_velocities
        assert dim_extra >= 0

        positions, velocities, extra_state = state.split((self.dim_positions, self.dim_velocities, dim_extra), dim = -1)
        batch, device, dtype = positions.shape[0], positions.device, positions.dtype

        # motor forces minus passive forces like gravity and motion coupling

        net_force = self.actuation_fn(positions, velocities, action) if exists(self.actuation_fn) else pad_left_at_dim(action[:, :self.dim_velocities], max(0, self.dim_velocities - action.shape[-1]), dim = -1)

        if exists(self.bias_forces_fn):
            net_force = net_force - self.bias_forces_fn(positions, velocities)

        # turn predicted contact forces into joint forces and add any leftover unmodeled forces

        if exists(physics_params):
            assert_shape(physics_params, 'b d', b = batch, d = self.dim_in)
            contact_wrenches, residual_force = physics_params.split((self.dim_wrenches, self.dim_in - self.dim_wrenches), dim = -1)

            if self.has_contacts:
                contact_jacobian = self.contact_jacobian_fn(positions).reshape(batch, self.dim_wrenches, self.dim_velocities)
                net_force = net_force + einx.dot('b k v, b k -> b v', contact_jacobian, contact_wrenches)

            if self.pred_residual_force:
                net_force = net_force + residual_force

        # get accelerations from force and mass, adding a small offset to keep the solve stable

        if exists(self.mass_matrix_fn):
            mass_matrix = self.mass_matrix_fn(positions)
            if self.has_damping:
                mass_matrix = mass_matrix + self.damping * torch.eye(self.dim_velocities, device = device, dtype = dtype)
            accelerations = torch.linalg.solve(mass_matrix, net_force)
        else:
            accelerations = net_force / (1. + self.damping)

        # step velocities and positions forward by one timestep

        if exists(self.integrate_fn):
            next_positions, next_velocities = self.integrate_fn(positions, velocities, accelerations, self.dt)
        else:
            next_velocities = velocities + self.dt * accelerations
            next_positions = positions + self.dt * next_velocities

        return safe_cat((next_positions, next_velocities, extra_state), dim = -1)

# recurrent hidden memory (GRU along rollout)

def ensure_seq(tree: State) -> State:
    return tree_map_tensor(lambda t: rearrange(t, 'b d -> b 1 d') if t.ndim == 2 else t, tree)

def format_action_seq(actions: Tensor, num_discrete_actions: tuple[int, ...], dtype: torch.dtype) -> Tensor:
    if num_discrete_actions and not actions.is_floating_point():
        if len(num_discrete_actions) == 1 and is_shape(actions, 'b t 1'):
            actions = rearrange(actions, 'b t 1 -> b t')
        actions = to_one_hot(actions, num_discrete_actions, dtype)
    actions = ensure_seq(actions).to(dtype)
    assert actions.ndim == 3
    return actions

def zero_hidden_on_done(hidden: Tensor | None, done: Tensor) -> Tensor | None:
    if not exists(hidden):
        return None
    keep = ~done.to(device = hidden.device, dtype = torch.bool)
    return einx.where('b, b ..., -> b ...', keep, hidden, 0.)

class HiddenGRU(Module):
    def __init__(
        self,
        dim: int,
        dim_hidden: int | None = None,
        *,
        residual: bool = False,
        pre_norm: bool | None = None
    ):
        super().__init__()
        dim_hidden = default(dim_hidden, dim)
        pre_norm = default(pre_norm, residual)

        self.dim = dim
        self.dim_hidden = dim_hidden
        self.residual = residual
        self.norm = RMSNorm(dim) if pre_norm else Identity()
        self.cell = GRUCell(dim, dim_hidden)
        self.to_out = Linear(dim_hidden, dim, bias = False) if dim_hidden != dim else Identity()

    def init_hidden(self, batch_size: int, *, device = None, dtype = None) -> Tensor:
        return torch.zeros((batch_size, self.dim_hidden), device = device, dtype = dtype)

    def reset_hidden(self, hidden: Tensor | None, done: Tensor) -> Tensor | None:
        return zero_hidden_on_done(hidden, done)

    def forward(
        self,
        x: Tensor,                              # (b dim)
        hidden: Tensor | None = None,           # (b dim_hidden)
        *,
        reset: Tensor | None = None,            # (b,) bool
        mask: Tensor | None = None              # (b,) bool
    ) -> tuple[Tensor, Tensor]:
        batch = size(x, '[b] d')
        assert_shape(x, 'b d', d = self.dim)
        if exists(hidden):
            assert_shape(hidden, 'b d', b = batch, d = self.dim_hidden)
        if exists(reset):
            hidden = self.reset_hidden(hidden, reset)

        next_hidden = self.cell(self.norm(x), hidden)
        gru_out = self.to_out(next_hidden)
        out = (x + gru_out) if self.residual else gru_out

        if exists(mask):
            valid = mask.to(device = x.device, dtype = torch.bool)
            next_hidden = einx.where('b, b d, b d -> b d', valid, next_hidden, hidden) if exists(hidden) else einx.where('b, b d, -> b d', valid, next_hidden, 0.)
            out = einx.where('b, b d, b d -> b d', valid, out, x)

        return out, next_hidden

    def scan(
        self,
        x: Tensor,                              # (b t dim)
        hidden: Tensor | None = None,
        *,
        mask: Tensor | None = None,             # (b t) bool
        episode_starts: Tensor | None = None    # (b t) bool
    ) -> Tensor | None:
        seq_len = size(x, 'b [t] d')
        if seq_len == 0:
            return hidden

        mask = pad_right_ndim_to(mask, 2) if exists(mask) else None
        episode_starts = pad_right_ndim_to(episode_starts, 2) if exists(episode_starts) else None

        for t in range(seq_len):
            _, hidden = self(
                x[:, t],
                hidden,
                reset = episode_starts[:, t] if exists(episode_starts) else None,
                mask = mask[:, t] if exists(mask) else None
            )

        return hidden

# hidden-state recirculation - Mozer et al. (2026)

class FiLM(Module):
    def __init__(self, dim: int, dim_cond: int | None = None):
        super().__init__()
        dim_cond = default(dim_cond, dim)
        self.norm = RMSNorm(dim_cond)
        self.to_scale_shift = Linear(dim_cond, dim * 2)

        torch.nn.init.zeros_(self.to_scale_shift.weight)
        torch.nn.init.zeros_(self.to_scale_shift.bias)

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        scale, shift = self.to_scale_shift(self.norm(cond)).chunk(2, dim = -1)
        return x * (scale + 1.) + shift

class Recirculate(Module):
    def __init__(
        self,
        dim: int,
        dim_hidden: int | None = None,
        *,
        transition: Module | Callable[[Tensor, Tensor], Tensor] | None = None,
        gru: Module | None = None
    ):
        super().__init__()
        self.gru = gru
        self.dim_hidden = gru.dim_hidden if exists(gru) else default(dim_hidden, dim)
        self.transition = default(transition, FiLM(dim, self.dim_hidden))

    def init_hidden(self, batch_size: int, *, device = None, dtype = None) -> Tensor:
        if exists(self.gru):
            return self.gru.init_hidden(batch_size, device = device, dtype = dtype)

        return torch.zeros((batch_size, self.dim_hidden), device = device, dtype = dtype)

    def reset_hidden(self, hidden: Tensor | None, done: Tensor) -> Tensor | None:
        if exists(self.gru):
            return self.gru.reset_hidden(hidden, done)

        return zero_hidden_on_done(hidden, done)

    def forward(
        self,
        mlp: Module,
        x: Tensor | tuple[Tensor, ...],
        hidden: Tensor | None = None,
        *,
        reset: Tensor | None = None,
        mask: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        if isinstance(x, (list, tuple)):
            x = cat(x, dim = -1)

        if exists(reset):
            hidden = self.reset_hidden(hidden, reset)

        batch = size(x, '[b] d')
        prev_hidden = hidden if exists(hidden) else self.init_hidden(batch, device = x.device, dtype = x.dtype)
        assert_shape(prev_hidden, 'b d', b = batch, d = self.dim_hidden)

        # reinject previous hidden into initial mlp hidden

        first_layer, *rest_layers = mlp.layers
        embed = self.transition(first_layer(x), prev_hidden)

        for layer in rest_layers:
            embed = layer(embed)

        if hasattr(mlp, 'final_norm'):
            embed = mlp.final_norm(embed)

        # optional post-mlp gru

        if exists(self.gru):
            return self.gru(embed, hidden, mask = mask)

        next_hidden = embed

        if exists(mask):
            valid = mask.to(device = embed.device, dtype = torch.bool)
            next_hidden = einx.where('b, b d, b d -> b d', valid, next_hidden, prev_hidden)

        return embed, next_hidden

    def scan(
        self,
        mlp: Module,
        x: Tensor,                              # (b t d)
        hidden: Tensor | None = None,
        *,
        mask: Tensor | None = None,             # (b t) bool
        episode_starts: Tensor | None = None    # (b t) bool
    ) -> Tensor | None:
        seq_len = size(x, 'b [t] d')
        if seq_len == 0:
            return hidden

        mask = pad_right_ndim_to(mask, 2) if exists(mask) else None
        episode_starts = pad_right_ndim_to(episode_starts, 2) if exists(episode_starts) else None

        for t in range(seq_len):
            _, hidden = self(
                mlp,
                x[:, t],
                hidden,
                reset = episode_starts[:, t] if exists(episode_starts) else None,
                mask = mask[:, t] if exists(mask) else None
            )

        return hidden

def resolve_gru(
    gru: Module | bool | None,
    dim: int,
    *,
    residual: bool = False,
    recirculate: Module | Callable[[Tensor, Tensor], Tensor] | bool | None = None,
    dim_initial: int | None = None
) -> Module | None:
    gru_module = gru if isinstance(gru, Module) else (HiddenGRU(dim, residual = residual) if gru else None)
    recirculate = default(recirculate, exists(gru_module))

    if not recirculate:
        return gru_module

    transition = None if recirculate is True else recirculate
    assert not exists(transition) or callable(transition), '`recirculate` must be a bool, Module, or callable'

    return Recirculate(default(dim_initial, dim), dim, transition = transition, gru = gru_module)

def run_recurrent(
    mlp: Module,
    x: Tensor | tuple[Tensor, ...],
    gru: Module | None,
    *,
    hidden: Tensor | None = None,
    reset: Tensor | None = None,
    mask: Tensor | None = None
) -> tuple[Tensor, Tensor | None]:
    if not exists(gru):
        assert not exists(hidden), '`hidden` passed to a non-recurrent module'
        return mlp(x), None

    if isinstance(gru, Recirculate):
        return gru(mlp, x, hidden, reset = reset, mask = mask)

    return gru(mlp(x), hidden, reset = reset, mask = mask)

def warmup_gru_hidden(
    gru: Module | None,
    transition_mlp: Module,
    seq_inputs: Tensor,                         # (b t d)
    past_actions: Tensor,
    num_discrete_actions: tuple[int, ...],
    sim_context: Tensor | None = None,
    *,
    sim_drop_flag: Tensor | None = None,
    priv_drop_flag: Tensor | None = None,
    past_step_context: Tensor | None = None,
    dim_explorative_latent: int = 0,
    past_mask: Tensor | None = None,
    episode_starts: Tensor | None = None,
    hidden: Tensor | None = None,
    detach: bool = False
) -> Tensor | None:
    if not exists(gru):
        return None

    batch, seq_len = shape(seq_inputs, '[b t] d')
    if seq_len == 0:
        return tree_map_detach(hidden) if detach else hidden

    actions = format_action_seq(past_actions, num_discrete_actions, seq_inputs.dtype)
    assert_shape(actions, 'b n d', b = batch, n = seq_len)

    with (torch.no_grad() if detach else nullcontext()):
        exp = resolve_explorative_latent(seq_inputs, None, dim_explorative_latent)

        seq_in = cat([
            repeat(t, 'b d -> b n d', n = seq_len) if t.ndim == 2 else t
            for t in compact(seq_inputs, actions, sim_context, sim_drop_flag, priv_drop_flag, past_step_context, exp)
        ], dim = -1)

        if isinstance(gru, Recirculate):
            next_hidden = gru.scan(transition_mlp, seq_in, hidden, mask = past_mask, episode_starts = episode_starts)
        else:
            embeds = rearrange(transition_mlp(rearrange(seq_in, 'b t d -> (b t) d')), '(b t) d -> b t d', b = batch, t = seq_len)
            next_hidden = gru.scan(embeds, hidden, mask = past_mask, episode_starts = episode_starts)

    return tree_map_detach(next_hidden) if detach else next_hidden

def align_past_prefix(
    past_states: State,
    past_actions: Tensor,
    past_mask: Tensor | None,
    num_discrete_actions: tuple[int, ...],
    dtype: torch.dtype,
    past_step_context: State | None = None
):
    past_states = ensure_seq(past_states)
    actions = format_action_seq(past_actions, num_discrete_actions, dtype)
    seq_len = min(size(flatten_state(past_states), 'b [t] d'), size(actions, 'b [t] d'))

    if exists(past_step_context):
        past_step_context = ensure_seq(past_step_context)
        seq_len = min(seq_len, size(flatten_state(past_step_context), 'b [t] d'))
        past_step_context = tree_map_tensor(lambda tensor: slice_right_at_dim(tensor, seq_len, dim = 1), past_step_context)

    past_states = tree_map_tensor(lambda tensor: slice_right_at_dim(tensor, seq_len, dim = 1), past_states)
    actions = slice_right_at_dim(actions, seq_len, dim = 1)
    if exists(past_mask):
        past_mask = slice_right_at_dim(pad_right_ndim_to(past_mask, 2), seq_len, dim = 1)
    return past_states, actions, past_mask, past_step_context

def resolve_step_context(
    ref: Tensor,
    step_context: State | None,
    dim_step_context: int
) -> Tensor | None:
    if dim_step_context == 0:
        assert not exists(step_context), '`step_context` passed when `dim_step_context == 0`'
        return None

    assert exists(step_context), '`step_context` required when `dim_step_context > 0`'
    flat = flatten_state(step_context)
    assert_shape(flat, 'b d', b = size(ref, '[b] ...'), d = dim_step_context)
    return flat

def resolve_step_context_seq(
    ref: Tensor,
    step_context: State | None,
    dim_step_context: int,
    expected_steps: int,
    *,
    allow_longer: bool = False
) -> Tensor | None:
    if dim_step_context == 0:
        assert not exists(step_context), '`step_context` passed when `dim_step_context == 0`'
        return None

    assert exists(step_context), '`step_context` required when `dim_step_context > 0`'
    flat = ensure_seq(flatten_state(step_context))
    assert_shape(flat, 'b t d', b = size(ref, '[b] ...'), d = dim_step_context)
    num_steps = size(flat, 'b [t] d')
    if allow_longer:
        assert num_steps >= expected_steps, f'`step_context` length {num_steps} < expected {expected_steps}'
    else:
        assert num_steps == expected_steps, f'expected `step_context` length {expected_steps}, got {num_steps}'
    return flat

def slice_step_reference(tree: State | None, step: int, num_steps: int) -> State | None:
    if not exists(tree):
        return None
    return tree_map_tensor(
        lambda tensor: tensor[:, step] if (tensor.ndim >= 3 and size(tensor, 'b [t] ...') >= num_steps) else tensor,
        tree
    )

# privileged state & context dropout - Liu et al. (2026, WM-LOCO); Gu et al. (2024, DWL)

def resolve_privileged_state_mask(dim_state: int | None, mask_spec) -> tuple[Tensor | None, int | None]:
    if not exists(mask_spec):
        return None, dim_state

    if not exists(dim_state):
        is_bool = (is_tensor(mask_spec) and mask_spec.dtype == torch.bool) or (
            isinstance(mask_spec, (list, tuple)) and len(mask_spec) > 0 and all(isinstance(x, bool) for x in mask_spec)
        )
        assert is_bool, '`dim_state` required when `privileged_state_mask` is not a boolean mask'
        dim_state = mask_spec.numel() if is_tensor(mask_spec) else len(mask_spec)

    mask = leaf_mask(dim_state, mask_spec)
    assert mask.any() and (~mask).any(), '`privileged_state_mask` must select a proper subset of state dims'
    return mask, dim_state

def resolve_drop_mask(drop_mask, batch: int, device, has_null: bool, msg: str) -> Tensor | None:
    if not exists(drop_mask) or drop_mask is False:
        return None
    assert has_null, msg
    if drop_mask is True:
        return torch.ones(batch, device = device, dtype = torch.bool)
    drop = drop_mask.to(device = device, dtype = torch.bool)
    assert_shape(drop, 'b', b = batch)
    return drop

# world model

WorldModelEmbedCache = namedtuple('WorldModelEmbedCache', ('embed', 'hidden'))

Predictions = namedtuple('Predictions', ('state', 'terminal', 'reward', 'contacts', 'embed'), defaults = (None, None))
EnsemblePredictions = namedtuple('EnsemblePredictions', ('state', 'terminal', 'reward', 'state_std', 'reward_std', 'epistemic_uncertainty', 'contacts', 'embed'), defaults = (None, None))

Losses = namedtuple('Losses', ('state', 'terminal', 'reward', 'contact'), defaults = (None,))

# streaming unprivileged embed cache shared by WorldModel, LatentWorldModel, and WorldModelEnsemble

class WorldModelEmbedMixin:

    def init_embed_cache(self, batch_size: int, *, device = None, dtype = None) -> WorldModelEmbedCache:
        assert self.dim_embed > 0, '`world_model` has no neural embed'
        return WorldModelEmbedCache(
            torch.zeros((batch_size, self.dim_embed), device = device, dtype = dtype),
            self.init_hidden(batch_size, device = device, dtype = dtype)
        )

    def reset_embed_cache(self, cache: WorldModelEmbedCache | None, done: Tensor) -> WorldModelEmbedCache | None:
        if not exists(cache):
            return None
        return WorldModelEmbedCache(
            zero_hidden_on_done(cache.embed, done),
            self.reset_hidden(cache.hidden, done) if self.has_gru else None
        )

    def update_embed_cache(
        self,
        cache: WorldModelEmbedCache | None,
        state_or_obs: State,
        action: Tensor,
        *,
        step_context: State | None = None,
        reset: Tensor | None = None,
        mask: Tensor | None = None
    ) -> WorldModelEmbedCache:
        if exists(cache) and exists(reset):
            cache = self.reset_embed_cache(cache, reset)

        embed, next_hidden = self.step_embed(
            state_or_obs, action,
            step_context = step_context,
            hidden = cache.hidden if exists(cache) else None,
            mask = mask,
            return_hidden = True
        )

        if exists(mask):
            valid = mask.to(device = embed.device, dtype = torch.bool)
            prev = cache.embed.to(embed) if exists(cache) else torch.zeros_like(embed)
            embed = einx.where('b, b d, b d -> b d', valid, embed, prev)

        return WorldModelEmbedCache(embed, next_hidden)

    def warmup_embed(
        self,
        past_obs: State,
        past_actions: Tensor,
        *,
        past_step_context: State | None = None,
        past_mask: Tensor | None = None,
        episode_starts: Tensor | None = None,
        cache: WorldModelEmbedCache | None = None,
        detach: bool = True
    ) -> WorldModelEmbedCache:
        flat = ensure_seq(flatten_state(past_obs))
        batch, seq_len = shape(flat, '[b t] d')
        if not exists(cache):
            cache = self.init_embed_cache(batch, device = flat.device, dtype = flat.dtype)

        if seq_len == 0:
            return tree_map_detach(cache) if detach else cache

        actions = format_action_seq(past_actions, self.num_discrete_actions, flat.dtype)
        assert_shape(actions, 'b n d', b = batch, n = seq_len)

        step_ctx = resolve_step_context_seq(flat, past_step_context, self.dim_step_context, seq_len)
        mask = pad_right_ndim_to(past_mask, 2) if exists(past_mask) else None
        starts = pad_right_ndim_to(episode_starts, 2) if exists(episode_starts) else None

        with (torch.no_grad() if detach else nullcontext()):
            for j in range(seq_len):
                cache = self.update_embed_cache(
                    cache, flat[:, j], actions[:, j],
                    step_context = step_ctx[:, j] if exists(step_ctx) else None,
                    reset = starts[:, j] if exists(starts) else None,
                    mask = mask[:, j] if exists(mask) else None
                )

        return tree_map_detach(cache) if detach else cache

class BaseWorldModel(WorldModelEmbedMixin, Module):
    has_neural_heads = True

    def init_privileged(
        self,
        *,
        dim_state: int | None,
        dim_sim_context: int,
        sim_context_dropout: float | None = None,
        privileged_state_mask = None,
        privileged_state_dropout: float | None = None,
        privileged_dropout: float | None = None,
        teacher_force_unprivileged: bool = False
    ) -> int:
        priv_mask, dim_state = resolve_privileged_state_mask(dim_state, privileged_state_mask)

        assert not exists(privileged_dropout) or 0. <= privileged_dropout <= 1.
        assert not exists(privileged_dropout) or privileged_dropout == 0. or dim_sim_context > 0 or exists(priv_mask), \
            '`privileged_dropout` requires `dim_sim_context > 0` or `privileged_state_mask`'

        sim_drop = float(default(sim_context_dropout, default(privileged_dropout, 0.) if dim_sim_context > 0 else 0.))
        assert 0. <= sim_drop <= 1. and (sim_drop == 0. or dim_sim_context > 0)

        if exists(priv_mask):
            priv_drop = float(default(privileged_state_dropout, default(privileged_dropout, sim_drop)))
            assert 0. <= priv_drop <= 1.
        else:
            assert not exists(privileged_state_dropout) or privileged_state_dropout == 0., \
                '`privileged_state_mask` required when `privileged_state_dropout > 0`'
            priv_drop = 0.

        self.dim_state = dim_state
        self.dim_sim_context = dim_sim_context
        self.has_sim_context = dim_sim_context > 0
        self.sim_context_dropout = sim_drop
        self.null_sim_context = Parameter(torch.zeros(dim_sim_context)) if (self.has_sim_context and sim_drop > 0.) else None

        self.has_privileged_state = exists(priv_mask)
        self.dim_privileged_state = int(priv_mask.sum().item()) if exists(priv_mask) else 0
        self.dim_obs = (dim_state - self.dim_privileged_state) if exists(dim_state) else None
        self.privileged_state_dropout = priv_drop
        self.teacher_force_unprivileged = teacher_force_unprivileged
        self.null_privileged_state = Parameter(torch.zeros(self.dim_privileged_state)) if (self.has_privileged_state and priv_drop > 0.) else None
        self.register_buffer('privileged_state_mask', priv_mask)

        return int(exists(self.null_sim_context)) + int(exists(self.null_privileged_state))

    def can_drop_privileged(self) -> bool:
        return (not self.has_sim_context or exists(self.null_sim_context)) and (not self.has_privileged_state or exists(self.null_privileged_state))

    def init_hidden(self, batch_size: int, *, device = None, dtype = None) -> Tensor | None:
        return self.gru.init_hidden(batch_size, device = device, dtype = dtype) if self.has_gru else None

    def reset_hidden(self, hidden: Tensor | None, done: Tensor) -> Tensor | None:
        return self.gru.reset_hidden(hidden, done) if self.has_gru else None

    def resolve_sim_context(
        self,
        ref: Tensor,
        sim_context: Tensor | None,
        *,
        apply_dropout: bool = True,
        drop_mask: Tensor | bool | None = None,
        return_drop_flag: bool = False
    ):
        if self.dim_sim_context == 0:
            assert not exists(sim_context), '`sim_context` passed when `dim_sim_context == 0`'
            return (None, None) if return_drop_flag else None

        batch, device, dtype = size(ref, '[b] ...'), ref.device, ref.dtype
        has_null = exists(self.null_sim_context)

        if not exists(sim_context):
            assert has_null, '`sim_context` required unless `sim_context_dropout > 0`'
            ctx = repeat(self.null_sim_context.to(ref), 'd -> b d', b = batch)
            return (ctx, ref.new_ones((batch, 1))) if return_drop_flag else ctx

        assert_shape(sim_context, 'b d', b = batch, d = self.dim_sim_context)

        if exists(drop_mask):
            drop = resolve_drop_mask(drop_mask, batch, device, has_null, '`sim_context` cannot be dropped unless `sim_context_dropout > 0`')
        elif apply_dropout and self.training and self.sim_context_dropout > 0.:
            drop = torch.rand(batch, device = device) < self.sim_context_dropout
        else:
            drop = None

        if exists(drop):
            sim_context = einx.where('b, d, b d -> b d', drop, self.null_sim_context.to(sim_context), sim_context)
            flag = rearrange(drop.to(dtype), 'b -> b 1') if (return_drop_flag and has_null) else None
        else:
            flag = ref.new_zeros((batch, 1)) if (return_drop_flag and has_null) else None

        return (sim_context, flag) if return_drop_flag else sim_context

    def normalize_and_mask_state(
        self,
        flat: Tensor,                                 # (b d) or (b t d), d == dim_state or dim_obs
        *,
        drop_privileged: Tensor | bool | None = None,
        return_drop_flag: bool = False
    ):
        d = size(flat, '... [d]')
        priv_mask = self.privileged_state_mask

        if not exists(priv_mask):
            assert not exists(self.dim_state) or d == self.dim_state, f'expected state dim {self.dim_state}, got {d}'
            assert drop_privileged is not True, 'cannot drop privileged state when `privileged_state_mask` is not set'
            normed = self.state_normalizer.normalize(flat) if exists(self.state_normalizer) else flat
            return (normed, None) if return_drop_flag else normed

        is_obs_only = (d == self.dim_obs)
        assert is_obs_only or d == self.dim_state, f'expected state dim {self.dim_state} or obs dim {self.dim_obs}, got {d}'

        batch, leading = size(flat, '[b] ...'), flat.shape[:-1]
        device, dtype = flat.device, flat.dtype

        if exists(self.state_normalizer):
            self.state_normalizer.init_stats(self.dim_state)

        drop = resolve_drop_mask(
            True if is_obs_only else drop_privileged, batch, device,
            exists(self.null_privileged_state), 'privileged state cannot be dropped unless `privileged_state_dropout > 0`'
        )

        if not exists(drop):
            normed = self.state_normalizer.normalize(flat) if exists(self.state_normalizer) else flat
            flag = flat.new_zeros((*leading, 1)) if (return_drop_flag and exists(self.null_privileged_state)) else None
            return (normed, flag) if return_drop_flag else normed

        # NaN-safe masking: zero/skip dropped privileged dims before normalization

        drop_nd = pad_right_ndim_to(drop, flat.ndim)
        priv_mask = priv_mask.to(device)
        mask = drop_nd & priv_mask

        full = (
            flat.new_zeros((*leading, self.dim_state)).masked_scatter(~priv_mask, flat)
            if is_obs_only else
            torch.where(mask, flat.new_zeros(()), flat)
        )

        normed = self.state_normalizer.normalize(full) if exists(self.state_normalizer) else full
        null_full = flat.new_zeros(self.dim_state).masked_scatter(priv_mask, self.null_privileged_state.to(flat))
        normed = torch.where(mask, null_full, normed)
        flag = drop_nd.to(dtype).expand(*leading, 1)
        return (normed, flag) if return_drop_flag else normed

    def sample_dropout(
        self,
        batch: int,
        device,
        *,
        sim_context: Tensor | None = None,
        apply_sim: bool = True,
        apply_priv: bool = True,
        drop_sim_context: Tensor | bool | None = None,
        drop_privileged_state: Tensor | bool | None = None
    ) -> tuple[Tensor | bool | None, Tensor | bool | None]:
        p_sim = self.sim_context_dropout if (self.training and apply_sim and exists(sim_context) and not exists(drop_sim_context)) else 0.
        p_priv = self.privileged_state_dropout if (self.training and apply_priv and not exists(drop_privileged_state)) else 0.

        u = torch.rand(batch, device = device) if (p_sim > 0. or p_priv > 0.) else None
        drop_sim = default(drop_sim_context, (u < p_sim) if p_sim > 0. else None)
        if not exists(sim_context) and exists(self.null_sim_context) and not exists(drop_sim):
            drop_sim = True

        return drop_sim, default(drop_privileged_state, (u < p_priv) if p_priv > 0. else None)

    def teacher_force_mask(self, batch: int, device, drop_sim, drop_priv) -> Tensor | None:
        if not (self.training and self.teacher_force_unprivileged):
            return None
        if drop_sim is True or drop_priv is True:
            return torch.ones(batch, device = device, dtype = torch.bool)
        if is_tensor(drop_sim) and is_tensor(drop_priv):
            return drop_sim | drop_priv
        return drop_sim if is_tensor(drop_sim) else (drop_priv if is_tensor(drop_priv) else None)

    def maybe_update_normalizer(
        self,
        state: State,
        next_state: State | None = None,
        update_normalizer: bool | None = None,
        *,
        is_seq: bool = False,
        is_obs_only: bool = False
    ):
        if not exists(self.state_normalizer):
            return

        if not is_obs_only and default(update_normalizer, self.training and (is_seq or exists(next_state))):
            real_states = prepend_state(state, next_state) if is_seq else (
                tree_map(lambda a, b: torch.stack((a, b), dim = 1), state, next_state) if exists(next_state) else state
            )
            self.state_normalizer.update(real_states)
        else:
            self.state_normalizer.init_stats(self.dim_state if is_obs_only else state)

    def _encode_transition_input(self, flat: Tensor, drop_privileged = None):
        return self.normalize_and_mask_state(flat, drop_privileged = drop_privileged, return_drop_flag = True)

    def step_embed(
        self,
        state_or_obs: State,
        action: Tensor,
        *,
        step_context: State | None = None,
        hidden: Tensor | None = None,
        reset: Tensor | None = None,
        mask: Tensor | None = None,
        return_hidden: bool = False
    ) -> Tensor | tuple[Tensor, Tensor | None]:
        assert self.has_neural_heads, '`step_embed` requires a neural world model'
        flat = flatten_state(state_or_obs)
        if self.has_discrete_actions and not action.is_floating_point():
            action = to_one_hot(action, self.num_discrete_actions, flat.dtype)
        assert action.ndim == 2, 'use `warmup_embed` for a sequence'

        trans_in, priv_flag = self._encode_transition_input(flat, drop_privileged = True if self.has_privileged_state else None)
        sim_context, sim_flag = self.resolve_sim_context(trans_in, None, apply_dropout = False, return_drop_flag = True)
        step_context = resolve_step_context(trans_in, step_context, self.dim_step_context)
        explorative_latent = resolve_explorative_latent(trans_in, None, self.dim_explorative_latent)

        embed, next_hidden = run_recurrent(
            self.transition_mlp,
            compact(trans_in, action, sim_context, sim_flag, priv_flag, step_context, explorative_latent),
            self.gru,
            hidden = hidden,
            reset = reset,
            mask = mask
        )
        return (embed, next_hidden) if return_hidden else embed

    def warmup_hidden(
        self,
        past_states: State,
        past_actions: Tensor,
        sim_context: Tensor | None = None,
        *,
        past_step_context: State | None = None,
        past_mask: Tensor | None = None,
        episode_starts: Tensor | None = None,
        hidden: Tensor | None = None,
        detach: bool = True,
        drop_sim_context: Tensor | bool | None = None,
        drop_privileged_state: Tensor | bool | None = None
    ) -> Tensor | None:
        if not self.has_gru:
            return None
        flat = ensure_seq(flatten_state(past_states))
        if exists(self.state_normalizer):
            self.state_normalizer.init_stats(default(self.dim_state, past_states))
        sim_context, sim_flag = self.resolve_sim_context(
            flat, sim_context,
            apply_dropout = False,
            drop_mask = drop_sim_context,
            return_drop_flag = True
        )
        past_step_context = resolve_step_context_seq(flat, past_step_context, self.dim_step_context, size(flat, 'b [t] d'))
        with (torch.no_grad() if detach else nullcontext()):
            seq_in, priv_flag = self._encode_transition_input(flat, drop_privileged = drop_privileged_state)
        return warmup_gru_hidden(
            self.gru, self.transition_mlp, seq_in, past_actions, self.num_discrete_actions, sim_context,
            sim_drop_flag = sim_flag, priv_drop_flag = priv_flag,
            past_step_context = past_step_context, dim_explorative_latent = self.dim_explorative_latent,
            past_mask = past_mask, episode_starts = episode_starts, hidden = hidden, detach = detach
        )

class WorldModel(BaseWorldModel):
    is_latent = False

    def __init__(
        self,
        *,
        dim_state = 71,
        dim_action: int | None = None,
        num_discrete_actions: int | tuple[int, ...] | None = None,
        dim_sim_context = 33,
        dim_step_context: int = 0,
        dim_hiddens: tuple[int, ...] = (2048, 2048, 2048),
        activation: Module = GELU(),
        normed_mlp = False,
        pred_residual_state = True,
        pred_terminal = True,
        pred_reward = False,
        num_contacts: int = 0,
        terminal_init_bias = -4.,
        state_loss_weight = 1.,
        reward_loss_weight = 1.,
        terminal_loss_weight = 1.,
        contact_loss_weight: float = 0.1,
        rollout_loss_decay: float = 1.,
        state_noise_scale: float = 0.,
        jacobian_reg_weight: float = 0.,
        jacobian_reg_margin: float = 1.,
        num_explorative_rollouts: int | None = None,
        dim_explorative_latent: int = 0,
        explorative_latent_scale: float = 0.25,
        antithetic_explorative_latent: bool = True,
        state_normalizer: WelfordNormalizer | bool | None = None,
        physics_prior: Module | Callable | None = None,
        dim_physics_params: int | None = None,
        structured_physics_prior: bool = False,
        zero_init_physics_pred: bool = True,
        physics_reg_weight: float = 0.,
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
        assert physics_reg_weight >= 0.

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

        self.state_normalizer = resolve_normalizer(state_normalizer, data_shape = dim_state)

        mlp_klass = MLP if not normed_mlp else NormedMLP

        dim_in = dim_state + dim_action + dim_sim_context + dim_drop_flags + dim_step_context + dim_explorative_latent

        # backbone

        self.transition_mlp = mlp_klass(dim_in, *dim_hiddens, activation = activation, activate_last = True)

        # predictions

        self.physics_prior = physics_prior
        self.structured_input = structured_physics_prior
        dim_physics_params = default(dim_physics_params, physics_prior.dim_in if isinstance(physics_prior, LagrangianPrior) else 0)
        assert dim_physics_params >= 0 and not (dim_physics_params > 0 and not exists(physics_prior))

        dim_embed = last(dim_hiddens)
        self.to_state_pred = Linear(dim_embed, dim_state) if (pred_residual_state or not exists(physics_prior)) else None
        self.to_physics_pred = Linear(dim_embed, dim_physics_params) if dim_physics_params > 0 else None
        self.to_reward_pred = Linear(dim_embed, 1) if pred_reward else None
        self.to_terminal_pred = Linear(dim_embed, 1) if pred_terminal else None
        self.to_contact_pred = Linear(dim_embed, num_contacts) if num_contacts > 0 else None
        self.has_neural_heads = any(exists(h) for h in (self.to_state_pred, self.to_physics_pred, self.to_reward_pred, self.to_terminal_pred, self.to_contact_pred))
        self.dim_embed = dim_embed if self.has_neural_heads else 0

        assert not ((use_gru or recirculate) and not self.has_neural_heads), '`use_gru` / `recirculate` requires at least one neural prediction head'
        self.gru = resolve_gru(use_gru, dim_embed, residual = gru_residual, recirculate = recirculate, dim_initial = dim_hiddens[0])
        self.has_gru = exists(self.gru)

        self.pred_reward = pred_reward
        self.pred_terminal = pred_terminal
        self.num_contacts = num_contacts
        self.physics_reg_weight = float(physics_reg_weight)
        self.has_physics_reg = physics_reg_weight > 0.

        # zero init residual & physics heads

        if pred_residual_state and exists(self.to_state_pred):
            torch.nn.init.zeros_(self.to_state_pred.weight)
            torch.nn.init.zeros_(self.to_state_pred.bias)

        if exists(self.to_physics_pred) and zero_init_physics_pred:
            torch.nn.init.zeros_(self.to_physics_pred.weight)
            torch.nn.init.zeros_(self.to_physics_pred.bias)

        if exists(self.to_terminal_pred):
            torch.nn.init.constant_(self.to_terminal_pred.bias, terminal_init_bias)

        self.dim_step_context = dim_step_context
        self.has_step_context = dim_step_context > 0
        self.pred_residual_state = pred_residual_state

        # losses (temporal decay rho^t - Hansen et al. 2024; training noise - Sanchez-Gonzalez et al. 2020; jacobian reg - Fang et al. 2025)

        self.state_loss_weight = state_loss_weight
        self.reward_loss_weight = reward_loss_weight
        self.terminal_loss_weight = terminal_loss_weight
        self.contact_loss_weight = float(contact_loss_weight)
        self.rollout_loss_decay = float(rollout_loss_decay)
        self.state_noise_scale = float(state_noise_scale)
        self.jacobian_reg_weight = float(jacobian_reg_weight)
        self.jacobian_reg_margin = float(jacobian_reg_margin)

    def rollout(
        self,
        state: State,
        actions,                                 # (b time dim_action)
        next_states: State,                      # (b time ...)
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

        # update running stats once on real logged states [s_0, ..., s_k], never on predicted states

        self.maybe_update_normalizer(state, next_states, update_normalizer, is_seq = True)

        state, inverse_state = flatten_state_with_inverse(state)
        next_states = flatten_state(next_states, match = inverse_state)

        # coupled privileged dropout drawn once per trajectory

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

        explorative_latent = None

        if self.dim_explorative_latent > 0:
            explorative_latent = sample_explorative_latent(
                orig_batch,
                k,
                self.dim_explorative_latent,
                antithetic = self.antithetic_explorative_latent,
                scale = default(explorative_latent_scale, self.explorative_latent_scale),
                device = state.device,
                dtype = state.dtype
            )

        # accumulants

        all_preds = []
        all_losses = []
        total_loss = state.new_zeros(orig_batch * k)

        # rollout across timesteps

        for time_index, step_weight in enumerate(step_weights):
            action = actions[:, time_index]
            next_state = next_states[:, time_index]

            cur_step_context = step_context[:, time_index] if exists(step_context) else None
            next_terminal = next_terminals[:, time_index] if exists(next_terminals) else None
            next_reward = next_rewards[:, time_index] if exists(next_rewards) else None
            next_contact = next_contacts[:, time_index] if exists(next_contacts) else None
            step_contact_mask = (contact_mask if contact_mask.ndim == 1 else contact_mask[:, time_index]) if exists(contact_mask) else None
            step_reset = episode_starts[:, time_index] if exists(episode_starts) else None

            # scale step-0 jacobian reg by (num_steps / step_weight) so (wm_loss / num_steps) has exact weight `jac_weight`

            step_jac_weight = (jac_weight * num_steps / step_weight) if (time_index == 0 and jac_weight > 0.) else 0.

            step_state = inverse_state(state) if self.structured_input else state
            step_next_state = inverse_state(next_state) if self.structured_input else next_state

            loss, pred, losses, hidden = self(
                step_state,
                action,
                sim_context,
                step_next_state,
                next_terminal,
                next_reward,
                next_contact,
                step_context = cur_step_context,
                contact_mask = step_contact_mask,
                explorative_latent = explorative_latent,
                jacobian_reg_weight = step_jac_weight,
                reduce_loss = False,
                update_normalizer = False,
                apply_sim_context_dropout = False,
                apply_privileged_state_dropout = False,
                drop_sim_context = drop_sim,
                drop_privileged_state = drop_priv,
                hidden = hidden,
                reset = step_reset,
                return_hidden = True
            )

            total_loss = total_loss + step_weight * loss

            all_preds.append(pred if self.structured_input else pred._replace(state = inverse_state(pred.state)))
            all_losses.append(Losses(*(t.mean() if exists(t) else None for t in losses)))

            state = flatten_state(pred.state, match = inverse_state) if self.structured_input else pred.state # feed prediction back in
            if exists(tf_unpriv_mask):
                state = einx.where('b, b d, b d -> b d', tf_unpriv_mask, next_state, state)

        out = (reduce_explorative_loss(total_loss, k), all_preds, all_losses)
        return (*out, hidden) if return_hidden else out

    def forward(
        self,
        state: State,                           # (b dim_state) or (b dim_obs)
        action,                                 # (b dim_action) or discrete indices
        sim_context: Tensor | None = None,      # (b dim_sim_context)
        next_state: State | None = None,
        next_terminal: Tensor | None = None,
        next_reward: Tensor | None = None,
        next_contacts: Tensor | None = None,    # (b num_contacts)
        *,
        step_context: State | None = None,      # (b dim_step_context) or dict
        contact_mask: Tensor | None = None,     # (b,) or (b num_contacts)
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
        flat_next_state = flatten_state(next_state, match = inverse_state) if exists(next_state) else None

        is_obs_only = self.has_privileged_state and size(flat_state, '... [d]') == self.dim_obs
        self.maybe_update_normalizer(state, next_state, update_normalizer, is_obs_only = is_obs_only)

        state = flat_state

        if self.has_discrete_actions and not action.is_floating_point():
            action = to_one_hot(action, self.num_discrete_actions, state.dtype)

        assert action.ndim == 2, 'use `rollout` for a rollout loss'

        drop_sim, drop_priv = self.sample_dropout(
            size(state, '[b] ...'), state.device,
            sim_context = sim_context,
            apply_sim = apply_sim_context_dropout,
            apply_priv = apply_privileged_state_dropout and not is_obs_only,
            drop_sim_context = drop_sim_context,
            drop_privileged_state = drop_privileged_state
        )
        sim_context, sim_flag = self.resolve_sim_context(state, sim_context, apply_dropout = False, drop_mask = drop_sim, return_drop_flag = True)
        step_context = resolve_step_context(state, step_context, self.dim_step_context)

        explorative_latent = resolve_explorative_latent(state, explorative_latent, self.dim_explorative_latent)

        # world model is just a forward dynamics model f(s, a, [sim_ctx, step_ctx, z]) -> s'

        normalize = self.state_normalizer.normalize if exists(self.state_normalizer) else identity
        denormalize = self.state_normalizer.denormalize if exists(self.state_normalizer) else identity
        norm_state, priv_flag = self.normalize_and_mask_state(state, drop_privileged = drop_priv, return_drop_flag = True)

        need_loss = exists(flat_next_state) or exists(next_terminal) or exists(next_reward) or exists(next_contacts)
        jac_weight = float(default(jacobian_reg_weight, self.jacobian_reg_weight))
        apply_jac_reg = need_loss and self.training and torch.is_grad_enabled() and jac_weight > 0.

        if apply_jac_reg and not norm_state.requires_grad:
            norm_state = norm_state.detach().requires_grad_(True)

        if self.has_neural_heads:
            embed, next_hidden = run_recurrent(
                self.transition_mlp,
                compact(norm_state, action, sim_context, sim_flag, priv_flag, step_context, explorative_latent),
                self.gru,
                hidden = hidden,
                reset = reset
            )
        else:
            assert not exists(hidden), '`hidden` passed to a non-recurrent world model'
            embed, next_hidden = None, None

        # physics prior - Xing et al. (2026)

        physics_params = self.to_physics_pred(embed) if exists(self.to_physics_pred) else None

        priv_dropped = is_obs_only or (exists(drop_priv) and drop_priv is not False)
        prior_next_state = None
        if exists(self.physics_prior):
            raw_state = denormalize(norm_state) if (apply_jac_reg or priv_dropped) else state
            prior_state = inverse_state(raw_state) if self.structured_input else raw_state
            prior_args = (prior_state, action, physics_params) if exists(physics_params) else (prior_state, action)
            prior_kwargs = dict(sim_context = sim_context) if exists(sim_context) else dict()
            prior_next_state = flatten_state(self.physics_prior(*prior_args, **prior_kwargs), match = inverse_state)

        if exists(self.to_state_pred):
            pred_state = self.to_state_pred(embed)
            base_norm_state = (normalize(prior_next_state) if exists(prior_next_state) else norm_state) if self.pred_residual_state else 0.
            pred_norm_next_state = pred_state + base_norm_state
            pred_next_state = denormalize(pred_norm_next_state)
        else:
            pred_next_state = prior_next_state
            pred_norm_next_state = normalize(prior_next_state) if need_loss else None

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

        # outputs

        reconstitute = identity if is_obs_only else inverse_state
        pred = Predictions(reconstitute(pred_next_state), pred_terminal, pred_reward, pred_contacts, embed)

        # maybe loss

        if not need_loss:
            return (pred, next_hidden) if return_hidden else pred

        total_loss = state.new_zeros(size(state, '[b] d'))
        state_loss = reward_loss = terminal_loss = contact_loss = None

        if exists(flat_next_state):
            target_norm_next_state = normalize(flat_next_state)
            state_loss = reduce(F.mse_loss(target_norm_next_state, pred_norm_next_state, reduction = 'none'), 'b d -> b', 'mean')
            total_loss = total_loss + state_loss * self.state_loss_weight

        if exists(physics_params) and self.has_physics_reg:
            total_loss = total_loss + reduce(physics_params.pow(2), 'b d -> b', 'mean') * self.physics_reg_weight

        if apply_jac_reg:
            jac_loss = state_jacobian_hinge_loss(pred_norm_next_state, norm_state, margin = self.jacobian_reg_margin)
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

        losses = Losses(state_loss, terminal_loss, reward_loss, contact_loss)

        if reduce_loss:
            total_loss = total_loss.mean()
            losses = Losses(*(t.mean() if exists(t) else None for t in losses))

        return (total_loss, pred, losses, next_hidden) if return_hidden else (total_loss, pred, losses)

# main class

Rollout = namedtuple('Rollout', ('states', 'actions', 'terminals', 'rewards', 'uncertainties', 'contacts', 'world_model_embeds', 'embeds'), defaults = (None, None, None, None))

class SuperMimic(Module):
    def __init__(
        self,
        *,
        actor: MLP | NormedMLP | Module,
        world_model: WorldModel | Module,
        critic: Module | None = None,
        structured_actor: bool | None = None,
        structured_critic: bool | None = None,
        use_ema_critic = False,
        critic_ema_decay = 0.99,
        critic_ema_kwargs: dict = dict(),
        observation_noise_scale = None,
        actor_obs_key: str | tuple[str, ...] | None = None,
        state_to_obs: Callable[[State, Tensor | None], State] | None = None,
        critic_state_key: str | tuple[str, ...] | None = None,
        obs_history: HistoryWindow | int | None = None,
        action_history: HistoryWindow | int | None = None,
        goal_window: HistoryWindow | int | None = None,
        obs_normalizer: WelfordNormalizer | bool | None = None,
        wm_action_fn: Callable | None = None,
        reward_fn: Module | Callable | None = None,
        termination_fn: Module | Callable | None = None,
        action_smoothness_weight: float = 0.,
        epistemic_penalty_weight: float = 0.,
        discount_factor = 0.99,
        weight_critic_by_survival = True,
        discrete_action_temperature = 1.,
        num_explorative_rollouts: int | None = None,
        dim_explorative_latent: int = 0,
        explorative_latent_scale: float = 0.25,
        antithetic_explorative_latent: bool = True,
        wm_explorative_latent_scale: float = 0.,
        use_median_grad_clip: bool | None = None,
        median_grad_clip_mult = 10.,
        risk_aversion: float = 0.,
        normalize_actor_loss_by_popart: bool = False,
        use_world_model_embed: bool | None = None,
        dim_world_model_embed_out: int | None = None,
        world_model_embed_encoder: Module | None = None,
        detach_world_model_embed: bool = True,
        world_model_ttt: Module | None = None,
        actor_ttt: Module | None = None
    ):
        super().__init__()
        assert not (exists(actor_obs_key) and exists(state_to_obs)), 'pass either `actor_obs_key` or `state_to_obs`'

        # explorative rollouts - Gladstone et al. (2026)

        num_explorative_rollouts = default(num_explorative_rollouts, 2 if dim_explorative_latent > 0 else 1)
        assert num_explorative_rollouts >= 1 and dim_explorative_latent >= 0

        self.num_explorative_rollouts = num_explorative_rollouts
        self.dim_explorative_latent = dim_explorative_latent
        self.explorative_latent_scale = explorative_latent_scale
        self.antithetic_explorative_latent = antithetic_explorative_latent
        self.wm_explorative_latent_scale = wm_explorative_latent_scale

        # per-rollout median-relative gradient clipping - Dang & Edelkamp (2026)

        assert median_grad_clip_mult > 0.
        self.use_median_grad_clip = use_median_grad_clip
        self.median_grad_clip_mult = median_grad_clip_mult
        self._action_probe = None

        # risk-averse rollout weighting (0. = uniform base case; > 0 upweights worse rollouts)

        self.risk_aversion = risk_aversion
        self.normalize_actor_loss_by_popart = normalize_actor_loss_by_popart

        # world-model-augmented policy context (unprivileged embed) - Liu et al. (2026, WM-LOCO)

        actor_has_wm_embed = isinstance(actor, BaseActor) and actor.has_wm_embed
        assert not (actor_has_wm_embed and exists(dim_world_model_embed_out)), 'pass `dim_world_model_embed_out` to `actor` when actor accepts `wm_embed`'

        if not exists(world_model_embed_encoder) and exists(dim_world_model_embed_out):
            assert isinstance(world_model, WorldModelEmbedMixin) and world_model.dim_embed > 0, '`world_model` has no neural embed'
            world_model_embed_encoder = WorldModelEmbedEncoder(world_model.dim_embed, dim_world_model_embed_out)

        self.world_model_embed_encoder = world_model_embed_encoder
        self.use_world_model_embed = default(use_world_model_embed, actor_has_wm_embed or exists(world_model_embed_encoder))
        self.detach_world_model_embed = detach_world_model_embed

        if self.use_world_model_embed:
            assert isinstance(world_model, WorldModelEmbedMixin) and world_model.dim_embed > 0, '`world_model` must support neural embeds when `use_world_model_embed = True`'
            assert world_model.can_drop_privileged(), '`world_model` must enable `privileged_dropout > 0` (`sim_context_dropout` / `privileged_state_dropout`) for all privileged inputs when `use_world_model_embed = True`'

        self.actor = actor
        self.world_model = world_model
        self.critic = critic
        self.world_model_ttt = world_model_ttt
        self.actor_ttt = actor_ttt
        self.structured_actor = default(structured_actor, isinstance(actor, StructuredActor))
        self.structured_critic = default(structured_critic, isinstance(critic, Critic))
        self.wm_action_fn = wm_action_fn
        self.reward_fn = reward_fn
        self.termination_fn = termination_fn

        self.dim_action = world_model.dim_action
        self.num_discrete_actions = world_model.num_discrete_actions
        self.has_discrete_actions = len(self.num_discrete_actions) > 0

        assert discrete_action_temperature > 0.
        self.discrete_action_temperature = discrete_action_temperature

        # asymmetric selectors, unfold history windows & smoothness

        self.actor_obs_key = actor_obs_key
        self.state_to_obs = state_to_obs
        self.critic_state_key = critic_state_key

        self.obs_history = resolve_history(obs_history)
        self.action_history = resolve_history(action_history, dim = self.dim_action, lag = 1)
        self.goal_window = resolve_history(goal_window, future = True, pad_mode = 'replicate')
        self.obs_normalizer = resolve_normalizer(obs_normalizer)

        assert epistemic_penalty_weight >= 0., '`epistemic_penalty_weight` must be non-negative'

        self.action_smoothness_weight = action_smoothness_weight
        self.epistemic_penalty_weight = epistemic_penalty_weight

        # optional ema target critic

        self.ema_critic = None

        if use_ema_critic:
            assert exists(critic), '`critic` must be passed when `use_ema_critic = True`'

            ema_kwargs = dict(critic_ema_kwargs)
            ignore_prefixes = set(ema_kwargs.pop('ignore_startswith_names', set())) | {'state_normalizer'}
            if exists(get_popart(critic)):
                ignore_prefixes |= {f'popart.{name}' for name in PopArt.STAT_BUFFERS}

            self.ema_critic = EMA(
                critic,
                include_online_model = False,
                beta = critic_ema_decay,
                update_after_step = 0,
                update_every = 1,
                ignore_startswith_names = ignore_prefixes,
                **ema_kwargs
            )

            critic_norm = critic.state_normalizer if isinstance(critic, Critic) else None
            if isinstance(critic_norm, WelfordNormalizer):
                self.ema_critic.ema_model.state_normalizer = critic_norm

            freeze(self.ema_critic.ema_model).eval()

            if isinstance(critic_norm, WelfordNormalizer):
                critic_norm.train(critic.training)

        # discount factor, for loss as well as gae (once critic is involved)

        self.assoc_scan = AssocScan(reverse = True)
        self.discount_factor = discount_factor
        self.weight_critic_by_survival = weight_critic_by_survival

        # observation noise for the actor

        self.observation_noise_schema = None
        self.observation_noise_dict = None

        if isinstance(observation_noise_scale, dict):
            leaves, _ = tree_flatten_with_inverse(observation_noise_scale)
            if not (exists(actor_obs_key) or exists(state_to_obs)) and all(is_tensor(t) and t.ndim > 0 for t in leaves):
                observation_noise_scale, inv = flatten_state_with_inverse(observation_noise_scale)
                self.observation_noise_schema = inv.schema
            else:
                self.observation_noise_dict, observation_noise_scale = observation_noise_scale, None
        elif exists(observation_noise_scale):
            observation_noise_scale = as_tensor(observation_noise_scale)

        self.register_buffer('observation_noise_scale', observation_noise_scale)

    def train(self, mode = True):
        super().train(mode)
        if exists(self.ema_critic):
            self.ema_critic.ema_model.eval()
            critic_norm = self.critic.state_normalizer if isinstance(self.critic, Critic) else None
            if isinstance(critic_norm, WelfordNormalizer):
                critic_norm.train(mode)
        return self

    def extract_obs(self, state: State, sim_context: Tensor | None = None) -> State:
        if exists(self.state_to_obs):
            return self.state_to_obs(state, sim_context)
        if exists(self.actor_obs_key):
            return select_key(state, self.actor_obs_key)
        if self.use_world_model_embed and self.world_model.has_privileged_state:
            flat = flatten_state(state)
            return flat[..., ~self.world_model.privileged_state_mask.to(flat.device)]
        return state

    def select_unpriv_wm_input(self, full_state: State | None, obs: State | None) -> Tensor | None:
        wm = self.world_model
        wm_unpriv_dim = wm.dim_obs if wm.has_privileged_state else wm.dim_state
        if exists(obs):
            flat_obs = flatten_state(obs)
            if not exists(wm_unpriv_dim) or size(flat_obs, '... [d]') == wm_unpriv_dim:
                return flat_obs
        return flatten_state(full_state) if exists(full_state) else None

    @property
    def actor_has_gru(self) -> bool:
        return isinstance(self.actor, BaseActor) and self.actor.has_gru

    @property
    def target_critic(self):
        return self.ema_critic.ema_model if exists(self.ema_critic) else self.critic

    @torch.no_grad()
    def _sync_ema_popart(self, *, preserve_outputs: bool = True):
        src, ema = get_popart(self.critic), get_popart(self.ema_critic.ema_model)
        if exists(src) and exists(ema) and src is not ema:
            ema.sync_stats_from(src, preserve_outputs = preserve_outputs)

    @torch.no_grad()
    def update_ema(self):
        if exists(self.ema_critic):
            if not self.ema_critic.is_frozen:
                self._sync_ema_popart(preserve_outputs = True)
            self.ema_critic.update()
        return self

    @torch.no_grad()
    def sync_ema_critic(self):
        if exists(self.ema_critic):
            self._sync_ema_popart(preserve_outputs = False)
            self.ema_critic.copy_params_from_model_to_ema()
        return self

    def prepare_critic_inputs(self, states: State, goals: State | None = None, critic: Module | None = None):
        critic = default(critic, self.critic)
        if exists(self.critic_state_key):
            states = select_key(states, self.critic_state_key)
        if not self.structured_critic and not isinstance(critic, Critic):
            states = flatten_state(states)
        if exists(goals):
            goals = flatten_state(goals)
        return states, goals

    def critic_value(
        self,
        states: State,
        goals: State | None = None,
        sim_context: Tensor | None = None,
        *,
        critic: Module | None = None,
        use_target: bool = False,
        update_normalizer: bool = False
    ) -> Tensor:
        critic = default(critic, self.target_critic if use_target else self.critic)
        assert exists(critic), '`critic` was not passed to `SuperMimic`'

        states, goals = self.prepare_critic_inputs(states, goals, critic = critic)
        norm_kwarg = dict(update_normalizer = update_normalizer) if isinstance(critic, Critic) else dict()
        return critic(states, goals, sim_context, **norm_kwarg)

    def call_actor(
        self,
        obs_in,
        goal_in = None,
        cond_in = None,
        past_act_in = None,
        *,
        actor: Module | None = None,
        wm_embed = None,
        explorative_latent = None,
        hidden = None,
        reset = None,
        mask = None
    ):
        actor = default(actor, self.actor)
        actor_has_gru = isinstance(actor, BaseActor) and actor.has_gru
        actor_has_wm_embed = isinstance(actor, BaseActor) and actor.has_wm_embed

        if actor_has_gru and exists(reset) and exists(hidden):
            hidden = actor.reset_hidden(hidden, reset)

        gru_kw = dict(hidden = hidden, return_hidden = True) if actor_has_gru else dict()
        if actor_has_gru and exists(mask):
            gru_kw['mask'] = mask

        wm_feat = self.world_model_embed_encoder(wm_embed) if (exists(wm_embed) and exists(self.world_model_embed_encoder)) else wm_embed
        wm_kw = dict(wm_embed = wm_feat) if (exists(wm_feat) and actor_has_wm_embed) else dict()
        extra_wm = wm_feat if (exists(wm_feat) and not actor_has_wm_embed) else None
        explorative_kw = dict(explorative_latent = explorative_latent) if exists(explorative_latent) else dict()

        if self.structured_actor:
            res = actor(obs_in, goal = goal_in, command = cond_in, past_action = past_act_in, **explorative_kw, **wm_kw, **gru_kw)
        else:
            res = actor(compact(flatten_window(obs_in), flatten_window(past_act_in), flatten_window(goal_in), flatten_window(cond_in), extra_wm), **wm_kw, **gru_kw)

        return res if actor_has_gru else (res, None)

    def policy_optimizer(self, **kwargs):
        from supermimic_pytorch.policy_opt import PolicyOptimizer
        return PolicyOptimizer(self, **kwargs)

    def maybe_one_hot_actions(self, actions, dtype):
        if exists(actions) and self.has_discrete_actions and not actions.is_floating_point():
            return to_one_hot(actions, self.num_discrete_actions, dtype)
        return actions

    def should_median_grad_clip(self, horizon: int, override: bool | None = None) -> bool:
        return default(override, default(self.use_median_grad_clip, horizon > 32))

    def critic_loss(
        self,
        states: State,          # (b t + 1 d)
        rewards,                # (b t)
        pred_terminal = None,   # (b t)
        goals = None,           # (b g) or (b t + 1 g)
        sim_context = None,     # (b c)
        lam = 0.95,
        discount_factor = None,
        weight_by_survival: bool | None = None,
        mask = None,            # (b t)
        truncated = None        # (b t)
    ):
        assert exists(self.critic), '`critic` was not passed to `SuperMimic`'

        discount_factor = default(discount_factor, self.discount_factor)
        weight_by_survival = default(weight_by_survival, self.weight_critic_by_survival)

        if exists(self.critic_state_key):
            states = select_key(states, self.critic_state_key)

        states = tree_map_detach(states) if self.structured_critic else flatten_state(states).detach()
        rewards = rewards.detach()
        pred_terminal = pred_terminal.detach() if exists(pred_terminal) else None
        truncated = truncated.detach() if exists(truncated) else None

        goals, sim_context, mask, truncated = align_batch((goals, sim_context, mask, truncated), size(rewards, '[b] t'))

        if exists(goals):
            goals = flatten_state(goals)
            num_states = size(next(t for t in tree_leaves(states) if is_tensor(t)), 'b [t] d')
            if goals.ndim == 3 and size(goals, 'b [t] d') > num_states:
                goals = goals[:, :num_states]

        with torch.no_grad(), temp_eval(self.target_critic):
            values = self.target_critic(states, goals, sim_context)
            returns = Critic.calc_returns(rewards, values, pred_terminal, discount_factor = discount_factor, lam = lam, truncated = truncated)

        if weight_by_survival and exists(pred_terminal):
            survival_weights = exclusive_cumprod(1. - pred_terminal, dim = -1)
            mask = mask * survival_weights if exists(mask) else survival_weights

        step_states = tree_map_tensor(lambda t: t[:, :-1], states)
        step_goals = goals[:, :-1] if exists(goals) and goals.ndim == 3 else goals

        critic_norm = self.critic.state_normalizer if isinstance(self.critic, Critic) else None
        shared_with_real = isinstance(critic_norm, WelfordNormalizer) and (
            critic_norm is self.world_model.state_normalizer or critic_norm is self.obs_normalizer
        )
        norm_kwarg = dict(update_normalizer = False) if shared_with_real else dict()

        return self.critic(step_states, step_goals, sim_context, returns = returns, mask = mask, **norm_kwarg)

    def actor_loss(
        self,
        rewards,                # (b t) or (b * k t)
        pred_terminal = None,   # (b t) or (b * k t)
        bootstrap_value = None, # (b) or (b * k)
        final_state: State | None = None,     # (b d) or (b * k d)
        final_goal = None,      # (b g) or (b * k g)
        sim_context = None,     # (b c) or (b * k c)
        actions: State | None = None,         # (b t d_a) or (b * k t d_a)
        past_actions: State | None = None,    # (b d_a) or (b p d_a)
        past_mask: Tensor | None = None,      # (b p) or (b,)
        action_smoothness_weight: float | None = None,
        uncertainties: Tensor | None = None,  # (b t) or (b * k t)
        epistemic_penalty_weight: float | None = None,
        discount_factor = None,
        num_explorative_rollouts: int | None = None,
        use_median_grad_clip: bool | None = None,
        median_grad_clip_mult: float | None = None,
        baseline_value: Tensor | None = None, # (b,) optional V(s_0) baseline for advantage risk weighting
        risk_aversion: float | None = None,
        normalize_by_popart: bool | None = None
    ):
        discount_factor = default(discount_factor, self.discount_factor)
        k = default(num_explorative_rollouts, self.num_explorative_rollouts)
        batch_size, horizon = shape(rewards, '[b] [t]')

        sim_context, final_goal, bootstrap_value, past_actions, past_mask, uncertainties = align_batch(
            (sim_context, final_goal, bootstrap_value, past_actions, past_mask, uncertainties),
            batch_size
        )

        if exists(pred_terminal):
            assert size(pred_terminal, 'b [t]') == size(rewards, 'b [t]')
            gates = discount_factor * (1. - pred_terminal)
        else:
            gates = torch.full_like(rewards, discount_factor)

        smoothness_weight = default(action_smoothness_weight, self.action_smoothness_weight)
        if smoothness_weight > 0.:
            assert exists(actions), '`actions` required when `action_smoothness_weight > 0`'
            past_actions = self.maybe_one_hot_actions(past_actions, rewards.dtype)
            rewards = rewards - smoothness_weight * action_smoothness_penalty(actions, past_actions, past_mask = past_mask)

        # epistemic uncertainty penalty - Yu et al. (2020, MOPO); Li, Krause & Hutter (2026, RWM-U)

        epistemic_weight = default(epistemic_penalty_weight, self.epistemic_penalty_weight)
        if epistemic_weight > 0.:
            assert exists(uncertainties), '`uncertainties` required when `epistemic_penalty_weight > 0`'
            assert_shape(uncertainties, 'b n', b = batch_size, n = horizon)
            rewards = rewards - epistemic_weight * uncertainties

        # bootstrap value from frozen critic, unless passed in

        if not exists(bootstrap_value) and exists(self.critic):
            assert exists(final_state), '`final_state` must be passed when `critic` is set'
            final_state, final_goal = self.prepare_critic_inputs(final_state, final_goal, critic = self.target_critic)

            with frozen(self.target_critic, eval = True):
                bootstrap_value = (
                    self.target_critic.actor_value(final_state, final_goal, sim_context)
                    if isinstance(self.target_critic, Critic) else
                    self.target_critic(final_state, final_goal, sim_context)
                )

        if exists(bootstrap_value):
            rewards, _ = pack([rewards, bootstrap_value], 'b *')
            gates, _ = pack([gates, torch.ones_like(bootstrap_value)], 'b *')

        losses = select_explorative_loss(-self.assoc_scan(gates, rewards)[:, 0], k)
        losses = risk_weight_rollout_losses(losses, default(risk_aversion, self.risk_aversion), baseline = baseline_value)

        if default(normalize_by_popart, self.normalize_actor_loss_by_popart):
            popart = get_popart(self.target_critic)
            if exists(popart):
                assert popart.dim_out == 1, 'scalar PopArt required to normalize actor loss'
                losses = losses / popart.std.to(losses)

        if self.should_median_grad_clip(horizon, use_median_grad_clip) and losses.requires_grad:
            assert exists(self._action_probe), 'pass `use_median_grad_clip = True` to `SuperMimic` or `forward`'
            losses = median_clip_rollout_losses(losses, self._action_probe, clip_mult = default(median_grad_clip_mult, self.median_grad_clip_mult))

        return losses.mean()

    def forward(
        self,
        initial_state: State,
        sim_context: Tensor | None = None,
        actor_goals: State | None = None,
        actor_cond: Tensor | None = None,
        references: State | None = None,
        past_obs: State | None = None,
        past_actions: Tensor | None = None,
        past_mask: Tensor | None = None,
        num_rollout_timesteps = 32,
        *,
        step_context: State | None = None,
        past_step_context: State | None = None,
        past_states: State | None = None,
        past_actor_goals: State | None = None,
        past_actor_cond: Tensor | None = None,
        past_episode_starts: Tensor | None = None,
        world_model_hidden: Tensor | list[Tensor | None] | None = None,
        actor_hidden: Tensor | None = None,
        world_model_embed_cache: WorldModelEmbedCache | None = None,
        warmup_world_model_hidden: bool = True,
        warmup_actor_hidden: bool = True,
        detach_actor_warmup: bool = False,
        detach_world_model_embed: bool | None = None,
        num_explorative_rollouts: int | None = None,
        explorative_latent_scale: float | None = None,
        wm_explorative_latent_scale: float | None = None,
        update_normalizer: bool | None = None,
        use_median_grad_clip: bool | None = None,
        world_model_fast_state: dict | None = None,
        actor_fast_state: dict | None = None
    ):
        if exists(world_model_fast_state):
            assert exists(self.world_model_ttt), '`world_model_ttt` must be passed to `SuperMimic` when `world_model_fast_state` is used'
        if exists(actor_fast_state):
            assert exists(self.actor_ttt), '`actor_ttt` must be passed to `SuperMimic` when `actor_fast_state` is used'

        wm_ttt_ctx = self.world_model_ttt.use(world_model_fast_state) if exists(world_model_fast_state) else nullcontext()
        actor_ttt_ctx = self.actor_ttt.use(actor_fast_state) if exists(actor_fast_state) else nullcontext()

        with wm_ttt_ctx, actor_ttt_ctx:
            return self._forward_rollout(
                initial_state,
                sim_context = sim_context,
                actor_goals = actor_goals,
                actor_cond = actor_cond,
                references = references,
                past_obs = past_obs,
                past_actions = past_actions,
                past_mask = past_mask,
                num_rollout_timesteps = num_rollout_timesteps,
                step_context = step_context,
                past_step_context = past_step_context,
                past_states = past_states,
                past_actor_goals = past_actor_goals,
                past_actor_cond = past_actor_cond,
                past_episode_starts = past_episode_starts,
                world_model_hidden = world_model_hidden,
                actor_hidden = actor_hidden,
                world_model_embed_cache = world_model_embed_cache,
                warmup_world_model_hidden = warmup_world_model_hidden,
                warmup_actor_hidden = warmup_actor_hidden,
                detach_actor_warmup = detach_actor_warmup,
                detach_world_model_embed = detach_world_model_embed,
                num_explorative_rollouts = num_explorative_rollouts,
                explorative_latent_scale = explorative_latent_scale,
                wm_explorative_latent_scale = wm_explorative_latent_scale,
                update_normalizer = update_normalizer,
                use_median_grad_clip = use_median_grad_clip
            )

    def _forward_rollout(
        self,
        initial_state: State,
        sim_context: Tensor | None = None,
        actor_goals: State | None = None,
        actor_cond: Tensor | None = None,
        references: State | None = None,
        past_obs: State | None = None,
        past_actions: Tensor | None = None,
        past_mask: Tensor | None = None,
        num_rollout_timesteps = 32,
        *,
        step_context: State | None = None,
        past_step_context: State | None = None,
        past_states: State | None = None,
        past_actor_goals: State | None = None,
        past_actor_cond: Tensor | None = None,
        past_episode_starts: Tensor | None = None,
        world_model_hidden: Tensor | list[Tensor | None] | None = None,
        actor_hidden: Tensor | None = None,
        world_model_embed_cache: WorldModelEmbedCache | None = None,
        warmup_world_model_hidden: bool = True,
        warmup_actor_hidden: bool = True,
        detach_actor_warmup: bool = False,
        detach_world_model_embed: bool | None = None,
        num_explorative_rollouts: int | None = None,
        explorative_latent_scale: float | None = None,
        wm_explorative_latent_scale: float | None = None,
        update_normalizer: bool | None = None,
        use_median_grad_clip: bool | None = None
    ):
        world_model = self.world_model
        k = default(num_explorative_rollouts, self.num_explorative_rollouts)
        assert k >= 1

        orig_batch = batch_size_of(initial_state)

        for module in world_model.modules():
            if isinstance(module, WelfordNormalizer):
                module.init_stats(initial_state)

        if exists(self.obs_normalizer):
            init_obs = self.extract_obs(initial_state, sim_context)
            if default(update_normalizer, self.training):
                self.obs_normalizer.update(init_obs)
            else:
                self.obs_normalizer.init_stats(init_obs)

        actor_has_gru = self.actor_has_gru
        world_model_has_gru = world_model.has_gru
        assert actor_has_gru or not exists(actor_hidden), '`actor_hidden` passed to a non-recurrent actor'
        assert world_model_has_gru or not exists(world_model_hidden), '`world_model_hidden` passed to a non-recurrent world model'
        assert self.use_world_model_embed or not exists(world_model_embed_cache), '`world_model_embed_cache` passed when `use_world_model_embed = False`'

        wm_dim_step_context = world_model.dim_step_context
        flat_init_state = flatten_state(initial_state)
        resolve_step_context_seq(flat_init_state, step_context, wm_dim_step_context, num_rollout_timesteps, allow_longer = True)

        # stream 1 warmup: privileged analytic-gradient world model hidden state

        has_obs_selector = exists(self.actor_obs_key) or exists(self.state_to_obs) or (self.use_world_model_embed and world_model.has_privileged_state)
        world_model_past_states = default(past_states, None if has_obs_selector else past_obs)
        if world_model_has_gru and warmup_world_model_hidden and exists(world_model_past_states) and exists(past_actions):
            past_wm_states, past_wm_actions, past_wm_mask, past_wm_step_context = align_past_prefix(
                world_model_past_states, past_actions, past_mask,
                self.num_discrete_actions, flat_init_state.dtype,
                past_step_context = past_step_context
            )
            warmup_step_context_kwargs = dict(past_step_context = past_wm_step_context) if wm_dim_step_context > 0 else dict()
            with frozen(world_model, eval = True):
                world_model_hidden = world_model.warmup_hidden(
                    past_wm_states, past_wm_actions, sim_context,
                    past_mask = past_wm_mask, hidden = world_model_hidden, detach = True,
                    **warmup_step_context_kwargs
                )

        # stream 2 warmup: unprivileged world-model embed cache (unless warmed in lockstep with actor GRU)

        lockstep_actor_wm_warmup = self.use_world_model_embed and actor_has_gru and warmup_actor_hidden and exists(past_obs)
        wm_embed_cache = world_model_embed_cache

        if self.use_world_model_embed and not lockstep_actor_wm_warmup:
            unpriv_past = self.select_unpriv_wm_input(past_states, past_obs)
            if warmup_world_model_hidden and exists(unpriv_past) and exists(past_actions):
                past_u_obs, past_u_act, past_u_mask, past_u_sc = align_past_prefix(
                    unpriv_past, past_actions, past_mask,
                    self.num_discrete_actions, flat_init_state.dtype,
                    past_step_context = past_step_context
                )
                with frozen(world_model, eval = True):
                    wm_embed_cache = world_model.warmup_embed(
                        past_u_obs, past_u_act,
                        past_step_context = past_u_sc if wm_dim_step_context > 0 else None,
                        past_mask = past_u_mask, cache = wm_embed_cache, detach = True
                    )
            elif not exists(wm_embed_cache):
                wm_embed_cache = world_model.init_embed_cache(orig_batch, device = flat_init_state.device, dtype = flat_init_state.dtype)

        initial_state, sim_context, step_context, actor_goals, past_actor_goals, actor_cond, past_actor_cond, references, past_obs, past_states, past_actions, past_mask, past_episode_starts, past_step_context, world_model_hidden, actor_hidden, wm_embed_cache = repeat_batch(
            (initial_state, sim_context, step_context, actor_goals, past_actor_goals, actor_cond, past_actor_cond, references, past_obs, past_states, past_actions, past_mask, past_episode_starts, past_step_context, world_model_hidden, actor_hidden, wm_embed_cache),
            k
        )

        state, inverse_state = flatten_state_with_inverse(initial_state, match = self.observation_noise_schema)
        batch_size, device, dtype = size(state, '[b] ...'), state.device, state.dtype

        explorative_latent = None

        if self.dim_explorative_latent > 0:
            explorative_latent = sample_explorative_latent(
                orig_batch,
                k,
                self.dim_explorative_latent,
                antithetic = self.antithetic_explorative_latent,
                scale = default(explorative_latent_scale, self.explorative_latent_scale),
                device = device,
                dtype = dtype
            )

        if exists(actor_goals) and exists(self.goal_window):
            if exists(past_actor_goals):
                past_actor_goals = ensure_seq(past_actor_goals)
                past_len = size(flatten_state(past_actor_goals), 'b [t] d')
                all_goals = self.goal_window(tree_map(lambda a, b: cat((a, b), dim = 1), past_actor_goals, actor_goals))
                past_actor_goals = tree_map_tensor(lambda t: t[:, :past_len], all_goals)
                actor_goals = tree_map_tensor(lambda t: t[:, past_len:past_len + num_rollout_timesteps], all_goals)
            else:
                actor_goals = tree_map_tensor(lambda t: t[:, :num_rollout_timesteps], self.goal_window(actor_goals))

        past_actions = self.maybe_one_hot_actions(past_actions, dtype)

        structured = self.structured_actor
        if not structured and exists(explorative_latent):
            if exists(actor_cond) and actor_cond.ndim == 3:
                actor_cond = cat((actor_cond, repeat(explorative_latent, 'b d -> b t d', t = size(actor_cond, 'b [t] d'))), dim = -1)
            else:
                actor_cond = safe_cat((actor_cond, explorative_latent), dim = -1)

        def step_actor(obs_in, goal_in, cond_in, past_act_in, *, wm_embed = None, hidden = None, mask = None):
            return self.call_actor(obs_in, goal_in, cond_in, past_act_in, wm_embed = wm_embed, explorative_latent = explorative_latent, hidden = hidden, mask = mask)

        norm_past_obs = self.obs_normalizer.normalize(past_obs) if (exists(self.obs_normalizer) and exists(past_obs)) else past_obs
        obs_cache = act_cache = None

        if actor_has_gru and warmup_actor_hidden and exists(norm_past_obs):
            norm_past_obs = ensure_seq(norm_past_obs)
            past_len = size(flatten_state(norm_past_obs), 'b [t] d')
            warm_mask = slice_right_at_dim(pad_right_ndim_to(past_mask, 2), past_len, dim = 1) if exists(past_mask) else None
            warm_act = slice_right_at_dim(ensure_seq(past_actions), past_len, dim = 1) if exists(past_actions) else None
            warm_goals = ensure_seq(past_actor_goals) if exists(past_actor_goals) else None
            warm_cond = slice_right_at_dim(ensure_seq(past_actor_cond), past_len, dim = 1) if exists(past_actor_cond) else None
            warm_resets = pad_right_ndim_to(past_episode_starts, 2).bool() if exists(past_episode_starts) else None
            act_len = size(warm_act, 'b [t] d') if exists(warm_act) else 0
            act_offset = past_len - act_len
            act_cache = self.action_history.init_cache(batch_size, self.dim_action, device = device, dtype = dtype) if exists(self.action_history) else None

            if lockstep_actor_wm_warmup:
                if not exists(wm_embed_cache):
                    wm_embed_cache = world_model.init_embed_cache(batch_size, device = device, dtype = dtype)
                unpriv_warm = self.select_unpriv_wm_input(past_states, past_obs)
                unpriv_warm = slice_right_at_dim(ensure_seq(unpriv_warm), act_len, dim = 1) if (exists(unpriv_warm) and act_len > 0) else None
                warm_wm_sc = slice_right_at_dim(ensure_seq(flatten_state(past_step_context)), act_len, dim = 1) if (exists(past_step_context) and wm_dim_step_context > 0 and act_len > 0) else None

            with (torch.no_grad() if detach_actor_warmup else nullcontext()):
                for j in range(past_len):
                    step_mask = warm_mask[:, j] if exists(warm_mask) else None
                    step_reset = warm_resets[:, j] if (exists(warm_resets) and j < warm_resets.shape[1]) else None
                    p_obs = tree_map_tensor(lambda t: t[:, j], norm_past_obs)
                    if exists(self.obs_history):
                        p_obs, obs_cache = self.obs_history.step(p_obs, obs_cache, mask = step_mask, reset = step_reset)
                    if exists(self.action_history) and exists(step_reset):
                        act_cache = self.action_history.reset(act_cache, step_reset)
                    p_act = self.action_history.read(act_cache) if exists(self.action_history) else None
                    p_goal = tree_map_tensor(lambda t: t[:, j], warm_goals) if exists(warm_goals) else (tree_map_tensor(lambda t: t[:, 0], actor_goals) if exists(actor_goals) else None)
                    p_wm_embed = wm_embed_cache.embed if lockstep_actor_wm_warmup else None
                    p_cond = warm_cond[:, j] if exists(warm_cond) else (actor_cond[:, 0] if (exists(actor_cond) and actor_cond.ndim == 3) else actor_cond)
                    _, actor_hidden = step_actor(p_obs, p_goal, p_cond, p_act, wm_embed = p_wm_embed, hidden = actor_hidden, mask = step_mask)
                    if j >= act_offset:
                        act_idx = j - act_offset
                        if exists(self.action_history):
                            act_cache = self.action_history.push(warm_act[:, act_idx], act_cache, mask = step_mask)
                        if lockstep_actor_wm_warmup and warmup_world_model_hidden and exists(unpriv_warm):
                            with frozen(world_model, eval = True), torch.no_grad():
                                wm_embed_cache = world_model.update_embed_cache(
                                    wm_embed_cache,
                                    unpriv_warm[:, act_idx],
                                    warm_act[:, act_idx],
                                    step_context = warm_wm_sc[:, act_idx] if exists(warm_wm_sc) else None,
                                    mask = step_mask
                                )

            if exists(warm_resets) and warm_resets.shape[1] > past_len:
                init_reset = warm_resets[:, past_len]
                if exists(self.obs_history):
                    obs_cache = self.obs_history.reset(obs_cache, init_reset)
                if exists(self.action_history):
                    act_cache = self.action_history.reset(act_cache, init_reset)
        else:
            obs_cache = self.obs_history.push(norm_past_obs, mask = past_mask) if (exists(self.obs_history) and exists(norm_past_obs)) else None
            act_cache = self.action_history.init_cache(batch_size, self.dim_action, past = past_actions, mask = past_mask, device = device, dtype = dtype) if exists(self.action_history) else None

        # rollout actor within frozen world model

        states, actions, rewards, terminals, uncertainties, contacts, wm_embeds, embeds = [state], [], [], [], [], [], [], []

        probe_actions = torch.is_grad_enabled() and self.should_median_grad_clip(num_rollout_timesteps, use_median_grad_clip)
        action_probe = None

        obs_noise = default(self.observation_noise_dict, self.observation_noise_scale)
        structured_wm = world_model.structured_input
        is_latent_wm = world_model.is_latent
        detach_wm_embed = default(detach_world_model_embed, self.detach_world_model_embed)

        wm_dim_latent = world_model.dim_explorative_latent
        wm_latent_scale = default(wm_explorative_latent_scale, self.wm_explorative_latent_scale)
        wm_explorative_kwarg = dict()

        if wm_dim_latent > 0 and wm_latent_scale > 0.:
            wm_latent = torch.randn((orig_batch, wm_dim_latent), device = device, dtype = dtype) * (wm_latent_scale * (wm_dim_latent ** -0.5))
            wm_explorative_kwarg = dict(explorative_latent = repeat_batch(wm_latent, k))

        with frozen(world_model, eval = True):
            latent = world_model.encode(state) if is_latent_wm else None
            step_world_model = world_model.forward_from_latent if is_latent_wm else world_model

            for t in range(num_rollout_timesteps):
                noisy_obs = add_observation_noise(self.extract_obs(inverse_state(state), sim_context), obs_noise)
                obs = self.obs_normalizer.normalize(noisy_obs) if exists(self.obs_normalizer) else noisy_obs

                if exists(self.obs_history):
                    obs, obs_cache = self.obs_history.step(obs, obs_cache)

                past_action = self.action_history.read(act_cache) if exists(self.action_history) else None
                actor_goal = tree_map_tensor(lambda tensor: tensor[:, t], actor_goals) if exists(actor_goals) else None
                step_context_frame = tree_map_tensor(lambda tensor: tensor[:, t], step_context) if exists(step_context) else None

                cur_wm_embed = wm_embed_cache.embed if self.use_world_model_embed else None
                if exists(cur_wm_embed):
                    wm_embeds.append(cur_wm_embed)

                step_actor_cond = actor_cond[:, t] if (exists(actor_cond) and actor_cond.ndim == 3) else actor_cond
                action, actor_hidden = step_actor(obs, actor_goal, step_actor_cond, past_action, wm_embed = cur_wm_embed, hidden = actor_hidden)

                if self.has_discrete_actions:
                    if is_tensor(action) and len(self.num_discrete_actions) > 1:
                        action = action.split(self.num_discrete_actions, dim = -1)

                    action = MultiCategorical(action).sample(
                        temperature = self.discrete_action_temperature,
                        differentiable = True
                    )

                if probe_actions and action.requires_grad:
                    if not exists(action_probe):
                        action_probe = action.new_zeros((batch_size, num_rollout_timesteps, *action.shape[1:]), requires_grad = True)
                    action = action + action_probe[:, t]

                if exists(self.action_history):
                    act_cache = self.action_history.push(action, act_cache)

                wm_action = action
                if exists(self.wm_action_fn):
                    step_reference = slice_step_reference(references, t, num_rollout_timesteps)
                    wm_action = self.wm_action_fn(
                        action,
                        step = t,
                        state = inverse_state(state),
                        actor_goal = actor_goal,
                        reference = step_reference,
                        step_context = step_context_frame,
                        sim_context = sim_context
                    )

                # stream 2: advance unprivileged world-model embed for step t + 1

                if self.use_world_model_embed and t < num_rollout_timesteps - 1:
                    with (torch.no_grad() if detach_wm_embed else nullcontext()):
                        wm_embed_cache = world_model.update_embed_cache(
                            wm_embed_cache,
                            self.select_unpriv_wm_input(state, noisy_obs),
                            wm_action,
                            step_context = step_context_frame
                        )

                # stream 1: advance privileged world model for analytic policy gradients

                world_model_in = latent if is_latent_wm else (inverse_state(state) if structured_wm else state)
                world_model_gru_kwargs = dict(hidden = world_model_hidden, return_hidden = True) if world_model_has_gru else dict()
                world_model_step_context_kwargs = dict(step_context = step_context_frame) if exists(step_context_frame) else dict()

                res = step_world_model(world_model_in, wm_action, sim_context, **wm_explorative_kwarg, **world_model_gru_kwargs, **world_model_step_context_kwargs)
                pred, world_model_hidden = res if world_model_has_gru else (res, None)
                latent = pred.latent if is_latent_wm else None

                state = flatten_state(pred.state, match = inverse_state) if structured_wm else pred.state
                states.append(state)
                actions.append(action)
                rewards.append(pred.reward)
                terminals.append(pred.terminal)
                contacts.append(pred.contacts)
                embeds.append(getattr(pred, 'embed', None))
                if isinstance(pred, EnsemblePredictions):
                    uncertainties.append(pred.epistemic_uncertainty)

        states = inverse_state(rearrange(states, 't b ... -> b t ...'))
        actions = rearrange(actions, 't b ... -> b t ...')
        uncertainties = rearrange(uncertainties, 't b -> b t') if uncertainties and exists(uncertainties[0]) else None
        contacts = rearrange(contacts, 't b c -> b t c') if contacts and exists(contacts[0]) else None
        wm_embeds = rearrange(wm_embeds, 't b d -> b t d') if wm_embeds else None
        embeds = rearrange(embeds, 't b d -> b t d') if embeds and exists(embeds[0]) else None

        if exists(self.reward_fn) or exists(self.termination_fn):
            next_states = tree_map_tensor(lambda x: x[:, 1:], states)

        if exists(self.reward_fn):
            rewards = self.reward_fn(
                next_states,
                references,
                actions = actions,
                past_actions = past_actions,
                past_mask = past_mask,
                sim_context = sim_context
            )
        else:
            rewards = rearrange(rewards, 't b -> b t') if rewards and exists(rewards[0]) else None

        if exists(self.termination_fn):
            terminals = self.termination_fn(next_states, references)
        else:
            terminals = rearrange(terminals, 't b -> b t') if terminals and exists(terminals[0]) else None

        self._action_probe = action_probe

        return Rollout(states, actions, terminals, rewards, uncertainties, contacts, wm_embeds, embeds)
