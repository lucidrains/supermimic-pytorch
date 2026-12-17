from __future__ import annotations

from collections import namedtuple
from dataclasses import asdict, dataclass, field, fields
from hashlib import sha256
import json
from pathlib import Path
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor, as_tensor, cat
from torch.nn import GRU, Linear, Module, Sequential, SiLU, init

from einops import einsum, pack, rearrange, reduce, unpack
from torch_einops_utils import pad_right_at_dim, safe_cat
from x_mlps_pytorch.normed_mlp import MLP as NormedMLP

from supermimic_pytorch.supermimic import HistoryWindow, WorldModel, default, exists

# types

MergeMethod = Literal['linear', 'slerp', 'task_arithmetic', 'ties', 'dare_ties']
RoutingMode = Literal['discrete', 'soft']

CommanderDecision = namedtuple('CommanderDecision', (
    'skill_ids',
    'skill_weights',
    'cmd',
    'residual',
    'residual_gate'
))

# helpers

def _state_hash(state_dict: dict[str, Tensor]) -> str:
    digest = sha256()
    for key in sorted(state_dict):
        digest.update(key.encode())
        digest.update(state_dict[key].detach().cpu().float().numpy().tobytes()[:256])
    return digest.hexdigest()[:12]

def _cpu_state_dict(module: Module) -> dict[str, Tensor]:
    return {k: v.detach().cpu() for k, v in module.state_dict().items()}

def _spec_from_dict(cls, data: dict):
    valid = {f.name for f in fields(cls)}
    kwargs = {
        k: tuple(v) if isinstance(v, list) else (dict(v) if isinstance(v, dict) else v)
        for k, v in data.items() if k in valid
    }

    if not kwargs.get('sensor_type') and int(kwargs.get('dim_sensor', 0)) > 0:
        kwargs['sensor_type'] = 'custom'

    return cls(**kwargs)

def _init_gru(gru: GRU):
    for name, param in gru.named_parameters():
        if 'weight_' in name:
            init.orthogonal_(param, gain = 1.)
        elif 'bias' in name:
            init.zeros_(param)

def _mask_hidden(hidden: Tensor, reset: Tensor) -> Tensor:
    keep = (~reset.bool()).to(hidden.dtype)
    return einsum(hidden, keep, 'l b d, b -> l b d')

def _run_gru_segments(
    gru: GRU,
    seq: Tensor,
    hidden: Tensor,
    reset_before: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    if not exists(reset_before):
        return gru(seq, hidden)

    reset = reset_before.bool()
    assert reset.shape == seq.shape[:2], 'reset_before must match (batch, time)'

    if reset[:, 0].any():
        hidden = _mask_hidden(hidden, reset[:, 0])

    cuts = torch.nonzero(reset[:, 1:].any(dim = 0), as_tuple = True)[0].tolist()
    if not cuts:
        return gru(seq, hidden)

    bounds = [0, *(c + 1 for c in cuts), seq.shape[1]]
    segments = []

    for start, end in zip(bounds[:-1], bounds[1:]):
        if start > 0:
            hidden = _mask_hidden(hidden, reset[:, start])

        seg_out, hidden = gru(seq[:, start:end], hidden)
        segments.append(seg_out)

    return cat(segments, dim = 1), hidden

def _roll_push(buf: Tensor, value: Tensor, is_first: Tensor) -> Tensor:
    if is_first.all():
        buf[:] = value.unsqueeze(1)
        return buf

    buf = torch.roll(buf, shifts = -1, dims = 1)
    buf[:, -1] = value
    if is_first.any():
        buf[is_first] = value[is_first].unsqueeze(1)
    return buf

def _write_bundle(
    out_dir: str | Path,
    ckpt_name: str,
    manifest: dict,
    payload: dict
) -> Path:
    out = Path(out_dir)
    out.mkdir(parents = True, exist_ok = True)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent = 2))
    torch.save(payload, out / ckpt_name)
    return out

def _read_bundle(bundle_dir: str | Path, ckpt_name: str, spec_cls):
    root = Path(bundle_dir)
    spec = spec_cls.from_dict(json.loads((root / 'manifest.json').read_text()))
    ckpt = torch.load(root / ckpt_name, map_location = 'cpu', weights_only = False)
    return spec, ckpt

# specs

@dataclass(frozen = True)
class SkillSpec:
    name: str
    robot: str
    dim_proprio: int
    dim_action: int
    dim_cmd: int = 4
    obs_window: int = 6
    action_window: int = 3
    action_scale: float = 1.
    dim_hidden: int = 256
    depth: int = 3
    gru_dim: int = 0
    sensor_type: str = 'none'
    dim_sensor: int = 0
    proprio_scale: tuple[float, ...] = ()
    cmd_mask: tuple[float, ...] = ()
    contact_bodies: tuple[str, ...] = ()
    entry_upright_min: float = 0.
    exit_anchor: str = 'stand'
    sensor_cfg: dict = field(default_factory = dict)
    metadata: dict = field(default_factory = dict)

    def resolved_proprio_scale(self) -> tuple[float, ...]:
        return self.proprio_scale if len(self.proprio_scale) == self.dim_proprio else (1.,) * self.dim_proprio

    def resolved_cmd_mask(self) -> tuple[float, ...]:
        return self.cmd_mask if len(self.cmd_mask) == self.dim_cmd else (1.,) * self.dim_cmd

    def trunk_signature(self) -> tuple:
        return (
            self.robot,
            self.dim_proprio,
            self.dim_action,
            self.dim_cmd,
            self.obs_window,
            self.action_window,
            round(float(self.action_scale), 6),
            self.dim_hidden,
            self.depth,
            tuple(round(float(s), 6) for s in self.resolved_proprio_scale())
        )

    def to_dict(self) -> dict:
        return {
            **asdict(self),
            'proprio_scale': list(self.resolved_proprio_scale()),
            'cmd_mask': list(self.resolved_cmd_mask()),
            'contact_bodies': list(self.contact_bodies)
        }

    @classmethod
    def from_dict(cls, data: dict) -> SkillSpec:
        return _spec_from_dict(cls, data)

@dataclass(frozen = True)
class CommanderSpec:
    name: str
    robot: str
    skill_names: tuple[str, ...]
    dim_proprio: int
    dim_action: int
    dim_cmd: int = 4
    dim_goal: int = 4
    obs_window: int = 4
    action_window: int = 2
    macro_substeps: int = 5
    routing: RoutingMode = 'discrete'
    skill_temp: float = 4.
    logit_bound: float = 2.5
    use_residual: bool = False
    use_inertial_head: bool = True  # assumes proprio[..., :6] is [gravity, ang_vel]
    goal_to_cmd_skip: bool = True
    dim_hidden: int = 256
    depth: int = 3
    sensor_type: str = 'none'
    dim_sensor: int = 0
    proprio_scale: tuple[float, ...] = ()
    sensor_cfg: dict = field(default_factory = dict)
    skill_hashes: dict[str, str] = field(default_factory = dict)
    metadata: dict = field(default_factory = dict)

    @property
    def num_skills(self) -> int:
        return len(self.skill_names)

    @property
    def dim_feedback(self) -> int:
        return self.num_skills + self.dim_cmd

    @property
    def dim_macro_action(self) -> int:
        extra = (1 + self.dim_action) if self.use_residual else 0
        return self.num_skills + self.dim_cmd + extra

    def resolved_proprio_scale(self) -> tuple[float, ...]:
        return self.proprio_scale if len(self.proprio_scale) == self.dim_proprio else (1.,) * self.dim_proprio

    def to_dict(self) -> dict:
        return {
            **asdict(self),
            'skill_names': list(self.skill_names),
            'proprio_scale': list(self.resolved_proprio_scale())
        }

    @classmethod
    def from_dict(cls, data: dict) -> CommanderSpec:
        return _spec_from_dict(cls, data)

# shared policy trunk (used by both SkillActor and SkillCommander)

class _PolicyTrunk(Module):
    def _init_trunk(
        self,
        *,
        dim_trunk_in: int,
        dim_hidden: int,
        depth: int,
        dim_action: int,
        dim_obs_step: int,
        obs_window: int,
        action_window: int,
        proprio_scale: tuple[float, ...],
        action_init_gain: float,
        sensor_encoder: Module | None,
        dim_sensor: int,
        dim_sensor_embed: int,
        sensor_hid_gain: float = 0.,
        sensor_act_gain: float = 0.
    ):
        self.dim_action = dim_action
        self.dim_hidden = dim_hidden
        self.dim_sensor = dim_sensor
        self.obs_window = obs_window
        self.action_window = action_window
        self.dim_obs_step = dim_obs_step
        self.dim_act_flat = action_window * dim_action
        self.dim_trunk_in = dim_trunk_in

        self.obs_history = HistoryWindow(obs_window, dim_obs_step, pad_mode = 'replicate')
        self.action_history = HistoryWindow(action_window, dim_action, lag = 1, pad_mode = 'zero')

        inv_scale = [1. / max(1e-6, float(s)) for s in proprio_scale]
        self.register_buffer('proprio_inv_scale', as_tensor(inv_scale, dtype = torch.float32), persistent = False)

        self.net = NormedMLP(dim_trunk_in, *([dim_hidden] * depth), dim_action, activation = SiLU())
        init.orthogonal_(self.net.layers[-1][0].weight, gain = action_init_gain)
        init.zeros_(self.net.layers[-1][0].bias)

        self.sensor_encoder = sensor_encoder
        self.sensor_to_hid = None
        self.sensor_to_act = None

        if exists(sensor_encoder):
            assert dim_sensor > 0, 'dim_sensor must be > 0 when sensor_encoder is provided'

            self.sensor_to_hid = Sequential(
                Linear(dim_sensor_embed, dim_hidden),
                SiLU(),
                Linear(dim_hidden, dim_hidden)
            )
            self.sensor_to_act = Linear(dim_sensor_embed, dim_action)

            for layer, gain in ((self.sensor_to_hid[-1], sensor_hid_gain), (self.sensor_to_act, sensor_act_gain)):
                init.orthogonal_(layer.weight, gain = gain) if gain > 0. else init.zeros_(layer.weight)
                init.zeros_(layer.bias)

    def _split_input(self, x: Tensor | tuple[Tensor, ...]):
        x = cat(x, dim = -1) if isinstance(x, (list, tuple)) else x
        flat, ps = pack([x], '* d')

        obs_tot = self.obs_window * self.dim_obs_step
        obs_w = rearrange(flat[:, :obs_tot], 'b (w d) -> b w d', w = self.obs_window, d = self.dim_obs_step)

        act_flat = flat[:, obs_tot : obs_tot + self.dim_act_flat]
        if act_flat.shape[-1] < self.dim_act_flat:
            act_flat = pad_right_at_dim(act_flat, self.dim_act_flat - act_flat.shape[-1], dim = -1)

        return ps, obs_w, act_flat

    def _encode_sensor(self, sensor_seq: Tensor) -> tuple[Tensor | None, Tensor | None]:
        if not exists(self.sensor_encoder) or self.dim_sensor <= 0:
            return None, None
        embed = self.sensor_encoder(sensor_seq)
        return self.sensor_to_hid(embed), self.sensor_to_act(embed)

    def _run_hidden(self, h: Tensor, s_hid: Tensor | None = None) -> Tensor:
        for i, layer in enumerate(self.net.layers[:-1]):
            h = layer(h)
            if i == 0 and exists(s_hid):
                h = h + s_hid
        return h

# skill actor

class SkillActor(_PolicyTrunk):
    def __init__(
        self,
        spec: SkillSpec,
        *,
        sensor_encoder: Module | None = None,
        dim_sensor_embed: int = 128,
        action_init_gain: float = 0.01
    ):
        super().__init__()
        self.spec = spec
        self.dim_proprio = spec.dim_proprio
        self.dim_cmd = spec.dim_cmd
        self.gru_dim = int(spec.gru_dim)
        assert self.gru_dim >= 0, 'gru_dim must be non-negative'

        self._init_trunk(
            dim_trunk_in = spec.obs_window * spec.dim_proprio + spec.action_window * spec.dim_action + spec.dim_cmd,
            dim_hidden = spec.dim_hidden,
            depth = spec.depth,
            dim_action = spec.dim_action,
            dim_obs_step = spec.dim_proprio + spec.dim_cmd + spec.dim_sensor,
            obs_window = spec.obs_window,
            action_window = spec.action_window,
            proprio_scale = spec.resolved_proprio_scale(),
            action_init_gain = action_init_gain,
            sensor_encoder = sensor_encoder,
            dim_sensor = spec.dim_sensor,
            dim_sensor_embed = dim_sensor_embed
        )

        self.gru = None
        self.gru_proj = None

        if self.gru_dim > 0:
            self.gru = GRU(spec.dim_hidden, self.gru_dim, batch_first = True)
            _init_gru(self.gru)

            self.gru_proj = Linear(self.gru_dim, spec.dim_hidden)
            init.orthogonal_(self.gru_proj.weight, gain = 0.25)
            init.zeros_(self.gru_proj.bias)

    @property
    def is_recurrent(self) -> bool:
        return exists(self.gru)

    def init_hidden(
        self,
        batch_size: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None
    ) -> Tensor | None:
        if not self.is_recurrent:
            return None

        dev = default(device, self.proprio_inv_scale.device)
        dt = default(dtype, self.proprio_inv_scale.dtype)
        return torch.zeros((1, batch_size, self.gru_dim), device = dev, dtype = dt)

    def trunk_state_dict(self) -> dict[str, Tensor]:
        return {k: v.detach().clone() for k, v in self.net.state_dict().items()}

    def load_trunk_state_dict(self, state_dict: dict[str, Tensor]):
        self.net.load_state_dict(state_dict)

    def _prepare(self, x: Tensor | tuple[Tensor, ...]):
        ps, obs_w, act_flat = self._split_input(x)
        proprio = obs_w[:, :, :self.dim_proprio] * self.proprio_inv_scale
        cmd = obs_w[:, -1, self.dim_proprio : self.dim_proprio + self.dim_cmd]
        trunk_in = cat((rearrange(proprio, 'b w d -> b (w d)'), act_flat, cmd), dim = -1)
        s_hid, s_act = self._encode_sensor(obs_w[:, :, self.dim_proprio + self.dim_cmd:])
        return ps, trunk_in, s_hid, s_act

    def _decode_head(self, hid: Tensor, s_act: Tensor | None) -> Tensor:
        out = self.net.layers[-1](hid)
        if exists(s_act):
            out = out + s_act
        return out.tanh()

    def latent(self, x: Tensor | tuple[Tensor, ...]) -> Tensor:
        ps, trunk_in, s_hid, _ = self._prepare(x)
        out, = unpack(self._run_hidden(trunk_in, s_hid), ps, '* d')
        return out

    def step_hidden(
        self,
        x: Tensor | tuple[Tensor, ...],
        h: Tensor | None = None
    ) -> tuple[Tensor, Tensor | None]:
        ps, trunk_in, s_hid, s_act = self._prepare(x)
        hid = self._run_hidden(trunk_in, s_hid)
        h_next = None

        if self.is_recurrent:
            h = default(h, self.init_hidden(hid.shape[0], device = hid.device, dtype = hid.dtype))
            gru_out, h_next = self.gru(rearrange(hid, 'b d -> b 1 d'), h)
            hid = hid + self.gru_proj(rearrange(gru_out, 'b 1 d -> b d'))

        out, = unpack(self._decode_head(hid, s_act), ps, '* a')
        return out, h_next

    def forward_seq(
        self,
        x_seq: Tensor,
        h0: Tensor | None = None,
        reset_before: Tensor | None = None
    ) -> tuple[Tensor, Tensor | None]:
        assert x_seq.ndim == 3, 'forward_seq expects (batch, time, dim) input'
        batch = x_seq.shape[0]

        _, trunk_in, s_hid, s_act = self._prepare(rearrange(x_seq, 'b t d -> (b t) d'))
        hid = rearrange(self._run_hidden(trunk_in, s_hid), '(b t) d -> b t d', b = batch)
        h_last = None

        if self.is_recurrent:
            h = default(h0, self.init_hidden(batch, device = hid.device, dtype = hid.dtype))
            gru_out, h_last = _run_gru_segments(self.gru, hid, h, reset_before)
            hid = hid + self.gru_proj(gru_out)

        out_flat = self._decode_head(rearrange(hid, 'b t d -> (b t) d'), s_act)
        return rearrange(out_flat, '(b t) a -> b t a', b = batch), h_last

    def forward(self, x: Tensor | tuple[Tensor, ...]) -> Tensor:
        out, _ = self.step_hidden(x, None)
        return out

# higher-level commander & differentiable macro world model

class SkillCommander(_PolicyTrunk):
    def __init__(
        self,
        spec: CommanderSpec,
        *,
        sensor_encoder: Module | None = None,
        dim_sensor_embed: int = 128,
        init_skill_bias: list[float] | tuple[float, ...] | None = None,
        action_init_gain: float = 0.05
    ):
        super().__init__()
        assert spec.num_skills >= 2, 'SkillCommander requires at least 2 skills'

        self.spec = spec
        self.num_skills = spec.num_skills
        self.dim_proprio = spec.dim_proprio
        self.dim_feedback = spec.dim_feedback
        self.dim_goal = spec.dim_goal
        self.dim_cmd = spec.dim_cmd

        dim_trunk_in = (
            spec.obs_window * (spec.dim_proprio + spec.dim_feedback)
            + spec.dim_goal
            + spec.action_window * spec.dim_macro_action
        )

        self._init_trunk(
            dim_trunk_in = dim_trunk_in,
            dim_hidden = spec.dim_hidden,
            depth = spec.depth,
            dim_action = spec.dim_macro_action,
            dim_obs_step = spec.dim_proprio + spec.dim_feedback + spec.dim_goal + spec.dim_sensor,
            obs_window = spec.obs_window,
            action_window = spec.action_window,
            proprio_scale = spec.resolved_proprio_scale(),
            action_init_gain = action_init_gain,
            sensor_encoder = sensor_encoder,
            dim_sensor = spec.dim_sensor,
            dim_sensor_embed = dim_sensor_embed,
            sensor_hid_gain = 0.25,
            sensor_act_gain = 0.05
        )

        if exists(init_skill_bias):
            with torch.no_grad():
                self.net.layers[-1][0].bias[:self.num_skills].copy_(as_tensor(init_skill_bias, dtype = torch.float32))

        self.use_inertial_head = bool(spec.use_inertial_head and spec.dim_proprio >= 6)
        self.inertial_head = None

        if self.use_inertial_head:
            self.inertial_frames = min(2, spec.obs_window)
            self.inertial_head = NormedMLP(self.inertial_frames * 6, 64, 64, self.num_skills, activation = SiLU())
            init.orthogonal_(self.inertial_head.layers[-1][0].weight, gain = 0.05)
            init.zeros_(self.inertial_head.layers[-1][0].bias)

    def warmstart_sensor_from(self, skill_actor: SkillActor, *, freeze: bool = False) -> bool:
        if not (exists(self.sensor_encoder) and exists(skill_actor.sensor_encoder)):
            return False

        self.sensor_encoder.load_state_dict(skill_actor.sensor_encoder.state_dict())
        if freeze:
            self.sensor_encoder.requires_grad_(False)
        return True

    def _prepare(self, x: Tensor | tuple[Tensor, ...]):
        ps, obs_w, act_flat = self._split_input(x)
        i_p = self.dim_proprio
        i_f = i_p + self.dim_feedback
        i_g = i_f + self.dim_goal

        proprio = obs_w[:, :, :i_p] * self.proprio_inv_scale
        fb = obs_w[:, :, i_p:i_f]
        goal = obs_w[:, -1, i_f:i_g] if self.dim_goal > 0 else obs_w.new_zeros((obs_w.shape[0], 0))

        prop_fb = rearrange(cat((proprio, fb), dim = -1), 'b w d -> b (w d)')
        trunk_in = cat((prop_fb, goal, act_flat), dim = -1)

        inert = None
        if exists(self.inertial_head):
            inert = self.inertial_head(rearrange(proprio[:, -self.inertial_frames:, :6], 'b w d -> b (w d)'))

        s_hid, s_act = self._encode_sensor(obs_w[:, :, i_g:])
        return ps, trunk_in, goal, inert, s_hid, s_act

    def latent(self, x: Tensor | tuple[Tensor, ...]) -> Tensor:
        ps, trunk_in, _, _, s_hid, _ = self._prepare(x)
        out, = unpack(self._run_hidden(trunk_in, s_hid), ps, '* d')
        return out

    def forward(self, x: Tensor | tuple[Tensor, ...]) -> Tensor:
        ps, trunk_in, goal, inert, s_hid, s_act = self._prepare(x)
        raw = self.net.layers[-1](self._run_hidden(trunk_in, s_hid))
        if exists(s_act):
            raw = raw + s_act

        k, dc = self.num_skills, self.dim_cmd
        logits = self.spec.logit_bound * (raw[:, :k] + default(inert, 0.)).tanh()
        cmd = raw[:, k : k + dc].tanh()

        if self.spec.goal_to_cmd_skip and self.dim_goal == dc:
            cmd = (goal + 0.5 * cmd).clamp(-1., 1.)

        parts = [logits, cmd, raw[:, k + dc:].tanh()] if self.spec.use_residual else [logits, cmd]
        out, = unpack(cat(parts, dim = -1), ps, '* a')
        return out

    def decode(self, macro_action: Tensor) -> CommanderDecision:
        k, dc = self.num_skills, self.dim_cmd
        logits = macro_action[..., :k]
        weights = F.softmax(logits * self.spec.skill_temp, dim = -1)
        cmd = macro_action[..., k : k + dc].clamp(-1., 1.)

        gate = residual = None
        if self.spec.use_residual:
            gate = torch.sigmoid(3. * macro_action[..., k + dc : k + dc + 1] - 1.5)
            residual = macro_action[..., k + dc + 1:].clamp(-1., 1.)

        return CommanderDecision(logits.argmax(dim = -1), weights, cmd, residual, gate)

class SkillMacroWorldModel(WorldModel):
    def __init__(
        self,
        *args,
        num_skills: int,
        dim_cmd: int = 4,
        routing: RoutingMode = 'discrete',
        skill_temp: float = 4.,
        use_residual: bool = False,
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.num_skills = int(num_skills)
        self.dim_cmd = int(dim_cmd)
        self.routing = routing
        self.skill_temp = float(skill_temp)
        self.use_residual = bool(use_residual)

    def encode_macro_action(self, action: Tensor) -> Tensor:
        k, dc = self.num_skills, self.dim_cmd
        logits = action[..., :k]
        probs = F.softmax(logits * self.skill_temp, dim = -1)

        if self.routing == 'discrete':
            hard = F.one_hot(logits.argmax(dim = -1), k).to(probs.dtype)
            skill_enc = hard + probs - probs.detach()
        else:
            skill_enc = probs

        cmd = action[..., k : k + dc].clamp(-1., 1.)
        if self.use_residual:
            return cat((skill_enc, cmd, action[..., k + dc:].clamp(-1., 1.)), dim = -1)
        return cat((skill_enc, cmd), dim = -1)

    def forward(self, state, action: Tensor, *args, **kwargs):
        return super().forward(state, self.encode_macro_action(action), *args, **kwargs)

# hierarchical skill bank

class SkillBank:
    def __init__(
        self,
        actors: list[SkillActor],
        batch_size: int,
        device: torch.device | str = 'cpu',
        *,
        crossfade_steps: int = 5,
        recovery_crossfade_steps: int = 10
    ):
        assert len(actors) >= 1 and len({a.spec.trunk_signature() for a in actors}) == 1

        self.device = torch.device(device)
        self.actors = [a.to(self.device).eval().requires_grad_(False) for a in actors]
        self.specs = [a.spec for a in self.actors]
        self.names = [sp.name for sp in self.specs]
        self.spec = self.specs[0]
        self.num_skills = len(self.actors)
        self.batch_size = int(batch_size)
        self.crossfade_steps = max(1, int(crossfade_steps))
        self.recovery_crossfade_steps = max(self.crossfade_steps, int(recovery_crossfade_steps))

        self.is_recovery = as_tensor([sp.entry_upright_min < 0.5 for sp in self.specs], dtype = torch.bool, device = self.device)
        self.cmd_masks = as_tensor([sp.resolved_cmd_mask() for sp in self.specs], dtype = torch.float32, device = self.device)

        w_obs, w_act = self.spec.obs_window, self.spec.action_window
        self.prop_buf = torch.zeros((self.batch_size, w_obs, self.spec.dim_proprio), device = self.device)
        self.cmd_buf = torch.zeros((self.batch_size, w_obs, self.spec.dim_cmd), device = self.device)
        self.act_buf = torch.zeros((self.batch_size, w_act, self.spec.dim_action), device = self.device)

        self.skill_sensor_key: dict[int, tuple[str, int]] = {}
        self.sensor_bufs: dict[tuple[str, int], Tensor] = {}
        for i, sp in enumerate(self.specs):
            if sp.dim_sensor > 0:
                key = (sp.sensor_type, sp.dim_sensor)
                self.skill_sensor_key[i] = key
                self.sensor_bufs.setdefault(key, torch.zeros((self.batch_size, w_obs, sp.dim_sensor), device = self.device))

        self.valid = torch.zeros(self.batch_size, dtype = torch.bool, device = self.device)
        self.prev_skill = torch.full((self.batch_size,), -1, dtype = torch.long, device = self.device)
        self.prev_action = torch.zeros((self.batch_size, self.spec.dim_action), device = self.device)
        self.prev_cmd = torch.zeros((self.batch_size, self.spec.dim_cmd), device = self.device)
        self.fade_counter = torch.zeros(self.batch_size, dtype = torch.long, device = self.device)
        self.fade_total = torch.full((self.batch_size,), self.crossfade_steps, dtype = torch.long, device = self.device)
        self.hiddens = [a.init_hidden(self.batch_size, device = self.device) for a in self.actors]

    @classmethod
    def from_folder(
        cls,
        skills_root: str | Path,
        names: list[str] | None = None,
        *,
        batch_size: int = 1,
        device: torch.device | str = 'cpu',
        sensor_encoder_factory = None,
        crossfade_steps: int = 5,
        recovery_crossfade_steps: int = 10
    ) -> SkillBank:
        root = Path(skills_root)
        skill_names = list(names) if exists(names) else list_skills(root)
        assert len(skill_names) >= 1, f'no skills found in {root}'

        actors = [
            load_skill(root / n, device = device, sensor_encoder_factory = sensor_encoder_factory)[0]
            for n in skill_names
        ]
        return cls(
            actors,
            batch_size = batch_size,
            device = device,
            crossfade_steps = crossfade_steps,
            recovery_crossfade_steps = recovery_crossfade_steps
        )

    def feedback(self) -> Tensor:
        has_prev = (self.prev_skill >= 0).float().unsqueeze(-1)
        one_hot = F.one_hot(self.prev_skill.clamp(min = 0), self.num_skills).float() * has_prev
        return cat((one_hot, self.prev_cmd), dim = -1)

    def _reset_hidden(self, idx: int, mask: Tensor):
        h = self.hiddens[idx]
        if exists(h) and mask.any():
            h[:, mask] = 0.

    def reset(self, done: Tensor | None = None):
        if not exists(done):
            done = torch.ones(self.batch_size, dtype = torch.bool, device = self.device)
        else:
            done = as_tensor(done, dtype = torch.bool, device = self.device)

        if not done.any():
            return

        self.prop_buf[done] = 0.
        self.cmd_buf[done] = 0.
        self.act_buf[done] = 0.
        for buf in self.sensor_bufs.values():
            buf[done] = 0.

        self.valid[done] = False
        self.prev_skill[done] = -1
        self.prev_action[done] = 0.
        self.prev_cmd[done] = 0.
        self.fade_counter[done] = 0
        self.fade_total[done] = self.crossfade_steps
        for idx in range(self.num_skills):
            self._reset_hidden(idx, done)

    def _eval_skill(self, idx: int, mask: Tensor) -> Tensor:
        parts = [self.prop_buf[mask], self.cmd_buf[mask] * self.cmd_masks[idx]]
        if idx in self.skill_sensor_key:
            parts.append(self.sensor_bufs[self.skill_sensor_key[idx]][mask])

        obs_flat = rearrange(cat(parts, dim = -1), 'b w d -> b (w d)')
        act_flat = rearrange(self.act_buf[mask], 'b w d -> b (w d)')
        feat = safe_cat((obs_flat, act_flat), dim = -1)

        actor = self.actors[idx]
        if actor.is_recurrent:
            h_in = self.hiddens[idx][:, mask]
            out, h_next = actor.step_hidden(feat, h_in)
            self.hiddens[idx][:, mask] = h_next
            return out

        return actor(feat)

    def _lookup_sensor(self, key: tuple[str, int], sensors: dict[str, Tensor] | Tensor | None) -> Tensor:
        sensor_type, dim_sensor = key
        val = None

        if isinstance(sensors, dict):
            val = sensors.get(sensor_type)
            if not exists(val):
                val = next(
                    (sensors[self.names[i]] for i, k in self.skill_sensor_key.items() if k == key and self.names[i] in sensors),
                    None
                )
        elif exists(sensors):
            t = as_tensor(sensors, dtype = torch.float32, device = self.device)
            if t.shape[-1] == dim_sensor:
                val = t

        if exists(val):
            return as_tensor(val, dtype = torch.float32, device = self.device)
        return torch.zeros((self.batch_size, dim_sensor), device = self.device)

    def _route_soft(self, skill_weights: Tensor) -> Tensor:
        w = as_tensor(skill_weights, dtype = torch.float32, device = self.device)
        w = w / reduce(w, 'b s -> b 1', 'sum').clamp(min = 1e-8)

        action = torch.zeros((self.batch_size, self.spec.dim_action), device = self.device)
        for idx in range(self.num_skills):
            active = w[:, idx] > 1e-4
            self._reset_hidden(idx, ~active)
            if active.any():
                action[active] = action[active] + w[active, idx : idx + 1] * self._eval_skill(idx, active)

        self.prev_skill[:] = w.argmax(dim = -1)
        return action

    def _route_discrete(self, skill_ids: Tensor | None) -> Tensor:
        if exists(skill_ids):
            sk = as_tensor(skill_ids, dtype = torch.long, device = self.device)
        else:
            sk = torch.zeros(self.batch_size, dtype = torch.long, device = self.device)

        switched = (self.prev_skill >= 0) & (sk != self.prev_skill)
        if switched.any():
            for idx in range(self.num_skills):
                self._reset_hidden(idx, switched & (sk == idx))

        action = torch.zeros((self.batch_size, self.spec.dim_action), device = self.device)
        for idx in range(self.num_skills):
            mask = (sk == idx)
            if mask.any():
                action[mask] = self._eval_skill(idx, mask)

        if switched.any():
            leaving_rec = switched & self.is_recovery[self.prev_skill.clamp(min = 0)] & (~self.is_recovery[sk])
            fade_len = torch.where(leaving_rec, self.recovery_crossfade_steps, self.crossfade_steps)
            use_fade = switched & (fade_len > 1)
            self.fade_counter[use_fade] = fade_len[use_fade]
            self.fade_total[use_fade] = fade_len[use_fade]

        fading = self.fade_counter > 0
        if fading.any():
            total = self.fade_total[fading].float()
            alpha = ((total - self.fade_counter[fading].float() + 1.) / total).unsqueeze(-1)
            action[fading] = torch.lerp(self.prev_action[fading], action[fading], alpha)
            self.fade_counter[fading] -= 1

        self.prev_skill[:] = sk
        return action

    @torch.no_grad()
    def step(
        self,
        proprio: Tensor,
        *,
        cmd: Tensor | None = None,
        sensors: dict[str, Tensor] | Tensor | None = None,
        skill_ids: Tensor | None = None,
        skill_weights: Tensor | None = None,
        residual: Tensor | None = None,
        residual_gate: Tensor | float = 0.
    ) -> Tensor:
        p_t = as_tensor(proprio, dtype = torch.float32, device = self.device)
        if exists(cmd):
            c_t = as_tensor(cmd, dtype = torch.float32, device = self.device)
        else:
            c_t = torch.zeros((self.batch_size, self.spec.dim_cmd), device = self.device)

        if c_t.shape[-1] < self.spec.dim_cmd:
            c_t = pad_right_at_dim(c_t, self.spec.dim_cmd - c_t.shape[-1], dim = -1)
        c_t = c_t[:, :self.spec.dim_cmd].clamp(-1., 1.)

        first = ~self.valid
        self.prop_buf = _roll_push(self.prop_buf, p_t, first)
        self.cmd_buf = _roll_push(self.cmd_buf, c_t, first)
        for key, buf in self.sensor_bufs.items():
            self.sensor_bufs[key] = _roll_push(buf, self._lookup_sensor(key, sensors), first)
        self.valid[:] = True

        base_act = self._route_soft(skill_weights) if exists(skill_weights) else self._route_discrete(skill_ids)
        base_act = base_act.clamp(-1., 1.)

        self.prev_action[:] = base_act
        self.prev_cmd[:] = c_t
        self.act_buf = torch.roll(self.act_buf, shifts = -1, dims = 1)
        self.act_buf[:, -1] = base_act

        if exists(residual):
            gate = as_tensor(residual_gate, dtype = torch.float32, device = self.device)
            if gate.ndim == 1:
                gate = gate.unsqueeze(-1)
            res = as_tensor(residual, dtype = torch.float32, device = self.device)
            return (base_act + gate * res).clamp(-1., 1.)

        return base_act

    @torch.no_grad()
    def step_decision(
        self,
        proprio: Tensor,
        decision: CommanderDecision,
        *,
        sensors: dict[str, Tensor] | Tensor | None = None,
        routing: RoutingMode = 'discrete'
    ) -> Tensor:
        return self.step(
            proprio,
            cmd = decision.cmd,
            sensors = sensors,
            skill_ids = decision.skill_ids if routing == 'discrete' else None,
            skill_weights = decision.skill_weights if routing == 'soft' else None,
            residual = decision.residual,
            residual_gate = default(decision.residual_gate, 0.)
        )

# persistence & direct weight merging

def ensure_base_init(spec: SkillSpec, skills_root: str | Path, *, seed: int = 0) -> tuple[dict[str, Tensor], str]:
    base_dir = Path(skills_root) / '_base'
    base_dir.mkdir(parents = True, exist_ok = True)
    sig_hash = sha256(json.dumps(spec.trunk_signature()).encode()).hexdigest()[:10]
    base_path = base_dir / f'{spec.robot}_{sig_hash}.pt'

    if base_path.exists():
        ck = torch.load(base_path, map_location = 'cpu', weights_only = False)
        return ck['trunk'], str(ck['hash'])

    rng_state = torch.get_rng_state()
    torch.manual_seed(seed)
    base_spec = SkillSpec(**{**spec.to_dict(), 'name': '_base', 'sensor_type': 'none', 'dim_sensor': 0, 'sensor_cfg': {}})
    trunk = SkillActor(base_spec).trunk_state_dict()
    torch.set_rng_state(rng_state)

    h = _state_hash(trunk)
    torch.save(dict(trunk = trunk, signature = spec.trunk_signature(), hash = h, seed = seed), base_path)
    return trunk, h

def save_skill(
    skill_dir: str | Path,
    actor: SkillActor,
    *,
    base_init_hash: str | None = None,
    world_model: Module | None = None,
    metrics: dict | None = None,
    extra: dict | None = None
) -> Path:
    manifest = actor.spec.to_dict()
    if exists(base_init_hash):
        manifest['base_init_hash'] = base_init_hash
    if exists(metrics):
        manifest['metrics'] = metrics

    payload = dict(
        spec = actor.spec.to_dict(),
        actor = _cpu_state_dict(actor),
        trunk = {k: v.cpu() for k, v in actor.trunk_state_dict().items()},
        base_init_hash = base_init_hash
    )
    if exists(world_model):
        payload['world_model'] = _cpu_state_dict(world_model)
    if exists(extra):
        payload.update(extra)

    return _write_bundle(skill_dir, 'policy.pt', manifest, payload)

def load_skill(
    skill_dir: str | Path,
    *,
    device: torch.device | str = 'cpu',
    sensor_encoder_factory = None
) -> tuple[SkillActor, SkillSpec, dict]:
    spec, ckpt = _read_bundle(skill_dir, 'policy.pt', SkillSpec)
    enc = sensor_encoder_factory(spec) if (exists(sensor_encoder_factory) and spec.dim_sensor > 0) else None
    dim_embed = int(spec.sensor_cfg.get('dim_embed', 128))
    actor = SkillActor(spec, sensor_encoder = enc, dim_sensor_embed = dim_embed).to(device)

    if exists(enc) or spec.dim_sensor == 0:
        actor.load_state_dict(ckpt['actor'])
    else:
        actor.load_trunk_state_dict(ckpt['trunk'])

    return actor.eval(), spec, ckpt

def list_skills(skills_root: str | Path) -> list[str]:
    root = Path(skills_root)
    if not root.exists():
        return []
    return sorted(
        p.name for p in root.iterdir()
        if p.is_dir() and not p.name.startswith('_') and (p / 'manifest.json').exists() and (p / 'policy.pt').exists()
    )

def save_commander(
    out_dir: str | Path,
    commander: SkillCommander,
    *,
    world_model: Module | None = None,
    metrics: dict | None = None,
    extra: dict | None = None
) -> Path:
    manifest = commander.spec.to_dict()
    if exists(metrics):
        manifest['metrics'] = metrics

    payload = dict(spec = commander.spec.to_dict(), commander = _cpu_state_dict(commander))
    if exists(world_model):
        payload['world_model'] = _cpu_state_dict(world_model)
    if exists(extra):
        payload.update(extra)

    return _write_bundle(out_dir, 'commander.pt', manifest, payload)

def load_commander(
    cmd_dir: str | Path,
    *,
    device: torch.device | str = 'cpu',
    sensor_encoder_factory = None
) -> tuple[SkillCommander, CommanderSpec, dict]:
    spec, ckpt = _read_bundle(cmd_dir, 'commander.pt', CommanderSpec)
    enc = sensor_encoder_factory(spec) if (exists(sensor_encoder_factory) and spec.dim_sensor > 0) else None
    dim_embed = int(spec.sensor_cfg.get('dim_embed', 128))
    commander = SkillCommander(spec, sensor_encoder = enc, dim_sensor_embed = dim_embed).to(device)
    commander.load_state_dict(ckpt['commander'], strict = exists(enc) or spec.dim_sensor == 0)
    return commander.eval(), spec, ckpt

def _slerp(a: Tensor, b: Tensor, t: float, eps: float = 1e-7) -> Tensor:
    af, ps = pack([a.float()], '*')
    bf, _ = pack([b.float()], '*')
    na, nb = af.norm(), bf.norm()
    if na < eps or nb < eps:
        return torch.lerp(a.float(), b.float(), t).to(a.dtype)

    cos_theta = (einsum(af, bf, 'i, i ->') / (na * nb)).clamp(-1. + eps, 1. - eps)
    omega = torch.acos(cos_theta)
    sin_o = torch.sin(omega)
    if sin_o.abs() < 1e-5:
        out = torch.lerp(af, bf, t)
    else:
        out = (torch.sin((1. - t) * omega) * af + torch.sin(t * omega) * bf) / sin_o

    out, = unpack(out, ps, '*')
    return out.to(a.dtype)

def _ties_deltas(
    deltas: list[Tensor],
    weights: list[float],
    density: float,
    dare_drop: float,
    gen: torch.Generator
) -> Tensor:
    proc = []
    for d, w in zip(deltas, weights):
        x = d.float()
        if dare_drop > 0.:
            keep = (torch.rand(x.shape, generator = gen, device = x.device) >= dare_drop).float()
            x = x * keep / max(1e-6, 1. - dare_drop)
        if 0. < density < 1. and x.numel() > 1:
            k = max(1, int(round(density * x.numel())))
            flat_abs, _ = pack([x.abs()], '*')
            thr = torch.topk(flat_abs, k).values[-1]
            x = torch.where(x.abs() >= thr, x, torch.zeros_like(x))
        proc.append(w * x)

    stacked = torch.stack(proc, dim = 0)
    elected = torch.sign(reduce(stacked, 'm ... -> 1 ...', 'sum'))
    agree = (torch.sign(stacked) == elected) & (stacked != 0)
    agree_f = agree.float()
    mean_agree = (
        reduce(stacked * agree_f, 'm ... -> ...', 'sum')
        / reduce(agree_f, 'm ... -> ...', 'sum').clamp(min = 1.)
    )
    return torch.where(agree.any(dim = 0), mean_agree, torch.zeros_like(mean_agree))

def _merge_param(
    tensors: list[Tensor],
    method: MergeMethod,
    weights: list[float],
    weights_norm: list[float],
    base: Tensor | None,
    density: float,
    dare_drop: float,
    scale: float,
    gen: torch.Generator
) -> Tensor:
    if not tensors[0].is_floating_point():
        return tensors[0].clone()
    if method == 'linear':
        return sum(w * t.float() for w, t in zip(weights_norm, tensors)).to(tensors[0].dtype)
    if method == 'slerp':
        assert len(tensors) == 2, 'slerp supports exactly 2 skills'
        return _slerp(tensors[0], tensors[1], weights_norm[1])

    b0 = base.float()
    deltas = [t.float() - b0 for t in tensors]
    if method == 'task_arithmetic':
        delta = sum(w * d for w, d in zip(weights, deltas))
    else:
        delta = _ties_deltas(deltas, weights, density, dare_drop if method == 'dare_ties' else 0., gen)
    return (b0 + scale * delta).to(tensors[0].dtype)

def merge_skills(
    skill_dirs: list[str | Path],
    out_dir: str | Path,
    *,
    method: MergeMethod = 'ties',
    weights: list[float] | None = None,
    base_trunk: dict[str, Tensor] | None = None,
    skills_root: str | Path | None = None,
    density: float = 0.6,
    dare_drop: float = 0.,
    scale: float = 1.,
    merged_name: str | None = None,
    seed: int = 0
) -> tuple[SkillActor, Path]:
    assert len(skill_dirs) >= 2 and method in ('linear', 'slerp', 'task_arithmetic', 'ties', 'dare_ties')

    loaded = [load_skill(d, device = 'cpu') for d in skill_dirs]
    specs = [spec for _, spec, _ in loaded]
    trunks = [ck['trunk'] for _, _, ck in loaded]
    assert len({sp.trunk_signature() for sp in specs}) == 1, 'incompatible trunk signatures'

    w = list(weights) if exists(weights) else [1. / len(skill_dirs)] * len(skill_dirs)
    assert len(w) == len(skill_dirs)
    w_norm = [float(x) / max(1e-8, sum(w)) for x in w]

    if method in ('task_arithmetic', 'ties', 'dare_ties') and not exists(base_trunk):
        root = Path(skills_root) if exists(skills_root) else Path(skill_dirs[0]).parent
        base_trunk, _ = ensure_base_init(specs[0], root)

    gen = torch.Generator().manual_seed(seed)
    merged_trunk = {
        k: _merge_param(
            [tr[k] for tr in trunks], method, w, w_norm,
            base_trunk[k] if exists(base_trunk) else None,
            density, dare_drop, scale, gen
        )
        for k in trunks[0]
    }

    out_path = Path(out_dir)
    merged_spec = SkillSpec(
        name = default(merged_name, out_path.name),
        robot = specs[0].robot,
        dim_proprio = specs[0].dim_proprio,
        dim_action = specs[0].dim_action,
        dim_cmd = specs[0].dim_cmd,
        obs_window = specs[0].obs_window,
        action_window = specs[0].action_window,
        action_scale = specs[0].action_scale,
        dim_hidden = specs[0].dim_hidden,
        depth = specs[0].depth,
        proprio_scale = specs[0].resolved_proprio_scale(),
        contact_bodies = tuple(dict.fromkeys(c for sp in specs for c in sp.contact_bodies)),
        metadata = dict(
            merged_from = [sp.name for sp in specs],
            merge_method = method,
            merge_weights = w,
            density = density,
            scale = scale
        )
    )
    merged = SkillActor(merged_spec)
    merged.load_trunk_state_dict(merged_trunk)
    save_skill(out_path, merged.eval())
    return merged, out_path
