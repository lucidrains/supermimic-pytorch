# /// script
# requires-python = ">= 3.10"
# dependencies = [
#     "supermimic-pytorch>=0.3.2",
#     "memmap-replay-buffer>=0.3.0",
#     "mujoco>=3.12,<4.0",
#     "mujoco_warp_lucidrains_fork[mlx]>=0.0.8",
#     "mlx",
#     "ema-pytorch>=0.8.3",
#     "einops>=0.8.1",
#     "x-mlps-pytorch==0.7.0",
#     "fire",
#     "imageio",
#     "imageio-ffmpeg",
#     "numpy",
#     "pillow",
# ]
# ///

"""
Train 360-degree vision obstacle avoidance (dodgeball) on Pollen Robotics' MicroDuck
with 8 equidistant spider-eyes mounted around the head, SuperMimic WM-BPTT + NeuralSpiderCam,
and 4-channel anticipatory contact prediction (left_foot, right_foot, ball_hit, ball_near; 0.64s lookahead).

Pass --use_contact_aux to enable foot + ball-impact anticipatory contact prediction:
    uv run train_microduck_dodge.py --use_contact_aux
"""

from __future__ import annotations

import os
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')

import copy
import json
import math
import subprocess
import time
from pathlib import Path

import fire
import imageio.v2 as imageio
import mlx.core as mx
import mujoco
import numpy as np
from PIL import Image, ImageDraw

import torch
import torch.nn.functional as F
from torch import Tensor, as_tensor, cat
from torch.nn import Conv2d, Linear, Module, RMSNorm, Sequential, SiLU, init
from torch.nn.utils import clip_grad_norm_, clip_grad_value_
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from einops import rearrange, reduce
from ema_pytorch import EMA
from memmap_replay_buffer import StreamReplayBuffer
from mujoco_warp.mps.robot import BatchedEngine
from torch_einops_utils import frozen, pad_right_at_dim, temp_eval
from x_mlps_pytorch.normed_mlp import MLP as NormedMLP

from supermimic_pytorch import (
    AnticipatoryContactHead,
    Critic,
    HistoryWindow,
    SuperMimic,
    WelfordNormalizer,
    WorldModel,
    WorldModelTrainer,
)

# physics & 8-eye 360-degree spider-vision constants

CONTROL_HZ = 50
N_SUBSTEPS = 5
PHYSICS_DT = 1. / (CONTROL_HZ * N_SUBSTEPS)
STEP_DT = PHYSICS_DT * N_SUBSTEPS
ACTION_SCALE = 1.0
KP_MULT = 3.0
KV = 0.1

TRUNK_BODY = 1
NUM_JOINTS = 14
NUM_FEET = 2
NUM_CONTACTS = 4  # [left_foot, right_foot, ball_hit, ball_near]
FEET = ('left', 'right')
WORLD_UP = np.array([0., 0., 1.], dtype = np.float64)
HEAD_ROT_STAND = np.array([[0., 0., -1.], [0., 1., 0.], [1., 0., 0.]], dtype = np.float64)

LEG_IDX = (0, 1, 2, 3, 4, 9, 10, 11, 12, 13)
HEAD_IDX = (5, 6, 7, 8)
POSE_STDS = np.array([
    0.30, 0.05, 0.40, 0.40, 0.25,
    0.35, 0.35, 0.35, 0.35,
    0.30, 0.05, 0.40, 0.40, 0.25,
], dtype = np.float32)
PROPRIO_SCALE = (1.,) * 3 + (5.,) * 3 + (1.,) * NUM_JOINTS + (10.,) * NUM_JOINTS

DIM_PROPRIO = 34
DIM_CORE = 47
DIM_TASK = 13
DIM_STATE = DIM_CORE + DIM_TASK  # 60-d privileged physics state

NUM_EYES = 8
EYE_H, EYE_W = 10, 10
EYE_FOV = 94.0
EYE_PITCH_DEG = -18.0
EYE_SUPERSAMPLE = 3
VIS_WINDOW = 2
PANO_H, PANO_W = EYE_H, NUM_EYES * EYE_W
DIM_PANO = 3 * PANO_H * PANO_W

BALL_RADIUS = 0.055
BALL_MASS = 0.12  # 120g solid rubber dodgeball (~16% of 737g duck)
BALL_RGBA = (1.00, 0.28, 0.03, 1.0)
THROW_INTERVAL = 100
HORIZON = 300

FLOOR_RGB1 = (0.20, 0.26, 0.34)
FLOOR_RGB2 = (0.14, 0.19, 0.26)
SUPPORTED_GEOMS = (
    int(mujoco.mjtGeom.mjGEOM_PLANE),
    int(mujoco.mjtGeom.mjGEOM_SPHERE),
    int(mujoco.mjtGeom.mjGEOM_CAPSULE),
    int(mujoco.mjtGeom.mjGEOM_BOX),
)

# helpers

def exists(v):
    return v is not None

def select_device(device: str | None = None) -> torch.device:
    if exists(device):
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')

def euler_to_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    return np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ], dtype = np.float64)

def ensure_microduck_dir() -> Path:
    here = Path(__file__).resolve().parent
    rel = Path('microduck_rl/src/mjlab_microduck/robot/microduck')
    for root in (here, here.parent, Path.home() / 'dl'):
        if (root / rel / 'scene.xml').exists():
            return root / rel
    target = here.parent / 'microduck_rl'
    subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/pollen-robotics/microduck_rl', str(target)], check = True)
    return here.parent / rel

# 8-eye 360-degree spider-vision MuJoCo rig & batched Metal renderer

def compile_dodge_model() -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(ensure_microduck_dir() / 'scene.xml'))
    head = spec.body('jaw_soft')
    pitch = math.radians(EYE_PITCH_DEG)
    cx, cy, cz, rx, ry = 0.024, 0.0, 0.023, 0.060, 0.046

    def shell_xy(az_rad: float, pad: float = 0.0) -> tuple[float, float]:
        ca, sa = math.cos(az_rad), math.sin(az_rad)
        r_u = (abs(ca) ** 2.6 + abs(sa) ** 2.6) ** (-1.0 / 2.6)
        return cx + (rx + pad) * r_u * ca, cy + (ry + pad) * r_u * sa

    for k in range(NUM_EYES):
        az = 2.0 * math.pi * k / NUM_EYES
        ca, sa = math.cos(az), math.sin(az)
        cp, sp = math.cos(pitch), math.sin(pitch)
        d_w = np.array([ca * cp, sa * cp, -sp], dtype = np.float64)
        d_w /= np.linalg.norm(d_w)
        r_w = np.cross(d_w, WORLD_UP)
        r_w /= np.linalg.norm(r_w)
        u_w = np.cross(r_w, d_w)
        R_loc = HEAD_ROT_STAND.T @ np.column_stack([r_w, u_w, -d_w])
        quat = np.zeros(4, dtype = np.float64)
        mujoco.mju_mat2Quat(quat, R_loc.reshape(-1))

        px, py = shell_xy(az, pad = 0.008)
        cam = head.add_camera()
        cam.name = f'spider_eye_{k}'
        cam.pos[:] = HEAD_ROT_STAND.T @ np.array([px, py, cz])
        cam.quat[:] = quat
        cam.fovy = float(EYE_FOV)

        for name, pad, rad, rgba in (
            (f'spider_socket_{k}', -0.001, 0.0082, [0.08, 0.10, 0.14, 1.0]),
            (f'spider_lens_{k}',    0.003, 0.0062, [0.05, 0.95, 0.92, 1.0] if k == 0 else [0.98, 0.16, 0.22, 1.0]),
        ):
            gx, gy = shell_xy(az, pad = pad)
            g = head.add_geom()
            g.name = name
            g.type = mujoco.mjtGeom.mjGEOM_SPHERE
            g.pos[:] = HEAD_ROT_STAND.T @ np.array([gx, gy, cz])
            g.size[:] = [rad, 0.0, 0.0]
            g.rgba[:] = rgba
            g.contype = g.conaffinity = 0
            g.density = 0.0

    ball = spec.worldbody.add_body()
    ball.name = 'ball_proj'
    ball.pos[:] = [1.5, 0.0, 0.25]
    ball.add_freejoint().name = 'ball_free'
    bg = ball.add_geom()
    bg.name = 'ball_geom'
    bg.type = mujoco.mjtGeom.mjGEOM_SPHERE
    bg.mass = BALL_MASS
    bg.size[:] = [BALL_RADIUS, 0.0, 0.0]
    bg.rgba[:] = BALL_RGBA
    bg.contype = bg.conaffinity = 1
    bg.solref[:] = [0.008, 0.6]

    model = spec.compile()
    model.opt.timestep = PHYSICS_DT
    model.actuator_gainprm[:, 0] *= KP_MULT
    model.actuator_biasprm[:, 1] = -model.actuator_gainprm[:, 0]
    model.actuator_biasprm[:, 2] = -KV
    return model

class SpiderEyesRig:
    """Batched Metal GPU renderer stitching all 8 equidistant cameras into (B, 3, 10, 80)."""

    def __init__(self, model: mujoco.MjModel, max_worlds: int):
        self.max_worlds = int(max_worlds)
        robot_bodies = {
            b for b in range(1, model.nbody)
            if not (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or '').startswith('ball')
        }
        gids, rgbas = [], []
        for g in range(model.ngeom):
            if int(model.geom_type[g]) not in SUPPORTED_GEOMS or int(model.geom_bodyid[g]) in robot_bodies:
                continue
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ''
            if name == 'ball_geom':
                col = list(BALL_RGBA)
            elif name == 'floor':
                col = [*FLOOR_RGB1, 1.0]
            elif model.geom_rgba[g, 3] > 0.01:
                col = list(model.geom_rgba[g])
            else:
                continue
            gids.append(g)
            rgbas.append(col)

        ren_model = copy.copy(model)
        ren_model.geom_contype[:] = 0
        ren_model.geom_conaffinity[:] = 0
        self.eng = BatchedEngine(ren_model, nworld = self.max_worlds, coop = True, tree = False)
        self.eng._mbf_dirty = False

        rgba_arr = np.array(rgbas, dtype = np.float32)
        self.renderers = [
            self.eng.make_renderer(
                model, camera = f'spider_eye_{k}',
                width = EYE_W * EYE_SUPERSAMPLE, height = EYE_H * EYE_SUPERSAMPLE,
                geom_ids = gids, geom_rgba = rgba_arr,
                checker_scale = 3.0, checker_rgb1 = FLOOR_RGB1, checker_rgb2 = FLOOR_RGB2,
                light_dir = (0., 0., 1.), ambient = 0.55, diffuse = 0.25, headlight = 0.45, haze_dist = 8.0,
            )
            for k in range(NUM_EYES)
        ]
        self.last_pano_hwc: np.ndarray | None = None

    def _downsample_chroma(self, rgb: mx.array) -> mx.array:
        s = EYE_SUPERSAMPLE
        blocks = rgb.reshape(rgb.shape[0], EYE_H, s, EYE_W, s, 3).transpose(0, 1, 3, 2, 4, 5)
        blocks = blocks.reshape(rgb.shape[0], EYE_H, EYE_W, s * s, 3)
        chroma = mx.max(blocks, axis = -1) - mx.min(blocks, axis = -1)
        warm = blocks[..., 0] - blocks[..., 2]
        score = mx.maximum(chroma, 1.5 * warm)
        idx = mx.argmax(score, axis = -1)[..., None, None]
        return mx.take_along_axis(blocks, idx, axis = 3)[..., 0, :]

    def render(self, datas: list[mujoco.MjData]) -> np.ndarray:
        n = len(datas)
        pad = datas + [datas[-1]] * (self.max_worlds - n) if n < self.max_worlds else datas[:self.max_worlds]
        self.eng.xpos = mx.array(np.stack([d.xpos for d in pad], 0).astype(np.float32))
        self.eng.xmat = mx.array(np.stack([d.xmat.reshape(-1, 3, 3) for d in pad], 0).astype(np.float32))
        self.eng.geom_xpos = mx.array(np.stack([d.geom_xpos for d in pad], 0).astype(np.float32))
        self.eng.geom_xmat = mx.array(np.stack([d.geom_xmat.reshape(-1, 3, 3) for d in pad], 0).astype(np.float32))
        self.eng._kin_dirty = False

        pano = mx.concatenate([self._downsample_chroma(r.render(self.eng)) for r in self.renderers], axis = 2)
        mx.eval(pano)
        hwc = np.asarray(pano, dtype = np.float32)[:n]
        self.last_pano_hwc = hwc
        return np.ascontiguousarray(hwc.transpose(0, 3, 1, 2)).reshape(n, -1)

# differentiable 360-degree pure-pixel threat cue extractor + circular CNN actor + NeuralSpiderCam

def extract_spider_cues(pano_flat: Tensor, cos_az: Tensor | None = None, sin_az: Tensor | None = None, v_grid: Tensor | None = None) -> Tensor:
    lead = pano_flat.shape[:-1]
    img = pano_flat.reshape(-1, 3, PANO_H, PANO_W)
    r, g, b = img[:, 0], img[:, 1], img[:, 2]

    if not exists(cos_az) or not exists(sin_az):
        fov_rad = math.radians(EYE_FOV)
        local_ang = torch.linspace(0.5 * fov_rad, -0.5 * fov_rad, EYE_W, device = img.device, dtype = img.dtype)
        az = cat([2.0 * math.pi * k / NUM_EYES + local_ang for k in range(NUM_EYES)], dim = 0)
        cos_az, sin_az = torch.cos(az).view(1, 1, PANO_W), torch.sin(az).view(1, 1, PANO_W)
    if not exists(v_grid):
        v_grid = torch.linspace(-1., 1., PANO_H, device = img.device, dtype = img.dtype).view(1, PANO_H, 1)

    m = torch.sigmoid(24. * ((r - b) - 0.40)) * torch.sigmoid(24. * ((r - g) - 0.16))
    mass = m.sum(dim = (-2, -1))
    denom = mass + 0.15
    return torch.stack((
        mass / denom,
        (m * sin_az).sum(dim = (-2, -1)) / denom,
        (m * cos_az).sum(dim = (-2, -1)) / denom,
        (m * v_grid).sum(dim = (-2, -1)) / denom,
        torch.log1p(mass) / 3.5,
        m.amax(dim = (-2, -1)),
    ), dim = -1).reshape(*lead, 6)

class SpiderEyesEncoder(Module):
    def __init__(self, dim_embed: int = 128):
        super().__init__()
        fov_rad = math.radians(EYE_FOV)
        local_ang = torch.linspace(0.5 * fov_rad, -0.5 * fov_rad, EYE_W)
        az = cat([2.0 * math.pi * k / NUM_EYES + local_ang for k in range(NUM_EYES)], dim = 0)
        self.register_buffer('cos_az', torch.cos(az).view(1, 1, PANO_W), persistent = False)
        self.register_buffer('sin_az', torch.sin(az).view(1, 1, PANO_W), persistent = False)
        self.register_buffer('v_grid', torch.linspace(-1., 1., PANO_H).view(1, PANO_H, 1), persistent = False)

        self.conv1 = Conv2d(VIS_WINDOW * 3, 24, kernel_size = (3, 5), stride = (2, 2), padding = (1, 0))
        self.conv2 = Conv2d(24, 48, kernel_size = (3, 5), stride = (2, 2), padding = (1, 0))
        self.conv3 = Conv2d(48, 64, kernel_size = (3, 3), stride = (1, 2), padding = (1, 0))
        self.cue_mlp = Sequential(Linear(VIS_WINDOW * 6 + 4, 64), SiLU(), RMSNorm(64))
        self.out_proj = Sequential(Linear(128, dim_embed), SiLU(), RMSNorm(dim_embed))

    def _circ_conv(self, conv: Conv2d, x: Tensor, pad_w: int) -> Tensor:
        return F.silu(conv(F.pad(x, (pad_w, pad_w, 0, 0), mode = 'circular')))

    def forward(self, pano_seq: Tensor) -> Tensor:
        recent = pano_seq[:, -VIS_WINDOW:]
        b = recent.shape[0]
        cues = extract_spider_cues(recent, self.cos_az, self.sin_az, self.v_grid)
        both_vis = (cues[:, -1, 0] * cues[:, -2, 0]).unsqueeze(-1)
        loom = (cues[:, -1, 1:5] - cues[:, -2, 1:5]) * both_vis
        cue_f = self.cue_mlp(cat((cues.reshape(b, -1), loom), dim = -1))

        pano = rearrange(recent, 'b w (c h wp) -> b (w c) h wp', c = 3, h = PANO_H, wp = PANO_W)
        h = self._circ_conv(self.conv3, self._circ_conv(self.conv2, self._circ_conv(self.conv1, pano, 2), 2), 1)
        return self.out_proj(cat((reduce(h, 'b c h w -> b c', 'mean'), cue_f), dim = -1))

class MicroDuckDodgeActor(Module):
    """Deployable 360-degree spider-eye actor: 6-frame proprio + 3-frame past actions + 8-eye RGB."""

    def __init__(self, obs_window: int = 6, action_window: int = 3, dim_hidden: int = 256, dim_embed: int = 128):
        super().__init__()
        self.obs_window, self.action_window = obs_window, action_window
        self.dim_obs_step = DIM_PROPRIO + DIM_PANO
        self.dim_act_flat = action_window * NUM_JOINTS
        self.dim_hidden = dim_hidden
        self.dim_action = NUM_JOINTS

        self.obs_history = HistoryWindow(obs_window, self.dim_obs_step, pad_mode = 'replicate')
        self.action_history = HistoryWindow(action_window, NUM_JOINTS, lag = 1, pad_mode = 'zero')
        self.register_buffer('proprio_inv', as_tensor([1. / s for s in PROPRIO_SCALE], dtype = torch.float32), persistent = False)

        self.net = NormedMLP(obs_window * DIM_PROPRIO + self.dim_act_flat, dim_hidden, dim_hidden, dim_hidden, NUM_JOINTS, activation = SiLU())
        init.orthogonal_(self.net.layers[-1][0].weight, gain = 0.01)
        init.zeros_(self.net.layers[-1][0].bias)

        self.vision = SpiderEyesEncoder(dim_embed)
        self.vis_to_hid = Sequential(Linear(dim_embed, dim_hidden), SiLU(), Linear(dim_hidden, dim_hidden))
        self.vis_to_act = Linear(dim_embed, NUM_JOINTS)
        init.zeros_(self.vis_to_hid[-1].weight); init.zeros_(self.vis_to_hid[-1].bias)
        init.zeros_(self.vis_to_act.weight); init.zeros_(self.vis_to_act.bias)

    def _encode(self, x: Tensor | tuple[Tensor, ...]) -> tuple[tuple[int, ...], Tensor, Tensor, Tensor]:
        x = cat(x, dim = -1) if isinstance(x, (list, tuple)) else x
        lead, x = x.shape[:-1], x.reshape(-1, x.shape[-1])
        obs_tot = self.obs_window * self.dim_obs_step
        obs_w = rearrange(x[:, :obs_tot], 'b (w d) -> b w d', w = self.obs_window, d = self.dim_obs_step)
        act_f = x[:, obs_tot : obs_tot + self.dim_act_flat]
        if act_f.shape[-1] < self.dim_act_flat:
            act_f = pad_right_at_dim(act_f, self.dim_act_flat - act_f.shape[-1], dim = -1)
        prop = obs_w[:, :, :DIM_PROPRIO] * self.proprio_inv
        trunk_in = cat((rearrange(prop, 'b w d -> b (w d)'), act_f), dim = -1)
        emb = self.vision(obs_w[:, :, DIM_PROPRIO:])
        return lead, trunk_in, self.vis_to_hid(emb), self.vis_to_act(emb)

    def latent(self, x: Tensor) -> Tensor:
        lead, h, v_h, _ = self._encode(x)
        for li, layer in enumerate(self.net.layers[:-1]):
            h = layer(h)
            if li == 0:
                h = h + v_h
        return h.reshape(*lead, self.dim_hidden)

    def forward(self, x: Tensor) -> Tensor:
        lead, h, v_h, v_a = self._encode(x)
        for li, layer in enumerate(self.net.layers[:-1]):
            h = layer(h)
            if li == 0:
                h = h + v_h
        return (self.net.layers[-1](h) + v_a).tanh().reshape(*lead, NUM_JOINTS)

class NeuralSpiderCam(Module):
    def __init__(self, state_normalizer: WelfordNormalizer, dim_hidden: int = 384):
        super().__init__()
        self.state_normalizer = state_normalizer
        self.net = NormedMLP(DIM_STATE, dim_hidden, dim_hidden, DIM_PANO, activation = SiLU())

    def forward(self, state: Tensor) -> Tensor:
        return self.net(self.state_normalizer.normalize(state)).sigmoid()

def spider_cam_loss(pred_flat: Tensor, tgt_u8: Tensor) -> tuple[Tensor, float]:
    tgt_f = tgt_u8.float() / 255.0
    pred = rearrange(pred_flat, 'b (c h w) -> b c h w', c = 3, h = PANO_H, w = PANO_W)
    tgt = rearrange(tgt_f, 'b (c h w) -> b c h w', c = 3, h = PANO_H, w = PANO_W)
    sal = reduce((tgt - reduce(tgt, 'b c h w -> b c 1 1', 'mean')).square(), 'b c h w -> b 1 h w', 'sum')
    w, diff = 1.0 + 45.0 * sal, pred - tgt
    px = (w * diff.square()).mean() + 0.20 * (w * diff.abs()).mean()
    cue = F.smooth_l1_loss(extract_spider_cues(pred_flat), extract_spider_cues(tgt_f))
    with torch.no_grad():
        m = (sal > 0.12).expand_as(diff)
        fg = float(diff.square()[m].mean().item()) if m.any() else float(diff.square().mean().item())
    return px + 0.45 * cue, fg

# PAC-MAN Link-CBF clearance + upright survival + minimal-movement dodgeball reward

class DodgeReward(Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('leg_idx', as_tensor(LEG_IDX, dtype = torch.long))
        self.register_buffer('head_idx', as_tensor(HEAD_IDX, dtype = torch.long))
        self.register_buffer('leg_stds', as_tensor(POSE_STDS[list(LEG_IDX)], dtype = torch.float32))

    def forward(self, next_states: Tensor, references = None, *, actions = None, past_actions = None, **_) -> Tensor:
        ang = next_states[..., 3:6]
        q_rel, dq = next_states[..., 6:20], next_states[..., 20:34]
        lin_xy, trunk_h = next_states[..., 34:36], next_states[..., 37]
        foot_flat = next_states[..., 40:42].clamp(0., 1.)
        upright = (-next_states[..., 2]).clamp(-1., 1.)

        ts = next_states[..., DIM_CORE:]
        rel_xy, vel_xy = ts[..., 0:2], ts[..., 3:5]
        min_d, hit, w_xy = ts[..., 6].clamp(min = 0.), ts[..., 9].clamp(0., 1.), ts[..., 10:12]

        dist_xy = (rel_xy.square().sum(dim = -1) + 1e-6).sqrt()
        closing = -(vel_xy * rel_xy).sum(dim = -1) / dist_xy
        v_sq = vel_xy.square().sum(dim = -1) + 1e-4
        t_ca = (-(rel_xy * vel_xy).sum(dim = -1) / v_sq).clamp(0., 1.3)
        miss_d = ((rel_xy + t_ca.unsqueeze(-1) * vel_xy).square().sum(dim = -1) + 1e-6).sqrt()
        u_dir = vel_xy / v_sq.sqrt().unsqueeze(-1)
        v_perp = (lin_xy[..., 0] * (-u_dir[..., 1]) + lin_xy[..., 1] * u_dir[..., 0]).abs()

        stand = torch.sigmoid((upright - 0.84) * 18.) * torch.sigmoid((trunk_h - 0.095) * 65.)
        upright_ok = torch.sigmoid((upright - 0.92) * 22.)
        fall = (1. - torch.sigmoid((upright - 0.45) * 18.) * torch.sigmoid((trunk_h - 0.060) * 80.)).clamp(0., 1.)

        threat = torch.sigmoid((closing - 0.35) * 6.) * torch.sigmoid((1.85 - min_d) * 4.5)
        in_danger = threat * (1. - (miss_d / 0.24).clamp(0., 1.))
        calm = 1. - in_danger

        lin_sq, dq_sq = lin_xy.square().sum(dim = -1), dq.square().mean(dim = -1)
        r_bal = (
            6.0 * stand + 2.0 * stand * upright_ok + 1.2 * stand * foot_flat.mean(dim = -1)
            + 2.0 * stand * calm * torch.exp(-lin_sq / 0.006)
            + 1.2 * stand * calm * torch.exp(-dq_sq / 0.35)
            + 0.8 * stand * torch.exp(-ang.square().sum(dim = -1) / 0.5)
            - 16.0 * (1. - upright).square() - 60.0 * F.relu(0.102 - trunk_h).square() - 22.0 * fall
            - 2.2 * (q_rel.index_select(-1, self.head_idx) / 0.25).square().mean(dim = -1)
            - 3.8 * calm * lin_sq - 0.6 * calm * w_xy.square().sum(dim = -1) - 0.12 * ang.square().sum(dim = -1)
            - 0.35 * (0.25 + 0.75 * calm) * (q_rel.index_select(-1, self.leg_idx) / self.leg_stds).square().mean(dim = -1)
        )

        cbf_pen = -6.0 * threat * F.relu(0.26 - min_d).square() / (0.26 ** 2)
        r_dodge = (
            - 28.0 * hit + cbf_pen
            + stand * upright_ok * threat * (8.0 * (miss_d / 0.26).clamp(0., 1.) + 2.5 * ((min_d - 0.08) / 0.22).clamp(0., 1.))
            + stand * upright_ok * in_danger * 4.5 * (v_perp / 0.22).clamp(0., 1.)
        )

        r_smooth = -(0.04 + 0.12 * calm) * dq_sq
        if exists(actions):
            pad_p = past_actions[:, -2:] if (exists(past_actions) and past_actions.shape[1] >= 2) else actions[:, :1].expand(-1, 2, -1)
            a_seq = cat((pad_p, actions), dim = 1)
            da = a_seq[:, 2:] - a_seq[:, 1:-1]
            d2a = a_seq[:, 2:] - 2. * a_seq[:, 1:-1] + a_seq[:, :-2]
            r_smooth = r_smooth - (1.4 + 1.2 * calm) * da.square().mean(dim = -1) - 0.8 * d2a.square().mean(dim = -1) - (0.03 + 0.18 * calm) * actions.square().mean(dim = -1)

        return (r_dodge + r_bal + r_smooth) * 0.25

def dodge_terminate(next_states: Tensor, references = None) -> Tensor:
    upright = (-next_states[..., 2]).clamp(-1., 1.)
    trunk_h = next_states[..., 37]
    hit = next_states[..., DIM_CORE + 9].clamp(0., 1.)
    fall = (1. - torch.sigmoid((upright - 0.45) * 18.) * torch.sigmoid((trunk_h - 0.060) * 80.)).clamp(0., 1.)
    return torch.maximum(fall, hit)

# vectorized 360-degree dodgeball MuJoCo arena

class MicroDuckDodgeEnvs:
    def __init__(self, model: mujoco.MjModel, num_envs: int = 16, seed: int = 0, eval_mode: bool = False, cam_rig: SpiderEyesRig | None = None):
        self.model, self.num_envs, self.eval_mode = model, int(num_envs), bool(eval_mode)
        stand = model.key('STAND')
        self.home_qpos, self.home_ctrl = stand.qpos[:21].copy(), stand.ctrl[:NUM_JOINTS].copy()
        self.jnt_lo, self.jnt_hi = model.jnt_range[1 : 1 + NUM_JOINTS, 0].copy(), model.jnt_range[1 : 1 + NUM_JOINTS, 1].copy()

        self.foot_geoms = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f'{s}_foot_collision') for s in FEET])
        self.foot_sizes = model.geom_size[self.foot_geoms].copy()
        self.foot_bodies = np.array([model.geom_bodyid[g] for g in self.foot_geoms])
        self.head_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'jaw_soft')
        self.floor_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'floor')
        bj = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'ball_free')
        self.ball_qadr, self.ball_vadr = int(model.jnt_qposadr[bj]), int(model.jnt_dofadr[bj])
        self.ball_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'ball_geom')
        ball_body = int(model.geom_bodyid[self.ball_geom])
        self.duck_bodies = {b for b in range(1, model.nbody) if b != ball_body}
        self.foot_to_ch = {int(self.foot_bodies[fi]): fi for fi in range(NUM_FEET)}

        self.datas = [mujoco.MjData(model) for _ in range(self.num_envs)]
        self.rngs = [np.random.default_rng(seed + i * 1009) for i in range(self.num_envs)]
        self.steps = np.zeros(self.num_envs, dtype = np.int64)
        self.states = np.zeros((self.num_envs, DIM_STATE), dtype = np.float32)
        self.contacts = np.zeros((self.num_envs, NUM_CONTACTS), dtype = np.float32)
        self.sensors = np.zeros((self.num_envs, DIM_PANO), dtype = np.float32)
        self._vbuf = np.zeros(6, dtype = np.float64)
        self.cam_rig = cam_rig if exists(cam_rig) else SpiderEyesRig(model, self.num_envs)
        self.reset_all()

    def _ball_hit_and_min_d(self, d: mujoco.MjData) -> tuple[float, float]:
        bpos = d.qpos[self.ball_qadr : self.ball_qadr + 3]
        min_d = max(0., min(float(np.linalg.norm(bpos - d.xpos[TRUNK_BODY])), float(np.linalg.norm(bpos - d.xpos[self.head_body]))) - BALL_RADIUS)
        hit = 0.0
        for ci in range(d.ncon):
            g1, g2 = int(d.contact[ci].geom1), int(d.contact[ci].geom2)
            if g1 == self.ball_geom or g2 == self.ball_geom:
                if int(self.model.geom_bodyid[g2 if g1 == self.ball_geom else g1]) in self.duck_bodies:
                    hit = 1.0
                    break
        return hit, min_d

    def _contacts(self, d: mujoco.MjData) -> np.ndarray:
        out = np.zeros(NUM_CONTACTS, dtype = np.float32)
        for ci in range(d.ncon):
            g1, g2 = int(d.contact[ci].geom1), int(d.contact[ci].geom2)
            if self.floor_geom in (g1, g2):
                ch = self.foot_to_ch.get(int(self.model.geom_bodyid[g2 if g1 == self.floor_geom else g1]))
                if exists(ch):
                    out[ch] = 1.0
        hit, min_d = self._ball_hit_and_min_d(d)
        out[2], out[3] = hit, (1.0 if min_d < 0.16 else 0.0)
        return out

    def _launch_ball(self, d: mujoco.MjData, rng: np.random.Generator, az: float | None = None):
        tx, ty = float(d.xpos[TRUNK_BODY, 0]), float(d.xpos[TRUNK_BODY, 1])
        tz = float(rng.uniform(0.12, 0.23))
        theta = float(az) if exists(az) else float(rng.uniform(0., 2. * math.pi))
        dist = float(rng.uniform(1.28, 1.55))
        bx, by, bz = tx + dist * math.cos(theta), ty + dist * math.sin(theta), float(rng.uniform(0.28, 0.40))
        ft = float(rng.uniform(0.76, 0.92))
        d.qpos[self.ball_qadr : self.ball_qadr + 7] = [bx, by, bz, 1., 0., 0., 0.]
        d.qvel[self.ball_vadr : self.ball_vadr + 6] = [(tx - bx) / ft, (ty - by) / ft, (tz - bz) / ft + 0.5 * 9.81 * ft, 0., 0., 0.]

    def _pack_state(self, d: mujoco.MjData) -> np.ndarray:
        g = -(d.xmat[TRUNK_BODY].reshape(3, 3).T @ WORLD_UP)
        mujoco.mj_objectVelocity(self.model, d, mujoco.mjtObj.mjOBJ_BODY, TRUNK_BODY, self._vbuf, 1)
        ang_l = self._vbuf[:3].copy()
        mujoco.mj_objectVelocity(self.model, d, mujoco.mjtObj.mjOBJ_BODY, TRUNK_BODY, self._vbuf, 0)
        lin_w = self._vbuf[3:6].copy()

        qw, qx, qy, qz = d.qpos[3:7]
        yaw = math.atan2(2. * (qw * qz + qx * qy), 1. - 2. * (qy * qy + qz * qz))
        cy, sy = math.cos(yaw), math.sin(yaw)
        rot_h = lambda v: np.array([cy * v[0] + sy * v[1], -sy * v[0] + cy * v[1], v[2]])
        lin_h = rot_h(lin_w)

        f_z, f_fl, f_vxy = np.empty(NUM_FEET), np.empty(NUM_FEET), np.empty(4)
        for fi in range(NUM_FEET):
            gid = int(self.foot_geoms[fi])
            rz = d.geom_xmat[gid, 6:9]
            f_z[fi] = d.geom_xpos[gid, 2] - float(np.abs(rz) @ self.foot_sizes[fi])
            f_fl[fi] = max(0., float(rz[0]))
            mujoco.mj_objectVelocity(self.model, d, mujoco.mjtObj.mjOBJ_BODY, int(self.foot_bodies[fi]), self._vbuf, 0)
            f_vxy[2 * fi], f_vxy[2 * fi + 1] = cy * self._vbuf[3] + sy * self._vbuf[4], -sy * self._vbuf[3] + cy * self._vbuf[4]

        tpos = d.xpos[TRUNK_BODY]
        bpos, bvel = d.qpos[self.ball_qadr : self.ball_qadr + 3], d.qvel[self.ball_vadr : self.ball_vadr + 3]
        rel_w = bpos - tpos
        rel_h, vel_h = rot_h(rel_w), rot_h(bvel)
        hit, min_d = self._ball_hit_and_min_d(d)
        dist_xy = max(1e-4, float(np.linalg.norm(rel_w[:2])))
        closing = float(-np.dot(bvel[:2], rel_w[:2]) / dist_xy)
        v_sq = float(bvel[0] ** 2 + bvel[1] ** 2)
        miss_xy = float(np.linalg.norm(rel_w[:2] + float(np.clip(-np.dot(rel_w[:2], bvel[:2]) / v_sq, 0., 1.3)) * bvel[:2])) if (v_sq > 0.04 and closing > 0.) else dist_xy

        return np.concatenate([
            g, ang_l, d.qpos[7 : 7 + NUM_JOINTS] - self.home_qpos[7:], d.qvel[6 : 6 + NUM_JOINTS],
            lin_h, [tpos[2]], f_z, f_fl, f_vxy, [d.xpos[self.head_body, 2]],
            rel_h, vel_h, [min_d, closing, miss_xy, hit, float(tpos[0]), float(tpos[1]), float(bpos[2])],
        ]).astype(np.float32)

    def reset_one(self, i: int):
        d, rng = self.datas[i], self.rngs[i]
        mujoco.mj_resetData(self.model, d)
        d.qpos[:21] = self.home_qpos
        d.qvel[:] = 0.0
        if not self.eval_mode:
            d.qpos[3:7] = euler_to_quat(float(rng.uniform(-0.08, 0.08)), float(rng.uniform(-0.08, 0.08)), float(rng.uniform(-math.pi, math.pi)))
            d.qpos[7:21] = np.clip(d.qpos[7:21] + rng.uniform(-0.08, 0.08, size = NUM_JOINTS), self.jnt_lo + 0.02, self.jnt_hi - 0.02)
        d.ctrl[:NUM_JOINTS] = self.home_ctrl
        mujoco.mj_forward(self.model, d)
        self._launch_ball(d, rng, az = (2. * math.pi * i / 8.) if self.eval_mode else None)
        mujoco.mj_forward(self.model, d)
        self.steps[i] = 0
        self.states[i] = self._pack_state(d)
        self.contacts[i] = self._contacts(d)

    def reset_all(self):
        for i in range(self.num_envs):
            self.reset_one(i)
        self.sensors[:] = self.cam_rig.render(self.datas)

    def step(self, actions: np.ndarray, *, auto_reset: bool = True):
        a = np.clip(np.asarray(actions, dtype = np.float32), -1., 1.)
        next_st, next_c = np.empty_like(self.states), np.empty_like(self.contacts)
        terms, truncs, need_reset = np.zeros(self.num_envs, dtype = bool), np.zeros(self.num_envs, dtype = bool), []

        for i, d in enumerate(self.datas):
            if self.steps[i] > 0 and self.steps[i] % THROW_INTERVAL == 0:
                eval_az = (0., math.pi, 0.5 * math.pi, 4. * math.pi / 3.)[(self.steps[i] // THROW_INTERVAL) % 4]
                self._launch_ball(d, self.rngs[i], az = eval_az if self.eval_mode else None)
            d.ctrl[:NUM_JOINTS] = np.clip(self.home_ctrl + ACTION_SCALE * a[i], self.jnt_lo, self.jnt_hi)
            c_any = np.zeros(NUM_CONTACTS, dtype = np.float32)
            for _ in range(N_SUBSTEPS):
                mujoco.mj_step(self.model, d, nstep = 1)
                c_any = np.maximum(c_any, self._contacts(d))
            self.steps[i] += 1

            if not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()):
                next_st[i], next_c[i], terms[i] = self.states[i], self.contacts[i], True
            else:
                next_st[i], next_c[i] = self._pack_state(d), c_any
                if c_any[2] > 0.5:
                    next_st[i, DIM_CORE + 9] = 1.0
                terms[i] = bool(dodge_terminate(torch.from_numpy(next_st[i : i + 1])).item() > 0.5)
                truncs[i] = (not terms[i]) and (self.steps[i] >= HORIZON)

            if auto_reset and (terms[i] or truncs[i]):
                need_reset.append(i)
            else:
                self.states[i], self.contacts[i] = next_st[i], next_c[i]

        next_sens = self.cam_rig.render(self.datas)
        if need_reset:
            for i in need_reset:
                self.reset_one(i)
            self.sensors[:] = self.cam_rig.render(self.datas)
        else:
            self.sensors[:] = next_sens
        return next_st, next_sens, next_c, terms, truncs

# deploy runner, evaluation & 2x2 360-degree showcase renderer

class DeployRunner:
    def __init__(self, actor: MicroDuckDodgeActor, batch_size: int, device: torch.device, noise: float = 0.0, rho: float = 0.85):
        self.actor, self.batch_size, self.device, self.noise, self.rho = actor, batch_size, device, float(noise), float(rho)
        self.obs_cache = None
        self.act_cache = actor.action_history.init_cache(batch_size, device = device)
        self.ar_noise = torch.zeros((batch_size, NUM_JOINTS), device = device)

    def reset(self, done: Tensor | None = None):
        done = torch.ones(self.batch_size, dtype = torch.bool, device = self.device) if not exists(done) else done
        self.obs_cache = self.actor.obs_history.reset(self.obs_cache, done)
        self.act_cache = self.actor.action_history.reset(self.act_cache, done)
        self.ar_noise[done] = 0.0

    @torch.no_grad()
    def __call__(self, states: Tensor, sensors: Tensor, *, random: bool = False) -> Tensor:
        obs_w, self.obs_cache = self.actor.obs_history.step(cat((states[..., :DIM_PROPRIO], sensors), dim = -1), self.obs_cache)
        past_a = self.actor.action_history.read(self.act_cache)
        if random or self.noise > 0.:
            self.ar_noise = self.rho * self.ar_noise + math.sqrt(max(1e-6, 1. - self.rho ** 2)) * torch.randn_like(self.ar_noise)
        if random:
            act = (self.ar_noise * 0.35).clamp(-1., 1.)
        else:
            feat = cat((rearrange(obs_w, 'b w d -> b (w d)'), rearrange(past_a, 'b w d -> b (w d)')), dim = -1)
            act = self.actor(feat)
            if self.noise > 0.:
                act = (act + self.ar_noise * self.noise).clamp(-1., 1.)
        self.act_cache = self.actor.action_history.push(act, self.act_cache)
        return act

@torch.no_grad()
def evaluate_dodge(model: mujoco.MjModel, actor: MicroDuckDodgeActor, device: torch.device, *, cam_rig: SpiderEyesRig | None = None, render_path: Path | None = None, seed: int = 91_000) -> dict:
    n = 8
    envs = MicroDuckDodgeEnvs(model, num_envs = n, seed = seed, eval_mode = True, cam_rig = cam_rig)
    runner = DeployRunner(actor, n, device, noise = 0.0)
    alive, ep_steps, hits, up_sums = np.ones(n, dtype = bool), np.zeros(n, dtype = np.int64), np.zeros(n, dtype = np.int64), np.zeros(n)

    ren = mujoco.Renderer(model, height = 224, width = 320) if exists(render_path) else None
    cam = mujoco.MjvCamera() if exists(render_path) else None
    if exists(cam):
        cam.type, cam.distance, cam.azimuth, cam.elevation = mujoco.mjtCamera.mjCAMERA_FREE, 1.25, 135., -24.
        cam.lookat[:] = [0., 0., 0.14]
    grid_idxs, grid_lbls, frames = (0, 4, 2, 5), ('FRONT (0°)', 'BEHIND (180°)', 'LEFT (90°)', 'RIGHT-BACK (225°)'), []

    with temp_eval(actor):
        for st in range(HORIZON):
            if not alive.any():
                break
            acts = runner(as_tensor(envs.states, device = device), as_tensor(envs.sensors, device = device)).cpu().numpy()
            ns, _, _, terms, truncs = envs.step(acts, auto_reset = False)
            for i in np.flatnonzero(alive):
                ep_steps[i] += 1
                up_sums[i] += float(-ns[i, 2])
                if float(ns[i, DIM_CORE + 9]) > 0.5:
                    hits[i] += 1
                if terms[i] or truncs[i]:
                    alive[i] = False
            if exists(ren) and st % 2 == 0:
                tiles = []
                for gi, lbl in zip(grid_idxs, grid_lbls):
                    cam.lookat[0], cam.lookat[1] = float(envs.datas[gi].xpos[TRUNK_BODY, 0]), float(envs.datas[gi].xpos[TRUNK_BODY, 1])
                    ren.update_scene(envs.datas[gi], camera = cam)
                    pil = Image.fromarray(ren.render().copy())
                    dr = ImageDraw.Draw(pil)
                    dr.rectangle([0, 0, 320, 22], fill = (14, 17, 25))
                    dr.text((6, 4), f'{lbl} [{"CLEAN" if alive[gi] else ("HIT" if hits[gi] else "FELL")}]', fill = (110, 240, 165) if alive[gi] else (255, 110, 100))
                    strip = Image.fromarray(np.clip(envs.cam_rig.last_pano_hwc[gi] * 255. + 0.5, 0, 255).astype(np.uint8)).resize((240, 28), Image.NEAREST)
                    pil.paste(strip, (40, 192))
                    dr.rectangle([39, 191, 280, 220], outline = (80, 220, 230))
                    tiles.append(np.asarray(pil))
                frames.append(np.concatenate([np.concatenate(tiles[:2], axis = 1), np.concatenate(tiles[2:4], axis = 1)], axis = 0))

    if exists(ren):
        ren.close()
    if exists(render_path) and frames:
        render_path.parent.mkdir(parents = True, exist_ok = True)
        imageio.mimsave(render_path, frames + [frames[-1]] * 8, fps = 25)

    clean_rate = float(np.mean([(hits[i] == 0 and ep_steps[i] >= HORIZON) for i in range(n)]))
    surv = float(np.mean(ep_steps / HORIZON))
    up_m = float(np.mean(up_sums / np.maximum(1, ep_steps)))
    return dict(
        clean_dodge_rate = round(clean_rate, 3),
        hit_steps = int(hits.sum()),
        surv_frac = round(surv, 3),
        mean_upright = round(up_m, 3),
        primary_score = round((0.65 * clean_rate + 0.35 * surv) * up_m, 3),
    )

# SuperMimic WM-BPTT + NeuralSpiderCam + 4-channel anticipatory contact training

def train(
    out_dir: str = './results_microduck_dodge',
    iters: int = 160,
    num_envs: int = 16,
    seed: int = 42,
    use_contact_aux: bool = True,
    contact_aux_weight: float = 0.08,
    contact_num_bins: int = 4,
    contact_bin_width: int = 8,
    contact_first_contact: bool = True,
    contact_competitive: bool = False,
    contact_channels: str = 'all',
    contact_censored_windows: bool = True,
    eval_every: int = 40,
    save_video: bool = True,
    device: str | None = None,
):
    dev = select_device(device)
    torch.manual_seed(seed)
    np.random.seed(seed)
    out = Path(out_dir)
    out.mkdir(parents = True, exist_ok = True)

    model = compile_dodge_model()
    cam_rig = SpiderEyesRig(model, num_envs)
    envs = MicroDuckDodgeEnvs(model, num_envs = num_envs, seed = seed, cam_rig = cam_rig)

    actor = MicroDuckDodgeActor().to(dev)
    world_model = WorldModel(
        dim_state = DIM_STATE, dim_action = NUM_JOINTS, dim_sim_context = 0,
        dim_hiddens = (512, 512, 512), activation = SiLU(), normed_mlp = True,
        pred_residual_state = True, pred_terminal = False, pred_reward = False,
        num_contacts = NUM_CONTACTS, contact_loss_weight = 0.25,
        rollout_loss_decay = 0.90, state_noise_scale = 0.01, state_normalizer = True,
    ).to(dev)
    neural_cam = NeuralSpiderCam(world_model.state_normalizer).to(dev)
    critic = Critic(
        dim_state = DIM_STATE, dim_goal = 0, dim_sim_context = 0,
        dim_hiddens = (256, 256), activation = SiLU(), normed_mlp = True,
        state_normalizer = world_model.state_normalizer, state_noise_scale = 0.02,
    ).to(dev)
    reward_fn = DodgeReward().to(dev)
    ema_actor = EMA(actor, beta = 0.96, include_online_model = False, update_after_step = 0, update_every = 1).to(dev)

    supermimic = SuperMimic(
        actor = actor, world_model = world_model, critic = critic,
        use_ema_critic = True, critic_ema_decay = 0.99,
        state_to_obs = lambda s, _ = None: cat((s[..., :DIM_PROPRIO], neural_cam(s)), dim = -1),
        obs_history = actor.obs_history, action_history = actor.action_history,
        obs_normalizer = False, reward_fn = reward_fn, termination_fn = dodge_terminate,
        discount_factor = 0.99, observation_noise_scale = 0.0, use_median_grad_clip = True,
    ).to(dev)
    assert contact_channels in ('all', 'ball', 'ball_hit'), f'unknown contact_channels={contact_channels!r}'
    ch_slice = dict(all = slice(0, 4), ball = slice(2, 4), ball_hit = slice(2, 3))[contact_channels]
    n_aux_ch = dict(all = 4, ball = 2, ball_hit = 1)[contact_channels]
    n_aux_feet = NUM_FEET if contact_channels == 'all' else n_aux_ch

    contact_head = AnticipatoryContactHead.from_supermimic(
        supermimic,
        num_contacts = n_aux_ch,
        num_bins = contact_num_bins,
        bin_width = contact_bin_width,
        first_contact = contact_first_contact,
        competitive = contact_competitive,
        num_feet = n_aux_feet,
    ).to(dev) if use_contact_aux else None

    buffer = StreamReplayBuffer(num_streams = num_envs, capacity = 140_000, fields = dict(
        state = ('float', DIM_STATE), action = ('float', NUM_JOINTS),
        next_state = ('float', DIM_STATE), contacts = ('float', NUM_CONTACTS),
        sensor = ('uint8', DIM_PANO), terminal = 'float',
    ))

    wm_horizon, imag_horizon, collect_steps, batch_size = 8, 12, 24, 192
    wm_updates, policy_updates, critic_updates = 14, 4, 4
    warmup_steps, warmup_wm = 80, 180

    wm_trainer = WorldModelTrainer(world_model, lr = 5e-4, weight_decay = 1e-2, lr_end = 5e-5, total_steps = warmup_wm + iters * wm_updates)
    cam_opt = AdamW(neural_cam.parameters(), lr = 1.2e-3, weight_decay = 1e-4)
    actor_groups = [dict(params = list(actor.parameters()), lr = 3e-4, weight_decay = 1e-5)]
    critic_groups = [dict(params = list(critic.parameters()), lr = 3e-4, weight_decay = 1e-5)]
    if exists(contact_head):
        actor_groups.append(dict(params = contact_head.actor_parameters(), lr = 4e-4, weight_decay = 1e-4))
        critic_groups.append(dict(params = contact_head.critic_parameters(), lr = 3e-4, weight_decay = 1e-4))
    actor_opt, critic_opt = AdamW(actor_groups, betas = (0.9, 0.95)), AdamW(critic_groups)
    actor_sched = CosineAnnealingLR(actor_opt, T_max = max(1, iters * policy_updates), eta_min = 6e-5)

    runner = DeployRunner(actor, num_envs, dev, noise = 0.24)
    seed_h = max(actor.obs_window, actor.action_window + 1)
    recent_mix = [(0.70, dict(max_age = 30_000)), (0.30, dict())]
    wm_fit_kw = dict(batch_size = batch_size, horizon = wm_horizon, fields = ('state', 'action', 'next_state', 'contacts'), sample_kwargs = dict(mixture = recent_mix))

    total_steps, t0 = 0, time.perf_counter()

    def collect(n_steps: int, *, random: bool = False, noise: float = 0.16):
        nonlocal total_steps
        runner.noise = noise
        with temp_eval(actor), torch.no_grad():
            for _ in range(n_steps):
                for i in range(num_envs):
                    if envs.steps[i] > 0 and envs.steps[i] % THROW_INTERVAL == 0:
                        buffer.end_episode(i)
                s_cur, sens_cur = envs.states.copy(), envs.sensors.copy()
                act = runner(as_tensor(s_cur, device = dev), as_tensor(sens_cur, device = dev), random = random).cpu().numpy()
                ns, _, nc, term, trunc = envs.step(act, auto_reset = True)
                done = term | trunc
                v_u8 = np.clip(sens_cur * 255. + 0.5, 0, 255).astype(np.uint8)
                for i in range(num_envs):
                    if envs.steps[i] > 1 and (envs.steps[i] - 1) % THROW_INTERVAL == 0:
                        continue
                    buffer.store_step(i, state = s_cur[i], action = act[i], next_state = ns[i], contacts = nc[i], sensor = v_u8[i], terminal = float(term[i]))
                    if done[i]:
                        buffer.end_episode(i)
                total_steps += num_envs
                if done.any():
                    runner.reset(as_tensor(done, device = dev))

    def fit_cam(n: int) -> float:
        neural_cam.train()
        fg = 0.0
        for _ in range(n):
            b = buffer.sample(batch_size, horizon = 1, mixture = recent_mix, to_named_tuple = ('state', 'sensor'), device = dev)
            loss, fg = spider_cam_loss(neural_cam(b.state[:, 0]), b.sensor[:, 0])
            cam_opt.zero_grad(set_to_none = True); loss.backward(); clip_grad_norm_(neural_cam.parameters(), 1.0); cam_opt.step()
        return fg

    c_params = sum(p.numel() for p in contact_head.parameters()) if exists(contact_head) else 0
    print(
        f'[MicroDuck Dodge] params={sum(p.numel() for p in actor.parameters()):,} | eyes={NUM_EYES} | '
        f'contacts={NUM_CONTACTS} | contact_aux={use_contact_aux}'
        f'{f"(ch={contact_channels},fc={contact_first_contact},comp={contact_competitive},{contact_num_bins}x{contact_bin_width},cens={contact_censored_windows},params={c_params:,})" if use_contact_aux else ""} '
        f'| dev={dev}',
        flush = True,
    )
    collect(warmup_steps, random = True)
    world_model.state_normalizer.update(buffer.sample(min(2048, warmup_steps * num_envs), fields = ('state',), device = dev)['state'])
    wm_loss = wm_trainer.fit(buffer, warmup_wm, **wm_fit_kw)
    fg_loss = fit_cam(warmup_wm // 2)
    print(f'[WARMUP] steps={total_steps} | wm={wm_loss:.4f} fg={fg_loss:.4f} | {time.perf_counter() - t0:.1f}s', flush = True)

    best_score, best_metrics, history = -1e9, {}, []
    for it in range(1, iters + 1):
        frac = it / max(1, iters)
        collect(collect_steps, noise = max(0.06, 0.24 * (1. - 0.70 * frac)))
        wm_loss, fg_loss = wm_trainer.fit(buffer, wm_updates, **wm_fit_kw), fit_cam(wm_updates)

        actor.train(); critic.train()
        if exists(contact_head):
            contact_head.train()
        c_stat = None

        for _ in range(policy_updates):
            sb = buffer.sample(batch_size, horizon = seed_h, mixture = recent_mix, to_named_tuple = ('state', 'sensor', 'action'), device = dev)
            s0 = sb.state[:, -1]
            past_obs = cat((sb.state[:, :-1, :DIM_PROPRIO], sb.sensor[:, :-1].float() / 255.0), dim = -1)
            past_act = sb.action[:, -(actor.action_window + 1) : -1]

            with frozen(neural_cam, eval = True):
                rollout = supermimic(s0, past_obs = past_obs, past_actions = past_act, num_rollout_timesteps = imag_horizon, update_normalizer = False)
            with torch.no_grad(), frozen(supermimic.target_critic, eval = True):
                v0 = supermimic.target_critic(s0)
            actor_loss = supermimic.actor_loss(rollout.rewards, pred_terminal = rollout.terminals, final_state = rollout.states[:, -1], baseline_value = v0)

            ca_critic = None
            if exists(contact_head):
                t0_c = seed_h - 1
                win_h = t0_c + contact_head.horizon
                if contact_censored_windows:
                    try:
                        cb = buffer.sample(
                            int(batch_size * 1.25),
                            horizon = win_h,
                            strict_horizon = False,
                            return_mask = True,
                            mixture = recent_mix,
                            fields = ('state', 'sensor', 'action', 'contacts'),
                            device = dev,
                        )
                    except ValueError:
                        cb = None
                    if exists(cb):
                        valid_idx = torch.nonzero(cb['_lens'] >= seed_h, as_tuple = True)[0][:batch_size]
                        if valid_idx.numel() > 0:
                            s_cb = cb['state'][valid_idx]
                            sens_cb = cb['sensor'][valid_idx]
                            act_cb = cb['action'][valid_idx]
                            c_cb = cb['contacts'][valid_idx, t0_c : win_h, ch_slice]
                            sm_cb = cb['_mask'][valid_idx, t0_c : win_h]
                            obs_f = rearrange(cat((s_cb[:, :t0_c + 1, :DIM_PROPRIO], sens_cb[:, :t0_c + 1].float() / 255.0), dim = -1), 'b w d -> b (w d)')
                            act_f = rearrange(act_cb[:, t0_c - actor.action_window : t0_c], 'b w d -> b (w d)')
                            tgts, msk = contact_head.targets(c_cb, step_mask = sm_cb)
                            ca_a, c_stat = contact_head(actor.latent(cat((obs_f, act_f), dim = -1)), act_cb[:, t0_c], targets = tgts, mask = msk, return_stats = True)
                            ca_critic = contact_head(critic.latent(s_cb[:, t0_c]), targets = tgts, mask = msk, critic = True)
                            actor_loss = actor_loss + contact_aux_weight * ca_a
                else:
                    try:
                        cb = buffer.sample(batch_size, horizon = seed_h + contact_head.horizon, mixture = recent_mix, to_named_tuple = ('state', 'sensor', 'action', 'contacts'), device = dev)
                    except ValueError:
                        cb = None
                    if exists(cb):
                        obs_f = rearrange(cat((cb.state[:, :t0_c + 1, :DIM_PROPRIO], cb.sensor[:, :t0_c + 1].float() / 255.0), dim = -1), 'b w d -> b (w d)')
                        act_f = rearrange(cb.action[:, t0_c - actor.action_window : t0_c], 'b w d -> b (w d)')
                        tgts, msk = contact_head.targets(cb.contacts[:, t0_c : win_h, ch_slice])
                        ca_a, c_stat = contact_head(actor.latent(cat((obs_f, act_f), dim = -1)), cb.action[:, t0_c], targets = tgts, mask = msk, return_stats = True)
                        ca_critic = contact_head(critic.latent(cb.state[:, t0_c]), targets = tgts, mask = msk, critic = True)
                        actor_loss = actor_loss + contact_aux_weight * ca_a

            actor_opt.zero_grad(); actor_loss.backward()
            clip_grad_norm_(actor.parameters(), 1.0); clip_grad_value_(actor.parameters(), 0.1)
            if exists(contact_head):
                clip_grad_norm_(contact_head.actor_parameters(), 1.0)
            actor_opt.step(); actor_sched.step(); ema_actor.update()

            for ci in range(critic_updates):
                c_loss = supermimic.critic_loss(rollout.states, rollout.rewards, pred_terminal = rollout.terminals, lam = 0.95)
                if ci == 0 and exists(ca_critic):
                    c_loss = c_loss + contact_aux_weight * ca_critic
                critic_opt.zero_grad(); c_loss.backward()
                clip_grad_norm_(critic.parameters(), 1.0)
                if exists(contact_head):
                    clip_grad_norm_(contact_head.critic_parameters(), 1.0)
                critic_opt.step(); supermimic.update_ema()

        if it % 10 == 0:
            mx.clear_cache()
            if dev.type == 'mps':
                torch.mps.empty_cache()

        if it % 20 == 0 or it == iters:
            ca_txt = f' | c_l={c_stat.loss:.3f} f_acc={c_stat.foot_acc*100:.0f}%' + (f' b_acc={c_stat.body_acc*100:.0f}%' if not math.isnan(c_stat.body_acc) else '') if exists(c_stat) else ''
            print(f'  [it {it:3d}/{iters}] steps={total_steps:6d} | wm={wm_loss:.4f} fg={fg_loss:.4f} | imag_r={float(rollout.rewards.detach().mean()):+.3f}{ca_txt} | {time.perf_counter() - t0:5.1f}s', flush = True)

        if it % eval_every == 0 or it == iters:
            ev = evaluate_dodge(model, ema_actor.ema_model, dev, cam_rig = cam_rig, render_path = (out / 'eval.mp4') if (save_video and it == iters) else None, seed = 91_000 + it)
            c_rec = dict(contact_loss = round(c_stat.loss, 4), contact_foot_acc = round(c_stat.foot_acc, 4), contact_body_acc = None if math.isnan(c_stat.body_acc) else round(c_stat.body_acc, 4)) if exists(c_stat) else {}
            history.append(dict(iter = it, steps = total_steps, wm = round(wm_loss, 4), **c_rec, **ev))
            print(f'=== [EVAL it {it:3d}] {ev} ===', flush = True)
            if ev['primary_score'] >= best_score:
                best_score, best_metrics = ev['primary_score'], ev
                torch.save(dict(actor = ema_actor.ema_model.state_dict(), metrics = ev, iter = it), out / 'best.pt')
                if save_video and it != iters:
                    evaluate_dodge(model, ema_actor.ema_model, dev, cam_rig = cam_rig, render_path = out / 'eval.mp4', seed = 99_000)

    (out / 'eval.json').write_text(json.dumps(dict(best_metrics = best_metrics, history = history), indent = 2))
    return best_metrics

if __name__ == '__main__':
    fire.Fire(train)
