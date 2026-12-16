#!/usr/bin/env python3
# /// script
# requires-python = ">= 3.10"
# dependencies = [
#     "supermimic-pytorch>=0.4.1",
#     "x-mlps-pytorch>=0.7.2",
#     "mujoco_warp_lucidrains_fork[mlx]>=0.0.8",
#     "memmap-replay-buffer>=0.3.0",
#     "mujoco>=3.12,<4.0",
#     "mlx",
#     "ema-pytorch>=0.8.3",
#     "einops>=0.8.1",
#     "fire",
#     "imageio",
#     "imageio-ffmpeg",
#     "matplotlib",
#     "numpy",
#     "pillow",
# ]
# [tool.uv.sources]
# supermimic-pytorch = { path = ".", editable = true }
# ///

"""
Rugged-terrain bipedal gait for Pollen Robotics' MicroDuck trained single-stage purely with
SuperMimic (terrain-conditioned differentiable WorldModel + BPTT + Critic + Anticipatory
Contact Aux) — zero teacher-to-student distillation, zero DAgger, zero gait priors (no CPG,
no phase clock, no mocap, no PPO).

Vision is toggleable via `--use_vision`:
  - `--use_vision=True` (default): single-stage Asymmetric Actor-Critic (inspired by LoNG,
    Yang et al., 2026). Only the critic & world model see privileged terrain state; the
    deployable actor uses 2-eye 48x32 stereo RGB (epipolar cost volume + VisionSimba) +
    proprioception mapped to a stationary 9x5 robot-centric heightmap trained with dense
    privileged reconstruction loss L_rec and an early sensing curriculum (p_gt: 0.80 -> 0.0).
  - `--use_vision=False`: symmetric ground-truth local-LiDAR actor & critic (no vision).
  - `--blind=True`: single-stage Asymmetric Actor-Critic with proprioception only (no camera).

    uv run train_microduck_rugged.py train --use_vision=True
    uv run train_microduck_rugged.py train --use_vision=False
    uv run train_microduck_rugged.py train --blind=True
    uv run train_microduck_rugged.py render_comparison
    uv run train_microduck_rugged.py run_all
"""

from __future__ import annotations

import os
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')

from collections import namedtuple
import copy
import json
import math
from pathlib import Path
import subprocess
import time
from typing import Literal

import fire
import imageio.v2 as imageio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw

import torch
import torch.nn.functional as F
from torch import Tensor, as_tensor, cat
from torch.nn import Conv2d, GroupNorm, Linear, Module, RMSNorm, Sequential, SiLU, init
from torch.nn.utils import clip_grad_norm_, clip_grad_value_
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from einops import rearrange, repeat
from ema_pytorch import EMA
from memmap_replay_buffer import StreamReplayBuffer
from torch_einops_utils import frozen, pad_right_at_dim, temp_eval
from x_mlps_pytorch import VisionSimba
from x_mlps_pytorch.normed_mlp import MLP as NormedMLP

from supermimic_pytorch import (
    AnticipatoryContactHead,
    Critic,
    HistoryWindow,
    SuperMimic,
    WelfordNormalizer,
    WorldModel,
    WorldModelTrainer,
    load_skill,
)

# constants

CONTROL_HZ = 50
N_SUBSTEPS = 5
PHYSICS_DT = 1. / (CONTROL_HZ * N_SUBSTEPS)
STEP_DT = PHYSICS_DT * N_SUBSTEPS
ACTION_SCALE = 0.80
KP_MULT = 3.0
KV = 0.1

TRUNK_BODY = 1
NUM_JOINTS = 14
NUM_FEET = 2
FEET = ('left', 'right')
FATAL_BODY_NAMES = frozenset(('trunk_base', 'jaw_soft', 'neck', 'neck_pitch', 'yaw_roll_motion'))
WORLD_UP = np.array([0., 0., 1.], dtype = np.float64)
HEAD_ROT_STAND = np.array([[0., 0., -1.], [0., 1., 0.], [1., 0., 0.]], dtype = np.float64)

CMD_VX_DEFAULT = 0.15
POSE_STDS = np.array([
    0.30, 0.05, 0.40, 0.40, 0.25,
    0.35, 0.35, 0.35, 0.35,
    0.30, 0.05, 0.40, 0.40, 0.25,
], dtype = np.float32)
LEG_MASK = np.array([True] * 5 + [False] * 4 + [True] * 5, dtype = bool)
PROPRIO_SCALE = np.array([1.] * 3 + [5.] * 3 + [1.] * NUM_JOINTS + [10.] * NUM_JOINTS, dtype = np.float32)

TERRAIN_KINDS = ('stairs', 'rough_blocks', 'ridges', 'slopes', 'mixed')
N_TERRAIN_BOXES = 160
HMAP_X_MIN, HMAP_X_MAX = -0.50, 3.30
HMAP_Y_MIN, HMAP_Y_MAX = -0.95, 0.95
HMAP_RES = 0.01
HMAP_W = int(round((HMAP_X_MAX - HMAP_X_MIN) / HMAP_RES)) + 1
HMAP_H = int(round((HMAP_Y_MAX - HMAP_Y_MIN) / HMAP_RES)) + 1

LIDAR_XS = np.array([-0.06, -0.02, 0.02, 0.06, 0.10, 0.14, 0.18, 0.24, 0.30], dtype = np.float32)
LIDAR_YS = np.array([-0.08, -0.04, 0.00, 0.04, 0.08], dtype = np.float32)
LIDAR_NX, LIDAR_NY = len(LIDAR_XS), len(LIDAR_YS)
DIM_LIDAR = LIDAR_NX * LIDAR_NY
LIDAR_REF_Z = -0.12
HEIGHT_SCALE = 0.05

STEREO_BASELINE = 0.070
STEREO_PITCH_DEG = 44.0
STEREO_FOVY = 80.0
STEREO_H, STEREO_W, STEREO_C = 32, 48, 3
STEREO_MAX_DISP = 11

# state [54] = dyn [0:50] (pose-invariant physics) + pose [50:54] (x, y, z, yaw)
# dyn: g(3), ang(3), q_rel(14), dq(14) | lin_h(3), yaw_rate(1), foot_z_rel(2), foot_flat(2), foot_vxy_h(4), foot_xy_rel(4)

DIM_PROPRIO = 34
DIM_DYN = 50
DIM_POSE = 4
DIM_STATE = DIM_DYN + DIM_POSE
DIM_WM_STEP_CTX = DIM_LIDAR + 7
DIM_CMD = 1
DIM_ACTOR_OBS = DIM_PROPRIO + DIM_CMD + DIM_LIDAR

STONE_PALETTE = (
    np.array([0.44, 0.47, 0.51]),
    np.array([0.55, 0.50, 0.43]),
    np.array([0.36, 0.41, 0.46]),
    np.array([0.58, 0.54, 0.47]),
    np.array([0.47, 0.45, 0.41]),
    np.array([0.39, 0.46, 0.43]),
    np.array([0.50, 0.44, 0.42]),
)

TerrainQuery = namedtuple('TerrainQuery', ('trunk_h', 'foot_clear', 'foot_ahead', 'slope', 'lidar'))
TerrainPred = namedtuple('TerrainPred', ('state', 'terminal', 'reward', 'contacts', 'embed'))

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def scale_grad(t: Tensor, scale: float) -> Tensor:
    return t if scale >= 1. else t * scale + t.detach() * (1. - scale)

def cosine_decay(start: float, end: float, frac: float) -> float:
    return end + 0.5 * (start - end) * (1. + math.cos(math.pi * min(max(frac, 0.), 1.)))

def add_lidar_noise(lidar: Tensor, bias: Tensor, step_sigma: float) -> Tensor:
    bias = bias.unsqueeze(1) if lidar.ndim == 3 else bias
    return (lidar + bias + torch.randn_like(lidar) * step_sigma).clamp(-4., 4.)

def select_device(device_str: str | None = None) -> torch.device:
    if exists(device_str):
        return torch.device(device_str)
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

def yaw_from_quat(q: np.ndarray) -> float:
    return math.atan2(2. * (q[0] * q[3] + q[1] * q[2]), 1. - 2. * (q[2] * q[2] + q[3] * q[3]))

def heading_cmd_from_pose(pose: Tensor) -> Tensor:
    y, yaw = pose[..., 1], pose[..., 3]
    target_yaw = (-0.55 * y).clamp(-0.35, 0.35)
    err = torch.atan2(torch.sin(target_yaw - yaw), torch.cos(target_yaw - yaw))
    return (1.25 * err).clamp(-0.60, 0.60).unsqueeze(-1)

def rugged_score(ev: dict) -> float:
    return max(0., ev['ev_x']) * (0.4 + 0.6 * ev['ev_survival']) + 0.002 * ev['ev_return']

def ensure_microduck_dir() -> Path:
    here = Path(__file__).resolve().parent
    rel = Path('microduck_rl/src/mjlab_microduck/robot/microduck')
    for root in (here, here.parent, Path.home() / 'dl'):
        if (root / rel / 'scene.xml').exists():
            return root / rel
    target = here.parent / 'microduck_rl'
    subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/pollen-robotics/microduck_rl', str(target)], check = True)
    return here.parent / rel

def stereo_cam_pose(side_y: float, pitch_down_deg: float = STEREO_PITCH_DEG) -> tuple[np.ndarray, np.ndarray]:
    p = math.radians(pitch_down_deg)
    d_w = np.array([math.cos(p), 0., -math.sin(p)], dtype = np.float64)
    r_w = np.cross(d_w, WORLD_UP)
    r_w /= np.linalg.norm(r_w)
    u_w = np.cross(r_w, d_w)
    quat = np.zeros(4, dtype = np.float64)
    mujoco.mju_mat2Quat(quat, (HEAD_ROT_STAND.T @ np.column_stack([r_w, u_w, -d_w])).reshape(-1))
    return HEAD_ROT_STAND.T @ np.array([0.076, side_y, 0.022]), quat

# terrain generation, MuJoCo spec & analytic heightfield rasterization

def generate_terrain_boxes(kind: str, level: float, rng: np.random.Generator) -> list[tuple]:
    boxes: list[tuple] = []
    q_id = np.array([1., 0., 0., 0.], dtype = np.float64)
    if level <= 1e-4 or kind == 'flat':
        return boxes

    def rand_rgba():
        base = STONE_PALETTE[int(rng.integers(0, len(STONE_PALETTE)))]
        col = np.clip(base + rng.uniform(-0.07, 0.07, size = 3), 0.16, 0.80)
        return [float(col[0]), float(col[1]), float(col[2]), 1.]

    def add_pavers(
        xc: float,
        half_x: float,
        h: float,
        q = q_id,
        zc: float | None = None,
        hz: float | None = None,
        y_edges = (-0.80, -0.46, -0.22, -0.04, 0.14, 0.38, 0.80)
    ):
        shift = float(rng.uniform(-0.04, 0.04))
        edges = [y_edges[0]] + [y + shift for y in y_edges[1:-1]] + [y_edges[-1]]
        for y0, y1 in zip(edges[:-1], edges[1:]):
            if len(boxes) >= N_TERRAIN_BOXES or (y1 - y0) < 0.04:
                continue
            pos = [xc, 0.5 * (y0 + y1), default(zc, 0.5 * h)]
            size = [half_x, 0.5 * (y1 - y0) - 0.0005, default(hz, 0.5 * h)]
            boxes.append((pos, size, q, rand_rgba()))

    def add_cobbles(x_start: float, n_cols: int, dx: float, y_edges, max_h: float, min_h: float = 0.002) -> float:
        x = x_start
        for _ in range(n_cols):
            if x >= 2.95 or len(boxes) >= N_TERRAIN_BOXES:
                break
            for y0, y1 in zip(y_edges[:-1], y_edges[1:]):
                if len(boxes) >= N_TERRAIN_BOXES:
                    break
                h = float(rng.uniform(min_h, max_h))
                if h > 0.002:
                    pos = [x + 0.5 * dx, 0.5 * (y0 + y1), 0.5 * h]
                    size = [0.5 * dx - 0.0008, 0.5 * (y1 - y0) - 0.0008, 0.5 * h]
                    boxes.append((pos, size, q_id, rand_rgba()))
            x += dx
        return x

    def add_ramps(x_start: float, segs, max_deg: float, seg_len: float = 0.19, thick: float = 0.024) -> float:
        x = x_start
        z_cur = 0.
        for sgn in segs:
            if x >= 2.95 or len(boxes) >= N_TERRAIN_BOXES:
                break
            ang = sgn * math.radians(max_deg)
            dz = seg_len * math.sin(ang)
            if z_cur + dz < -0.005:
                ang = 0.
                dz = 0.
            dx_h = seg_len * math.cos(ang)
            zc = z_cur + 0.5 * dz - 0.5 * thick / max(0.5, math.cos(ang))
            add_pavers(
                x + 0.5 * dx_h,
                0.5 * seg_len + 0.004,
                thick,
                q = euler_to_quat(0., -ang, 0.),
                zc = zc,
                hz = 0.5 * thick
            )
            x += dx_h
            z_cur += dz
        return x

    if kind == 'stairs':
        step_h = float(rng.uniform(0.013, 0.017)) * level
        tread = float(rng.uniform(0.14, 0.17))
        x = 0.20 + float(rng.uniform(-0.02, 0.04))
        peak = int(rng.choice([3, 4]))
        up = list(range(1, peak + 1))
        down = list(range(peak - 1, -1, -1))
        for lvl in up + [peak] + down + up[:-1] + down[1:] + up:
            h = lvl * step_h
            if h > 0.0015 and x < 3.05:
                add_pavers(x + 0.5 * tread, 0.5 * tread - 0.0005, h)
            x += tread

    elif kind == 'rough_blocks':
        dx = float(rng.uniform(0.10, 0.13))
        add_cobbles(0.20, 28, dx, [-0.80, -0.45, -0.20, -0.02, 0.16, 0.42, 0.80], 0.022 * level)

    elif kind == 'ridges':
        x = 0.20 + float(rng.uniform(0., 0.05))
        idx = 0
        while x < 2.95 and len(boxes) < N_TERRAIN_BOXES:
            w = float(rng.uniform(0.07, 0.13))
            h = float(rng.uniform(0.012, 0.022) * level)
            if idx % 3 == 1:
                hl = h
                hr = float(rng.uniform(0.003, 0.009) * level)
                if rng.random() < 0.5:
                    hl, hr = hr, hl
                add_pavers(x + 0.5 * w, 0.5 * w, hl, y_edges = (0., 0.22, 0.48, 0.80))
                add_pavers(x + 0.5 * w, 0.5 * w, hr, y_edges = (-0.80, -0.48, -0.22, 0.))
            else:
                add_pavers(x + 0.5 * w, 0.5 * w, h)
            x += w + float(rng.uniform(0.07, 0.13))
            idx += 1

    elif kind == 'slopes':
        segs = [1, 1, 0, -1, -1, 0, 1, 1, -1, -1, 1, 0, -1, 1, -1]
        add_ramps(0.20, segs, float(rng.uniform(9., 12.)) * level)

    elif kind == 'mixed':
        x = 0.20
        add_pavers(x + 0.045, 0.045, 0.016 * level)
        x += 0.16
        for lvl in (1, 2, 3, 3, 2, 1):
            add_pavers(x + 0.075, 0.0745, lvl * 0.015 * level)
            x += 0.15
        x = add_cobbles(x + 0.06, 7, 0.11, [-0.80, -0.35, -0.08, 0.14, 0.42, 0.80], 0.021 * level, min_h = 0.004)
        add_ramps(x + 0.04, (1, 0, -1), 10.5 * level, seg_len = 0.18)

    return boxes[:N_TERRAIN_BOXES]

def compile_terrain_model(kind: str, level: float, seed: int) -> tuple[mujoco.MjModel, list[tuple]]:
    boxes = generate_terrain_boxes(kind, level, np.random.default_rng(seed))
    spec = mujoco.MjSpec.from_file(str(ensure_microduck_dir() / 'scene.xml'))
    head = spec.body('jaw_soft')

    for name, sy in (('left_eye', +0.5 * STEREO_BASELINE), ('right_eye', -0.5 * STEREO_BASELINE)):
        p_loc, quat = stereo_cam_pose(sy)
        cam = head.add_camera()
        cam.name = name
        cam.pos[:] = p_loc
        cam.quat[:] = quat
        cam.fovy = STEREO_FOVY

        for suffix, off_x, rad, col in (
            ('housing', -0.004, 0.0095, [0.10, 0.12, 0.16, 1.]),
            ('lens', 0.001, 0.0065, [0.08, 0.88, 0.96, 1.]),
        ):
            g = head.add_geom()
            g.name = f'{name}_{suffix}'
            g.type = mujoco.mjtGeom.mjGEOM_SPHERE
            g.pos[:] = HEAD_ROT_STAND.T @ np.array([0.076 + off_x, sy, 0.022])
            g.size[:] = [rad, 0., 0.]
            g.rgba[:] = col
            g.contype = 0
            g.conaffinity = 0
            g.density = 0.

    for i in range(N_TERRAIN_BOXES):
        g = spec.worldbody.add_geom()
        g.name = f'terr_{i}'
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        if i < len(boxes):
            pos, sz, quat, rgba = boxes[i]
            g.pos[:] = pos
            g.size[:] = sz
            g.quat[:] = quat
            g.rgba[:] = rgba
            g.contype = 1
            g.conaffinity = 1
            g.condim = 3
            g.friction[:] = [1., 0.005, 0.0001]
        else:
            g.pos[:] = [0., 0., -5.]
            g.size[:] = [0.01, 0.01, 0.01]
            g.quat[:] = [1., 0., 0., 0.]
            g.rgba[:] = [0.4, 0.4, 0.4, 0.]
            g.contype = 0
            g.conaffinity = 0

    model = spec.compile()
    model.opt.timestep = PHYSICS_DT
    model.actuator_gainprm[:, 0] *= KP_MULT
    model.actuator_biasprm[:, 1] = -model.actuator_gainprm[:, 0]
    model.actuator_biasprm[:, 2] = -KV

    for gi in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gi) or ''
        keep = name in ('floor', 'left_foot_collision', 'right_foot_collision') or name.startswith('terr_')
        if (model.geom_contype[gi] or model.geom_conaffinity[gi]) and not keep:
            model.geom_condim[gi] = 1

    return model, boxes

def rasterize_boxes_heightfield(boxes: list[tuple]) -> np.ndarray:
    xs = np.linspace(HMAP_X_MIN, HMAP_X_MAX, HMAP_W, dtype = np.float64)
    ys = np.linspace(HMAP_Y_MIN, HMAP_Y_MAX, HMAP_H, dtype = np.float64)
    hmap = np.zeros((HMAP_H, HMAP_W), dtype = np.float32)

    def bounds(cx, cy, rx, ry):
        ix0 = max(0, int(math.floor((cx - rx - HMAP_X_MIN) / HMAP_RES)))
        ix1 = min(HMAP_W, int(math.ceil((cx + rx - HMAP_X_MIN) / HMAP_RES)) + 1)
        iy0 = max(0, int(math.floor((cy - ry - HMAP_Y_MIN) / HMAP_RES)))
        iy1 = min(HMAP_H, int(math.ceil((cy + ry - HMAP_Y_MIN) / HMAP_RES)) + 1)
        return ix0, ix1, iy0, iy1

    for pos, sz, quat, _ in boxes:
        px, py, pz = map(float, pos)
        sx, sy, sz_h = map(float, sz)
        qx, qy, qz = map(float, quat[1:4])

        if abs(qx) < 1e-6 and abs(qy) < 1e-6 and abs(qz) < 1e-6:
            ix0, ix1, iy0, iy1 = bounds(px, py, sx, sy)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            mask = (np.abs(ys[iy0:iy1] - py) <= sy + 1e-6)[:, None] & (np.abs(xs[ix0:ix1] - px) <= sx + 1e-6)[None, :]
            sub = hmap[iy0:iy1, ix0:ix1]
            sub[mask] = np.maximum(sub[mask], np.float32(max(0., pz + sz_h)))
        else:
            R = np.zeros(9, dtype = np.float64)
            mujoco.mju_quat2Mat(R, np.asarray(quat, dtype = np.float64))
            R = R.reshape(3, 3)
            rad = math.sqrt(sx * sx + sy * sy + sz_h * sz_h)
            ix0, ix1, iy0, iy1 = bounds(px, py, rad, rad)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            gx, gy = np.meshgrid(xs[ix0:ix1], ys[iy0:iy1])
            z0 = 2.0
            dx, dy, dz = gx - px, gy - py, z0 - pz
            o = [R[0, a] * dx + R[1, a] * dy + R[2, a] * dz for a in range(3)]
            d = [-R[2, a] for a in range(3)]
            t_min, t_max, valid = np.full_like(gx, -1e9), np.full_like(gx, 1e9), np.ones_like(gx, dtype = bool)
            for o_a, d_a, s_a in zip(o, d, (sx, sy, sz_h)):
                if abs(d_a) < 1e-9:
                    valid &= np.abs(o_a) <= s_a
                else:
                    ta, tb = (-s_a - o_a) / d_a, (s_a - o_a) / d_a
                    t_min = np.maximum(t_min, np.minimum(ta, tb))
                    t_max = np.minimum(t_max, np.maximum(ta, tb))
            hit = valid & (t_max >= t_min) & (t_min >= 0.)
            if hit.any():
                sub = hmap[iy0:iy1, ix0:ix1]
                sub[hit] = np.maximum(sub[hit], np.maximum(0., (z0 - t_min[hit]).astype(np.float32)))

    return hmap

# differentiable GPU heightfield bank

class TerrainBank(Module):
    def __init__(self, heightmaps: list[np.ndarray] | np.ndarray, device: torch.device, capacity: int = 192):
        super().__init__()
        h_np = np.asarray(heightmaps, dtype = np.float32)
        k = int(h_np.shape[0])
        cap = max(int(capacity), k)
        h_exact = torch.zeros((cap, 1, HMAP_H, HMAP_W), dtype = torch.float32, device = device)
        h_smooth = torch.zeros((cap, 1, HMAP_H, HMAP_W), dtype = torch.float32, device = device)
        h0 = torch.from_numpy(h_np).unsqueeze(1).to(device)
        h_exact[:k] = h0
        h_smooth[:k] = self._blur(h0)
        self.register_buffer('h_exact', h_exact, persistent = False)
        self.register_buffer('h_smooth', h_smooth, persistent = False)

        gx, gy = np.meshgrid(LIDAR_XS, LIDAR_YS, indexing = 'ij')
        grid_xy = np.stack([gx.reshape(-1), gy.reshape(-1)], axis = -1).astype(np.float32)
        self.register_buffer('lidar_xy', torch.from_numpy(grid_xy).to(device), persistent = False)
        self.capacity = cap
        self.num_terrains = k
        self._write_ptr = k

    @staticmethod
    def _blur(h: Tensor, sigma: float = 4.0) -> Tensor:
        rad = int(math.ceil(2.5 * sigma))
        k1 = torch.exp(-0.5 * (torch.arange(-rad, rad + 1, device = h.device, dtype = h.dtype) / sigma).square())
        k1 = k1 / k1.sum()
        h = F.conv2d(F.pad(h, (rad, rad, 0, 0), mode = 'replicate'), k1.view(1, 1, 1, -1))
        return F.conv2d(F.pad(h, (0, 0, rad, rad), mode = 'replicate'), k1.view(1, 1, -1, 1))

    def append_heightmap(self, hmap_np: np.ndarray) -> int:
        idx = self._write_ptr % self.capacity
        self._write_ptr += 1
        h = torch.from_numpy(np.asarray(hmap_np, dtype = np.float32)).to(self.h_exact.device).view(1, 1, HMAP_H, HMAP_W)
        self.h_exact[idx] = h[0]
        self.h_smooth[idx] = self._blur(h)[0]
        self.num_terrains = min(self.capacity, self._write_ptr)
        return idx

    def sample_world_xy(self, terrain_ids: Tensor, wx: Tensor, wy: Tensor, *, smooth: bool = False) -> Tensor:
        orig_shape = wx.shape
        b = orig_shape[0]
        tids = terrain_ids.reshape(b, 1).long().clamp(0, self.capacity - 1)
        fx = ((wx.reshape(b, -1) - HMAP_X_MIN) / HMAP_RES).clamp(0., float(HMAP_W - 1) - 1e-4)
        fy = ((wy.reshape(b, -1) - HMAP_Y_MIN) / HMAP_RES).clamp(0., float(HMAP_H - 1) - 1e-4)
        ix0, iy0 = fx.long(), fy.long()
        tx, ty = fx - ix0.to(fx.dtype), fy - iy0.to(fy.dtype)

        src = (self.h_smooth if smooth else self.h_exact).squeeze(1).reshape(-1)
        idx00 = (tids * (HMAP_H * HMAP_W) + iy0 * HMAP_W + ix0).reshape(-1)
        idx4 = cat((idx00, idx00 + 1, idx00 + HMAP_W, idx00 + HMAP_W + 1), dim = 0)
        h00, h01, h10, h11 = (t.reshape(b, -1) for t in src.index_select(0, idx4).chunk(4, dim = 0))
        out = (1. - ty) * ((1. - tx) * h00 + tx * h01) + ty * ((1. - tx) * h10 + tx * h11)
        return out.reshape(orig_shape)

    def query_lidar(self, pose: Tensor, terrain_ids: Tensor) -> Tensor:
        lead = pose.shape[:-1]
        x, y, z, yaw = pose[..., 0:1], pose[..., 1:2], pose[..., 2:3], pose[..., 3:4]
        cy, sy = torch.cos(yaw), torch.sin(yaw)
        lx, ly = self.lidar_xy[:, 0], self.lidar_xy[:, 1]
        h = self.sample_world_xy(terrain_ids, x + cy * lx - sy * ly, y + sy * lx + cy * ly)
        return ((h - z - LIDAR_REF_Z) / HEIGHT_SCALE).clamp(-4., 4.).reshape(*lead, DIM_LIDAR)

    def query(self, state: Tensor, terrain_ids: Tensor, *, include_lidar: bool = False) -> TerrainQuery:
        pose = state[..., DIM_DYN : DIM_DYN + DIM_POSE]
        x, y, z, yaw = pose[..., 0], pose[..., 1], pose[..., 2], pose[..., 3]
        cy, sy = torch.cos(yaw), torch.sin(yaw)
        foot_min_z = z.unsqueeze(-1) + state[..., 38:40]
        flx, fly, frx, fry = state[..., 46], state[..., 47], state[..., 48], state[..., 49]

        foot_lx = torch.stack((flx - 0.022, flx, flx + 0.024, frx - 0.022, frx, frx + 0.024, flx + 0.042, frx + 0.042), dim = -1)
        foot_ly = torch.stack((fly, fly, fly, fry, fry, fry, fly, fry), dim = -1)

        if include_lidar:
            lead = pose.shape[:-1]
            lx_lid = self.lidar_xy[:, 0].view(*([1] * len(lead)), DIM_LIDAR).expand(*lead, DIM_LIDAR)
            ly_lid = self.lidar_xy[:, 1].view(*([1] * len(lead)), DIM_LIDAR).expand(*lead, DIM_LIDAR)
            ex_lx, ex_ly = cat((lx_lid, foot_lx), dim = -1), cat((ly_lid, foot_ly), dim = -1)
        else:
            ex_lx, ex_ly = foot_lx, foot_ly

        wx_ex = x.unsqueeze(-1) + cy.unsqueeze(-1) * ex_lx - sy.unsqueeze(-1) * ex_ly
        wy_ex = y.unsqueeze(-1) + sy.unsqueeze(-1) * ex_lx + cy.unsqueeze(-1) * ex_ly
        h_ex = self.sample_world_xy(terrain_ids, wx_ex, wy_ex)

        lidar = ((h_ex[..., :DIM_LIDAR] - z.unsqueeze(-1) - LIDAR_REF_Z) / HEIGHT_SCALE).clamp(-4., 4.) if include_lidar else None
        h_f = h_ex[..., DIM_LIDAR:] if include_lidar else h_ex
        h_foot = torch.stack((h_f[..., 0:3].amax(dim = -1), h_f[..., 3:6].amax(dim = -1)), dim = -1)

        z0, p4, n4 = torch.zeros_like(x), torch.full_like(x, 0.04), torch.full_like(x, -0.04)
        sm_lx = torch.stack((z0, p4, n4, z0, z0), dim = -1)
        sm_ly = torch.stack((z0, z0, z0, p4, n4), dim = -1)
        h_sm = self.sample_world_xy(
            terrain_ids,
            x.unsqueeze(-1) + cy.unsqueeze(-1) * sm_lx - sy.unsqueeze(-1) * sm_ly,
            y.unsqueeze(-1) + sy.unsqueeze(-1) * sm_lx + cy.unsqueeze(-1) * sm_ly,
            smooth = True,
        )
        slope = torch.stack(((h_sm[..., 1] - h_sm[..., 2]) / 0.08, (h_sm[..., 3] - h_sm[..., 4]) / 0.08), dim = -1)
        return TerrainQuery(z - h_sm[..., 0], foot_min_z - h_foot, foot_min_z - h_f[..., 6:8], slope, lidar)

    def query_wm_step_context(self, state: Tensor, terrain_ids: Tensor) -> Tensor:
        q = self.query(state, terrain_ids, include_lidar = True)
        return cat((
            q.lidar,
            (q.foot_clear / HEIGHT_SCALE).clamp(-4., 4.),
            (q.foot_ahead / HEIGHT_SCALE).clamp(-4., 4.),
            ((q.trunk_h - 0.12) / HEIGHT_SCALE).unsqueeze(-1).clamp(-4., 4.),
            q.slope.clamp(-1., 1.),
        ), dim = -1)

# batched Metal stereo camera rig

class StereoEyesRig:
    def __init__(self, models: list[mujoco.MjModel], width: int = STEREO_W, height: int = STEREO_H):
        import mlx.core as mx
        from mujoco_warp.mps.robot import BatchedEngine

        self._mx = mx
        self.num_worlds = len(models)
        ref = models[0]
        robot_bodies = set(range(1, ref.nbody))
        supported = {int(mujoco.mjtGeom.mjGEOM_PLANE), int(mujoco.mjtGeom.mjGEOM_BOX)}
        self.gids = [g for g in range(ref.ngeom) if int(ref.geom_bodyid[g]) not in robot_bodies and int(ref.geom_type[g]) in supported]

        ren_model = copy.copy(ref)
        ren_model.geom_contype[:] = ren_model.geom_conaffinity[:] = 0
        self.eng = BatchedEngine(ren_model, nworld = self.num_worlds, coop = True, tree = False)
        self.eng._mbf_dirty = False
        self.renderer = self.eng.make_renderer(
            ref, camera = ('left_eye', 'right_eye'), width = width, height = height, geom_ids = self.gids,
            checker_scale = 5.0, checker_rgb1 = (0.24, 0.28, 0.34), checker_rgb2 = (0.18, 0.22, 0.27),
            light_dir = (0.35, 0.25, 0.90), ambient = 0.34, diffuse = 0.56, headlight = 0.10, haze_dist = 6.0,
        )
        self.sync_models(models)

    def sync_models(self, models: list[mujoco.MjModel]):
        geom_sizes = np.stack([m.geom_size.astype(np.float32) for m in models], axis = 0)
        self.eng.set_world_tables(np.arange(self.num_worlds, dtype = np.int32), geom_size = geom_sizes)
        self.eng.flush_world_tables()
        rgba = np.zeros((self.num_worlds, len(self.gids), 4), dtype = np.float32)
        for w, m in enumerate(models):
            for k, gid in enumerate(self.gids):
                name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid) or ''
                rgba[w, k] = [0.24, 0.28, 0.34, 1.] if name == 'floor' else m.geom_rgba[gid]
        self.renderer.set_geom_rgba(rgba)

    def render_uint8(self, datas: list[mujoco.MjData]) -> np.ndarray:
        mx = self._mx
        n = len(datas)
        pad = datas + [datas[-1]] * (self.num_worlds - n) if n < self.num_worlds else datas[:self.num_worlds]
        self.eng.xpos = mx.array(np.stack([d.xpos for d in pad], 0).astype(np.float32))
        self.eng.xmat = mx.array(np.stack([d.xmat.reshape(-1, 3, 3) for d in pad], 0).astype(np.float32))
        self.eng.geom_xpos = mx.array(np.stack([d.geom_xpos for d in pad], 0).astype(np.float32))
        self.eng.geom_xmat = mx.array(np.stack([d.geom_xmat.reshape(-1, 3, 3) for d in pad], 0).astype(np.float32))
        self.eng._kin_dirty = False
        rgb = self.renderer.render(self.eng)
        mx.eval(rgb)
        arr = (np.asarray(rgb, dtype = np.float32)[:n] * 255.).clip(0., 255.).astype(np.uint8)
        return np.ascontiguousarray(arr.transpose(0, 1, 4, 2, 3))

# parallel rugged-terrain MuJoCo environments

class MicroDuckRuggedEnvs:
    def __init__(
        self,
        specs: list[tuple[str, float, int]],
        *,
        horizon: int = 400,
        seed: int = 0,
        reset_noise_scale: float = 1.0,
        random_x_spawn_prob: float = 0.0,
        device: torch.device = torch.device('cpu'),
    ):
        self.num_envs = len(specs)
        self.specs = list(specs)
        self.horizon = int(horizon)
        self.reset_noise_scale = float(reset_noise_scale)
        self.random_x_spawn_prob = float(random_x_spawn_prob)

        self.models, self.datas, self.hmaps = [], [], []
        for kind, level, t_seed in specs:
            m, boxes = compile_terrain_model(kind, level, t_seed)
            self.models.append(m)
            self.datas.append(mujoco.MjData(m))
            self.hmaps.append(rasterize_boxes_heightfield(boxes))

        self.terrain_bank = TerrainBank(self.hmaps, device = device, capacity = 256)
        self.terrain_ids = np.arange(self.num_envs, dtype = np.float32).reshape(self.num_envs, 1)

        m0 = self.models[0]
        stand = m0.key('STAND')
        self.home_qpos = stand.qpos[:21].copy()
        self.home_ctrl = stand.ctrl[:NUM_JOINTS].copy()
        self.jnt_lo, self.jnt_hi = m0.jnt_range[1 : 1 + NUM_JOINTS, 0].copy(), m0.jnt_range[1 : 1 + NUM_JOINTS, 1].copy()
        self.foot_geoms = np.array([mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_GEOM, f'{s}_foot_collision') for s in FEET], dtype = np.int64)
        self.foot_sizes = m0.geom_size[self.foot_geoms].copy()
        self.foot_bodies = np.array([m0.geom_bodyid[g] for g in self.foot_geoms], dtype = np.int64)
        self.fatal_bodies = {i for i in range(1, m0.nbody) if (mujoco.mj_id2name(m0, mujoco.mjtObj.mjOBJ_BODY, i) or '') in FATAL_BODY_NAMES}

        self.rngs = [np.random.default_rng(seed + 1009 * i) for i in range(self.num_envs)]
        self.steps = np.zeros(self.num_envs, dtype = np.int64)
        self.states = np.zeros((self.num_envs, DIM_STATE), dtype = np.float32)
        self.contacts = np.zeros((self.num_envs, NUM_FEET), dtype = np.float32)
        self._vel_buf = np.zeros(6, dtype = np.float64)
        self.reset_all()

    def rebuild_env_terrain(self, i: int, kind: str, level: float, t_seed: int):
        m, boxes = compile_terrain_model(kind, level, t_seed)
        hmap = rasterize_boxes_heightfield(boxes)
        self.specs[i] = (kind, level, t_seed)
        self.models[i] = m
        self.datas[i] = mujoco.MjData(m)
        self.hmaps[i] = hmap
        self.terrain_ids[i, 0] = float(self.terrain_bank.append_heightmap(hmap))

    def _hmap_max_patch(self, i: int, x: float, y: float, r: float = 0.065) -> float:
        ix0 = max(0, int(math.floor((x - r - HMAP_X_MIN) / HMAP_RES)))
        ix1 = min(HMAP_W, int(math.ceil((x + r - HMAP_X_MIN) / HMAP_RES)) + 1)
        iy0 = max(0, int(math.floor((y - r - HMAP_Y_MIN) / HMAP_RES)))
        iy1 = min(HMAP_H, int(math.ceil((y + r - HMAP_Y_MIN) / HMAP_RES)) + 1)
        return float(self.hmaps[i][iy0:iy1, ix0:ix1].max()) if (ix1 > ix0 and iy1 > iy0) else 0.

    def _hmap_at(self, i: int, x: float, y: float) -> float:
        ix = int(np.clip((x - HMAP_X_MIN) / HMAP_RES, 0., HMAP_W - 1.001))
        iy = int(np.clip((y - HMAP_Y_MIN) / HMAP_RES, 0., HMAP_H - 1.001))
        return float(self.hmaps[i][iy, ix])

    def _contacts_and_body_hit(self, m: mujoco.MjModel, d: mujoco.MjData) -> tuple[np.ndarray, bool]:
        c = np.zeros(NUM_FEET, dtype = np.float32)
        fg0, fg1 = int(self.foot_geoms[0]), int(self.foot_geoms[1])
        body_hit = False
        for ci in range(d.ncon):
            g1, g2 = int(d.contact[ci].geom1), int(d.contact[ci].geom2)
            b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
            if (b1 == 0) != (b2 == 0):
                rg, rb = (g2, b2) if b1 == 0 else (g1, b1)
                if rg == fg0:
                    c[0] = 1.
                elif rg == fg1:
                    c[1] = 1.
                elif rb in self.fatal_bodies:
                    body_hit = True
        return c, body_hit

    def _extract_state(self, i: int) -> tuple[np.ndarray, float, float]:
        m, d = self.models[i], self.datas[i]
        g = -(d.xmat[TRUNK_BODY].reshape(3, 3).T @ WORLD_UP)
        upright = float(-g[2])

        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, TRUNK_BODY, self._vel_buf, 1)
        ang_local = self._vel_buf[:3].copy()
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, TRUNK_BODY, self._vel_buf, 0)
        yaw_rate, lin_world = float(self._vel_buf[2]), self._vel_buf[3:6].copy()

        tx, ty, tz = map(float, d.xpos[TRUNK_BODY])
        yaw = yaw_from_quat(d.qpos[3:7])
        cy, sy = math.cos(yaw), math.sin(yaw)
        lin_h = np.array([cy * lin_world[0] + sy * lin_world[1], -sy * lin_world[0] + cy * lin_world[1], lin_world[2]])

        foot_z_rel, foot_flat = np.empty(NUM_FEET), np.empty(NUM_FEET)
        foot_vxy_h, foot_xy_rel = np.empty(4), np.empty(4)
        for fi in range(NUM_FEET):
            gid = int(self.foot_geoms[fi])
            rz = d.geom_xmat[gid, 6:9]
            foot_z_rel[fi] = d.geom_xpos[gid, 2] - float(np.abs(rz) @ self.foot_sizes[fi]) - tz
            foot_flat[fi] = abs(float(rz[0]))
            dx, dy = float(d.geom_xpos[gid, 0]) - tx, float(d.geom_xpos[gid, 1]) - ty
            foot_xy_rel[2 * fi : 2 * fi + 2] = (cy * dx + sy * dy, -sy * dx + cy * dy)
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, int(self.foot_bodies[fi]), self._vel_buf, 0)
            vx_w, vy_w = float(self._vel_buf[3]), float(self._vel_buf[4])
            foot_vxy_h[2 * fi : 2 * fi + 2] = (cy * vx_w + sy * vy_w, -sy * vx_w + cy * vy_w)

        state = np.concatenate([
            g, ang_local, d.qpos[7:21] - self.home_qpos[7:21], d.qvel[6:20],
            lin_h, [yaw_rate], foot_z_rel, foot_flat, foot_vxy_h, foot_xy_rel, [tx, ty, tz, yaw],
        ]).astype(np.float32)
        return state, upright, tz - self._hmap_at(i, tx, ty)

    def reset_one(self, i: int, *, clean: bool = False):
        m, d, rng = self.models[i], self.datas[i], self.rngs[i]
        mujoco.mj_resetData(m, d)
        d.qpos[:21], d.qvel[:20] = self.home_qpos, 0.

        s = 0. if clean else self.reset_noise_scale
        if not clean and self.random_x_spawn_prob > 0. and rng.random() < self.random_x_spawn_prob:
            x0, y0, yaw0 = float(rng.uniform(0., 1.85)), float(rng.uniform(-0.22, 0.22)), float(rng.uniform(-0.18, 0.18))
            d.qpos[0], d.qpos[1] = x0, y0
            d.qpos[2] = self.home_qpos[2] + self._hmap_max_patch(i, x0, y0, r = 0.075) + 0.005
            d.qpos[3:7] = euler_to_quat(0., 0., yaw0)
        else:
            d.qpos[2] = self.home_qpos[2] + self._hmap_max_patch(i, 0., 0., r = 0.07)

        if s > 0.:
            d.qpos[2] += s * float(rng.uniform(0., 0.008))
            d.qpos[7:21] += s * rng.uniform(-0.06, 0.06, size = NUM_JOINTS)
            d.qvel[:20] = s * rng.uniform(-0.10, 0.10, size = 20)
            if self.random_x_spawn_prob == 0.:
                roll = s * float(rng.uniform(-0.05, 0.05))
                pitch = s * float(rng.uniform(-0.05, 0.05))
                yaw = s * float(rng.uniform(-0.12, 0.12))
                d.qpos[3:7] = euler_to_quat(roll, pitch, yaw)

        d.ctrl[:NUM_JOINTS] = np.clip(self.home_ctrl, self.jnt_lo, self.jnt_hi)
        mujoco.mj_forward(m, d)
        self.steps[i] = 0
        self.states[i], _, _ = self._extract_state(i)
        self.contacts[i], _ = self._contacts_and_body_hit(m, d)

    def reset_all(self, *, clean: bool = False):
        for i in range(self.num_envs):
            self.reset_one(i, clean = clean)

    def step(self, actions: np.ndarray, *, auto_reset: bool = True):
        a = np.clip(np.asarray(actions, dtype = np.float64), -1., 1.)
        next_states, next_contacts = np.empty_like(self.states), np.empty_like(self.contacts)
        terms, truncs = np.zeros(self.num_envs, dtype = bool), np.zeros(self.num_envs, dtype = bool)

        for i in range(self.num_envs):
            m, d = self.models[i], self.datas[i]
            d.ctrl[:NUM_JOINTS] = np.clip(self.home_ctrl + ACTION_SCALE * a[i], self.jnt_lo, self.jnt_hi)
            mujoco.mj_step(m, d, nstep = N_SUBSTEPS)
            self.steps[i] += 1

            if not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()):
                next_states[i], next_contacts[i], terms[i] = self.states[i], 0., True
            else:
                st, upright, trunk_h = self._extract_state(i)
                c, body_hit = self._contacts_and_body_hit(m, d)
                next_states[i], next_contacts[i] = st, c
                oob = (st[50] < HMAP_X_MIN + 0.15) or (st[50] > HMAP_X_MAX - 0.15) or (abs(st[51]) > HMAP_Y_MAX - 0.15)
                terms[i] = (upright < 0.48) or (trunk_h < 0.055) or body_hit
                truncs[i] = ((self.steps[i] >= self.horizon) or oob) and not terms[i]

            if auto_reset and (terms[i] or truncs[i]):
                self.reset_one(i)
            else:
                self.states[i], self.contacts[i] = next_states[i], next_contacts[i]

        return next_states, next_contacts, terms, truncs

# terrain-conditioned world model & critic

class TerrainWorldModel(Module):
    is_latent = has_gru = structured_input = has_discrete_actions = has_privileged_state = False
    dim_step_context = dim_explorative_latent = 0
    dim_action, num_discrete_actions, dim_sim_context = NUM_JOINTS, (), 1

    def __init__(self, terrain_bank: TerrainBank, *, dim_hiddens = (512, 512, 512), state_noise_scale = 0.01):
        super().__init__()
        self.terrain_bank = terrain_bank
        self.inner = WorldModel(
            dim_state = DIM_DYN, dim_action = NUM_JOINTS, dim_sim_context = 0, dim_step_context = DIM_WM_STEP_CTX,
            dim_hiddens = dim_hiddens, activation = SiLU(), normed_mlp = True,
            pred_residual_state = True, pred_terminal = False, pred_reward = False,
            num_contacts = NUM_FEET, contact_loss_weight = 0.15, rollout_loss_decay = 0.95,
            state_noise_scale = state_noise_scale, state_normalizer = True,
        )
        self.state_normalizer = self.inner.state_normalizer
        self.to_pose_corr = Linear(dim_hiddens[-1], 4)
        init.zeros_(self.to_pose_corr.weight)
        init.zeros_(self.to_pose_corr.bias)
        self.register_buffer('pose_loss_scales', as_tensor([0.02, 0.02, 0.015, 0.08], dtype = torch.float32), persistent = False)

    def _integrate_pose(self, pose: Tensor, dyn: Tensor, next_dyn: Tensor, embed: Tensor) -> Tensor:
        x, y, z, yaw = pose.unbind(dim = -1)
        vx, vy, vz, wz = (0.5 * (dyn[..., i] + next_dyn[..., i]) for i in range(34, 38))
        yaw_m = yaw + 0.5 * wz * STEP_DT
        cy, sy = torch.cos(yaw_m), torch.sin(yaw_m)
        corr = self.to_pose_corr(embed) * as_tensor([0.004, 0.004, 0.006, 0.02], device = pose.device, dtype = pose.dtype)
        return torch.stack((
            x + (cy * vx - sy * vy) * STEP_DT + corr[..., 0],
            y + (sy * vx + cy * vy) * STEP_DT + corr[..., 1],
            z + vz * STEP_DT + corr[..., 2],
            yaw + wz * STEP_DT + corr[..., 3],
        ), dim = -1)

    def forward(
        self,
        state: Tensor,
        action: Tensor,
        sim_context: Tensor | None = None,
        next_state: Tensor | None = None,
        next_terminal: Tensor | None = None,
        next_reward: Tensor | None = None,
        next_contacts: Tensor | None = None,
        *,
        reduce_loss: bool = True,
        update_normalizer: bool | None = None,
        **_,
    ):
        assert exists(sim_context), 'terrain_ids must be passed as sim_context'
        dyn, pose = state[..., :DIM_DYN], state[..., DIM_DYN : DIM_DYN + DIM_POSE]
        step_ctx = self.terrain_bank.query_wm_step_context(state, sim_context)

        if not exists(next_state) and not exists(next_contacts):
            pred = self.inner(dyn, action, step_context = step_ctx, update_normalizer = False)
            next_pose = self._integrate_pose(pose, dyn, pred.state, pred.embed)
            return TerrainPred(cat((pred.state, next_pose), dim = -1), pred.terminal, pred.reward, pred.contacts, pred.embed)

        next_dyn = next_state[..., :DIM_DYN] if exists(next_state) else None
        loss, pred, losses = self.inner(
            dyn, action, None, next_dyn, None, None, next_contacts,
            step_context = step_ctx, reduce_loss = False, update_normalizer = update_normalizer,
        )
        pred_pose = self._integrate_pose(pose, dyn, pred.state, pred.embed)
        if exists(next_state):
            tgt_pose = next_state[..., DIM_DYN : DIM_DYN + DIM_POSE]
            err_xyz = (pred_pose[..., :3] - tgt_pose[..., :3]) / self.pose_loss_scales[:3]
            dyaw = torch.atan2(torch.sin(pred_pose[..., 3] - tgt_pose[..., 3]), torch.cos(pred_pose[..., 3] - tgt_pose[..., 3]))
            loss = loss + 0.25 * cat((err_xyz, (dyaw / self.pose_loss_scales[3]).unsqueeze(-1)), dim = -1).square().mean(dim = -1)

        out = TerrainPred(cat((pred.state, pred_pose), dim = -1), pred.terminal, pred.reward, pred.contacts, pred.embed)
        return (loss.mean() if reduce_loss else loss), out, losses

    def rollout(
        self,
        state: Tensor,
        actions: Tensor,
        next_states: Tensor,
        sim_context: Tensor | None = None,
        next_terminals = None,
        next_rewards = None,
        next_contacts = None,
        *,
        update_normalizer = None,
        **_
    ):
        assert exists(sim_context), 'terrain_ids must be passed as sim_context'
        num_steps = actions.shape[1]
        if default(update_normalizer, self.training):
            self.inner.state_normalizer.update(cat((state[:, None, :DIM_DYN], next_states[..., :DIM_DYN]), dim = 1))
        else:
            self.inner.state_normalizer.init_stats(state[..., :DIM_DYN])

        raw_w = [self.inner.rollout_loss_decay ** t for t in range(num_steps)]
        step_weights = [w * num_steps / sum(raw_w) for w in raw_w]

        cur = state
        if self.training and self.inner.state_noise_scale > 0.:
            noise = torch.randn_like(cur[..., :DIM_DYN]) * (self.inner.state_normalizer.std.to(cur) * self.inner.state_noise_scale)
            cur = cat((cur[..., :DIM_DYN] + noise, cur[..., DIM_DYN:]), dim = -1)

        total_loss = state.new_zeros(state.shape[0])
        all_preds, all_losses = [], []
        for t, sw in enumerate(step_weights):
            nc = next_contacts[:, t] if exists(next_contacts) else None
            loss_t, pred_t, losses_t = self(
                cur,
                actions[:, t],
                sim_context,
                next_state = next_states[:, t],
                next_contacts = nc,
                reduce_loss = False,
                update_normalizer = False,
            )
            total_loss = total_loss + sw * loss_t
            all_preds.append(pred_t)
            all_losses.append(losses_t)
            cur = pred_t.state

        return total_loss.mean(), all_preds, all_losses

class TerrainCritic(Module):
    def __init__(self, terrain_bank: TerrainBank, state_normalizer: WelfordNormalizer, *, dim_hiddens = (256, 256)):
        super().__init__()
        self.terrain_bank = terrain_bank
        self.dim_hidden = dim_hiddens[-1]
        self.inner = Critic(
            dim_state = DIM_DYN, dim_goal = 0, dim_sim_context = DIM_WM_STEP_CTX + DIM_CMD,
            dim_hiddens = dim_hiddens, activation = SiLU(), normed_mlp = True, state_normalizer = state_normalizer,
        )

    def _unpack(self, state: Tensor, sim_context: Tensor) -> tuple[Tensor, Tensor]:
        step_ctx = self.terrain_bank.query_wm_step_context(state, sim_context)
        cmd = heading_cmd_from_pose(state[..., DIM_DYN : DIM_DYN + DIM_POSE])
        return state[..., :DIM_DYN], cat((step_ctx, cmd), dim = -1)

    def latent(self, state: Tensor, goal = None, sim_context = None, **kwargs) -> Tensor:
        dyn, ctx = self._unpack(state, sim_context)
        return self.inner.latent(dyn, goal = None, sim_context = ctx, **kwargs)

    def forward(self, state: Tensor, goal = None, sim_context = None, returns = None, mask = None, **kwargs):
        dyn, ctx = self._unpack(state, sim_context)
        return self.inner(dyn, goal = None, sim_context = ctx, returns = returns, mask = mask, update_normalizer = False, **kwargs)

# differentiable rugged-terrain reward & termination (zero gait priors)

def rugged_termination(next_states: Tensor, references: Tensor | None = None, *, terrain_bank: TerrainBank) -> Tensor:
    trunk_h = terrain_bank.query(next_states, references).trunk_h
    p_tilt = torch.sigmoid((0.56 - (-next_states[..., 2]).clamp(-1., 1.)) * 18.)
    p_low = torch.sigmoid((0.072 - trunk_h) * 80.)
    return (1. - (1. - p_tilt) * (1. - p_low)).clamp(0., 1.)

class RuggedMicroDuckReward(Module):
    def __init__(self, terrain_bank: TerrainBank, cmd_x: float = CMD_VX_DEFAULT):
        super().__init__()
        self.terrain_bank = terrain_bank
        self.cmd_x = float(cmd_x)
        self.register_buffer('leg_stds', as_tensor(POSE_STDS[LEG_MASK] * 1.8, dtype = torch.float32))
        self.register_buffer('leg_idx', as_tensor(np.flatnonzero(LEG_MASK), dtype = torch.long))
        self.register_buffer('head_idx', as_tensor(np.flatnonzero(~LEG_MASK), dtype = torch.long))

    def forward(self, next_states: Tensor, references = None, *, actions = None, past_actions = None, sim_context = None, **_) -> Tensor:
        tids = default(sim_context, references)
        q = self.terrain_bank.query(next_states, tids)

        ang, q_rel, dq = next_states[..., 3:6], next_states[..., 6:20], next_states[..., 20:34]
        vx, vy, vz, yaw_rate = next_states[..., 34], next_states[..., 35], next_states[..., 36], next_states[..., 37]
        foot_flat = next_states[..., 40:42].clamp(0., 1.)
        f_vxy = rearrange(next_states[..., 42:46], '... (f xy) -> ... f xy', f = 2)
        cmd_w = heading_cmd_from_pose(next_states[..., DIM_DYN : DIM_DYN + DIM_POSE]).squeeze(-1)
        upright = (-next_states[..., 2]).clamp(-1., 1.)

        stand = torch.sigmoid((upright - 0.80) * 15.) * torch.sigmoid((q.trunk_h - 0.088) * 60.)
        p_fall = rugged_termination(next_states, tids, terrain_bank = self.terrain_bank)

        v0 = math.exp(-(self.cmd_x ** 2) / 0.028)
        r_vel = stand * (
            5.5 * (torch.exp(-(vx - self.cmd_x).square() / 0.028) - v0)
            + 2.8 * torch.tanh(vx / 0.35)
        )
        r_alive = (
            0.85 * stand
            - 5. * (1. - upright).square()
            - 35. * F.relu(0.104 - q.trunk_h).square()
            - 15. * F.relu(q.trunk_h - 0.150).square()
            - 4.2 * p_fall
        )
        r_stab = (
            -2.4 * (yaw_rate - cmd_w).square()
            - 2. * vy.square()
            - 0.65 * vz.square()
            - 0.10 * ang.square().sum(dim = -1)
            - 0.12 * (q_rel.index_select(-1, self.leg_idx) / self.leg_stds).square().mean(dim = -1)
            - 0.85 * (q_rel.index_select(-1, self.head_idx) / 0.25).square().mean(dim = -1)
        )

        # lookahead step-over clearance: lifts swing foot above BOTH underfoot & upcoming riser terrain
        clear_under = (q.foot_clear / 0.030).clamp(0., 1.)
        clear_step = (torch.minimum(q.foot_clear, q.foot_ahead) / 0.030).clamp(0., 1.)
        single = clear_step * (1. - clear_under.flip(-1))
        sustained = rearrange(F.avg_pool1d(rearrange(single, 'b t f -> b f t'), 7, stride = 1, padding = 3), 'b f t -> b t f')
        lr_mean = clear_step.mean(dim = 1, keepdim = True)
        fwd_gate = 0.25 + 0.75 * torch.sigmoid((vx - 0.025) * 20.)
        r_stride = stand * fwd_gate * (
            5.5 * sustained.sum(dim = -1)
            + 4.2 * lr_mean.min(dim = -1).values
            - 3. * (lr_mean[..., 0] - lr_mean[..., 1]).square()
        )

        swing_fwd = torch.sigmoid((f_vxy[..., 0] - 0.05) * 22.) * torch.sigmoid((q.foot_clear - 0.002) * 300.)
        r_riser = -2.2 * (swing_fwd * (F.relu(0.010 - q.foot_ahead) / 0.025).square()).sum(dim = -1)
        r_feet = (
            -3.2 * (1. - foot_flat).square().sum(dim = -1)
            - 3. * clear_under[..., 0] * clear_under[..., 1]
            - 0.7 * ((1. - clear_under) * f_vxy.square().sum(dim = -1)).sum(dim = -1)
            + r_riser
        )

        r_smooth = -0.020 * dq.square().mean(dim = -1)
        if exists(actions):
            pad_prev = past_actions[:, -2:] if (exists(past_actions) and past_actions.shape[1] >= 2) else actions[:, :1].expand(-1, 2, -1)
            a_seq = cat((pad_prev, actions), dim = 1)
            da = a_seq[:, 2:] - a_seq[:, 1:-1]
            d2a = a_seq[:, 2:] - 2. * a_seq[:, 1:-1] + a_seq[:, :-2]
            r_smooth = r_smooth - 2.6 * da.square().mean(dim = -1) - 1.6 * d2a.square().mean(dim = -1) - 0.025 * actions.square().mean(dim = -1)

        return (r_vel + r_alive + r_stab + r_stride + r_feet + r_smooth) * 0.25

# stereo perception, heightmap reconstruction loss (LoNG L_rec) & unified actor

def long_heightmap_loss(
    pred_seq: Tensor,
    gt_seq: Tensor,
    *,
    edge_boost: float = 2.0,
    grad_weight: float = 0.75,
    beta: float = 0.25,
) -> tuple[Tensor, dict[str, float]]:
    p = rearrange(pred_seq, '... (x y) -> ... x y', x = LIDAR_NX, y = LIDAR_NY)
    g = rearrange(gt_seq, '... (x y) -> ... x y', x = LIDAR_NX, y = LIDAR_NY)

    dx_g, dy_g = g[..., 1:, :] - g[..., :-1, :], g[..., :, 1:] - g[..., :, :-1]
    edge_x = torch.maximum(F.pad(dx_g.abs(), (0, 0, 1, 0)), F.pad(dx_g.abs(), (0, 0, 0, 1)))
    edge_y = torch.maximum(F.pad(dy_g.abs(), (1, 0, 0, 0)), F.pad(dy_g.abs(), (0, 1, 0, 0)))
    w_cell = 1. + edge_boost * (torch.maximum(edge_x, edge_y) / 0.30).clamp(0., 1.)

    loss_h = (w_cell * F.smooth_l1_loss(p, g, beta = beta, reduction = 'none')).mean()
    loss_grad = (
        F.smooth_l1_loss(p[..., 1:, :] - p[..., :-1, :], dx_g, beta = beta)
        + F.smooth_l1_loss(p[..., :, 1:] - p[..., :, :-1], dy_g, beta = beta)
    )
    total = loss_h + grad_weight * loss_grad

    with torch.no_grad():
        err = (p[..., -1, :, :] - g[..., -1, :, :]) if p.ndim == 4 else (p - g)
        stats = dict(
            loss = float(total.detach().item()),
            mae_mm = float((err.abs().mean() * HEIGHT_SCALE * 1000.).item()),
            rms = float(err.square().mean().sqrt().item()),
        )
    return total, stats

def sample_correlated_lidar_noise(batch_size: int, sigma: float, device: torch.device) -> Tensor:
    if sigma <= 1e-6:
        return torch.zeros((batch_size, DIM_LIDAR), device = device)
    raw = torch.randn((batch_size, 1, LIDAR_NX, LIDAR_NY), device = device)
    smooth = F.avg_pool2d(raw, kernel_size = 3, stride = 1, padding = 1)
    smooth = smooth / smooth.std(dim = (2, 3), keepdim = True).clamp_min(0.25)
    return rearrange(smooth, 'b 1 x y -> b (x y)') * sigma

def augment_stereo(
    vis: Tensor,
    *,
    noise_std: float = 0.025,
    brightness_jitter: float = 0.10,
    color_jitter: float = 0.07,
) -> Tensor:
    v = vis.float() * (1. / 255.) if vis.dtype == torch.uint8 else vis.float()
    if brightness_jitter > 0.:
        shape = (v.shape[0], 1, 1, 1, 1, 1)
        scale = 1. + torch.empty(shape, device = v.device).uniform_(-brightness_jitter, brightness_jitter)
        shift = torch.empty(shape, device = v.device).uniform_(-0.5 * brightness_jitter, 0.5 * brightness_jitter)
        v = v * scale + shift
    if color_jitter > 0.:
        c_gain = 1. + torch.empty((v.shape[0], 1, 1, STEREO_C, 1, 1), device = v.device).uniform_(-color_jitter, color_jitter)
        v = v * c_gain
    if noise_std > 0.:
        v = v + torch.randn_like(v) * noise_std
    return v.clamp_(0., 1.)

class LidarEncoder(Module):
    def __init__(self, lidar_window: int = 2, dim_embed: int = 128):
        super().__init__()
        self.lidar_window = lidar_window
        self.net = NormedMLP(lidar_window * DIM_LIDAR, 128, dim_embed, activation = SiLU(), activate_last = True)
        self.norm = RMSNorm(dim_embed)

    def forward(self, lidar_seq: Tensor) -> Tensor:
        return self.norm(self.net(rearrange(lidar_seq[:, -self.lidar_window:], 'b w d -> b (w d)')))

class StereoVisionEncoder(Module):
    def __init__(
        self,
        vis_window: int = 2,
        img_h: int = STEREO_H,
        img_w: int = STEREO_W,
        max_disp: int = STEREO_MAX_DISP,
        stem_dim: int = 24,
        simba_dim: int = 64,
        simba_depth: int = 2,
        dim_out: int = 160,
    ):
        super().__init__()
        self.max_disp = max_disp
        self.eye_stem = Sequential(
            Conv2d(vis_window * STEREO_C, stem_dim, kernel_size = 3, padding = 1),
            GroupNorm(4, stem_dim),
            SiLU(),
            Conv2d(stem_dim, stem_dim, kernel_size = 3, padding = 1),
            GroupNorm(4, stem_dim),
            SiLU(),
        )
        self.match_proj = Conv2d(stem_dim, stem_dim, kernel_size = 1)
        self.vision_simba = VisionSimba(
            dim = simba_dim,
            channels = 2 * stem_dim + max_disp,
            dim_out = dim_out,
            depth = simba_depth,
            expansion_factor = 2.0,
            dim_proj = 24,
            image_size = (img_h, img_w),
            downsample_factor = 4,
            coord_conv = True,
        )
        self.out_norm = RMSNorm(dim_out)

    def forward(self, stereo_w: Tensor) -> Tensor:
        v = stereo_w.float() * (2. / 255.) - 1. if stereo_w.dtype == torch.uint8 else stereo_w.float() * 2. - 1.
        f_l = self.eye_stem(rearrange(v[:, :, 0], 'b t c h w -> b (t c) h w'))
        f_r = self.eye_stem(rearrange(v[:, :, 1], 'b t c h w -> b (t c) h w'))

        # horizontal epipolar correlation volume across disparities d = 0..max_disp-1 (u_R = u_L - d)
        m_l, m_r = F.normalize(self.match_proj(f_l), dim = 1), F.normalize(self.match_proj(f_r), dim = 1)
        m_r_pad = F.pad(m_r, (self.max_disp - 1, 0, 0, 0), mode = 'replicate')
        w = m_l.shape[-1]
        cost_vol = cat([
            (m_l * m_r_pad[:, :, :, (self.max_disp - 1 - d) : (self.max_disp - 1 - d + w)]).sum(dim = 1, keepdim = True)
            for d in range(self.max_disp)
        ], dim = 1)
        return self.out_norm(self.vision_simba(cat((f_l, f_r, cost_vol), dim = 1)))

class MicroDuckActor(Module):
    def __init__(
        self,
        *,
        perception: Literal['stereo', 'lidar', 'blind'] = 'stereo',
        obs_window: int = 6,
        action_window: int = 3,
        lidar_window: int = 2,
        vis_window: int = 2,
        dim_hidden: int = 256,
        depth: int = 3,
        dim_lidar_embed: int = 128,
        vision_dim_out: int = 160,
    ):
        super().__init__()
        assert perception in ('stereo', 'lidar', 'blind')
        self.perception = perception
        self.has_perception = perception != 'lidar'
        self.use_vision = perception == 'stereo'
        self.obs_window = obs_window
        self.action_window = action_window
        self.lidar_window = lidar_window
        self.vis_window = vis_window
        self.dim_obs_step = DIM_ACTOR_OBS
        self.dim_act_flat = action_window * NUM_JOINTS
        self.dim_hidden = dim_hidden
        self.depth = depth
        self.dim_action = NUM_JOINTS

        self.obs_history = HistoryWindow(obs_window, DIM_ACTOR_OBS, pad_mode = 'replicate')
        self.proprio_history = HistoryWindow(obs_window, DIM_PROPRIO, pad_mode = 'replicate')
        self.action_history = HistoryWindow(action_window, NUM_JOINTS, lag = 1, pad_mode = 'zero')
        self.register_buffer('proprio_inv', as_tensor(1. / PROPRIO_SCALE, dtype = torch.float32), persistent = False)

        # perception branch (maps 2-eye stereo RGB + proprio, or proprio alone, to stationary 9x5 heightmap)
        self.vision_encoder = StereoVisionEncoder(vis_window = vis_window, dim_out = vision_dim_out) if self.use_vision else None
        dim_perc_in = (vision_dim_out if self.use_vision else 0) + obs_window * DIM_PROPRIO
        self.heightmap_head = NormedMLP(dim_perc_in, 256, 256, lidar_window * DIM_LIDAR, activation = SiLU()) if self.has_perception else None

        # control branch (shared across stereo, lidar, and blind modes)
        self.lidar_enc = LidarEncoder(lidar_window = lidar_window, dim_embed = dim_lidar_embed)
        dim_in = obs_window * DIM_PROPRIO + self.dim_act_flat + DIM_CMD + dim_lidar_embed
        self.net = NormedMLP(dim_in, *([dim_hidden] * depth), NUM_JOINTS, activation = SiLU())
        init.orthogonal_(self.net.layers[-1][0].weight, gain = 0.01)
        init.zeros_(self.net.layers[-1][0].bias)

    def perception_parameters(self):
        params = list(self.heightmap_head.parameters()) if exists(self.heightmap_head) else []
        return list(self.vision_encoder.parameters()) + params if exists(self.vision_encoder) else params

    def policy_parameters(self):
        return list(self.lidar_enc.parameters()) + list(self.net.parameters())

    def _norm_proprio(self, proprio_w: Tensor) -> Tensor:
        return rearrange((proprio_w * self.proprio_inv).clamp(-10., 10.), 'b w d -> b (w d)')

    def predict_heightmap(self, stereo_w: Tensor | None, proprio_w: Tensor) -> Tensor:
        assert exists(self.heightmap_head), '`predict_heightmap` requires `perception` in ("stereo", "blind")'
        prop_flat = self._norm_proprio(proprio_w)
        inp = cat((self.vision_encoder(stereo_w), prop_flat), dim = -1) if self.use_vision else prop_flat
        return rearrange(4. * torch.tanh(self.heightmap_head(inp) / 4.), 'b (w d) -> b w d', w = self.lidar_window, d = DIM_LIDAR)

    def _control_hidden(self, prop_flat: Tensor, act_flat: Tensor, cmd: Tensor, lidar_seq: Tensor) -> Tensor:
        h = cat((prop_flat, act_flat, cmd, self.lidar_enc(lidar_seq)), dim = -1)
        for layer in self.net.layers[:-1]:
            h = layer(h)
        return h

    def _encode_flat(self, x: Tensor | tuple[Tensor, ...]) -> tuple[tuple[int, ...], Tensor]:
        x = cat(x, dim = -1) if isinstance(x, (list, tuple)) else x
        lead, x = x.shape[:-1], x.reshape(-1, x.shape[-1])
        obs_tot = self.obs_window * self.dim_obs_step
        obs_w = rearrange(x[:, :obs_tot], 'b (w d) -> b w d', w = self.obs_window, d = self.dim_obs_step)
        act_f = x[:, obs_tot : obs_tot + self.dim_act_flat]
        if act_f.shape[-1] < self.dim_act_flat:
            act_f = pad_right_at_dim(act_f, self.dim_act_flat - act_f.shape[-1], dim = -1)

        prop_flat = self._norm_proprio(obs_w[:, :, :DIM_PROPRIO])
        cmd = obs_w[:, -1, DIM_PROPRIO : DIM_PROPRIO + DIM_CMD]
        lid_seq = obs_w[:, :, DIM_PROPRIO + DIM_CMD:]
        return lead, self._control_hidden(prop_flat, act_f, cmd, lid_seq)

    def latent(self, x: Tensor | tuple[Tensor, ...]) -> Tensor:
        lead, h = self._encode_flat(x)
        return h.reshape(*lead, self.dim_hidden)

    def forward(self, x: Tensor | tuple[Tensor, ...] | dict[str, Tensor], *, return_aux: bool = False):
        if isinstance(x, dict):
            prop_w = x['proprio']
            h_seq = x['lidar'] if exists(x.get('lidar')) else self.predict_heightmap(x.get('vision'), prop_w)
            h = self._control_hidden(self._norm_proprio(prop_w), rearrange(x['past_act'], 'b w d -> b (w d)'), x['cmd'], h_seq)
            action = self.net.layers[-1](h).tanh()
            return (action, h_seq[:, -1]) if return_aux else action

        lead, h = self._encode_flat(x)
        return self.net.layers[-1](h).tanh().reshape(*lead, NUM_JOINTS)

class RuggedPolicyRunner:
    def __init__(
        self,
        actor: MicroDuckActor,
        batch_size: int,
        device: torch.device,
        *,
        noise: float = 0.,
        p_gt: float = 0.,
        gt_noise_sigma: float = 0.16,
    ):
        self.actor = actor
        self.batch_size = batch_size
        self.device = device
        self.noise = noise
        self.p_gt = p_gt
        self.gt_noise_sigma = gt_noise_sigma

        self.proprio_cache = self.lidar_cache = self.vis_buf = None
        self.lidar_history = HistoryWindow(actor.lidar_window, DIM_LIDAR, pad_mode = 'replicate')
        self.action_cache = actor.action_history.init_cache(batch_size, device = device)
        self.vis_valid = torch.zeros(batch_size, dtype = torch.bool, device = device)
        self.ar_noise = torch.zeros((batch_size, NUM_JOINTS), device = device)
        self.env_use_gt = torch.zeros(batch_size, dtype = torch.bool, device = device)
        self.env_bias = torch.zeros((batch_size, DIM_LIDAR), device = device)
        self.resample_modes()

    def resample_modes(self):
        self.env_use_gt = torch.rand(self.batch_size, device = self.device) < self.p_gt
        self.env_bias = sample_correlated_lidar_noise(self.batch_size, 0.70 * self.gt_noise_sigma, self.device)

    def _push_vision(self, stereo_u8: np.ndarray) -> Tensor:
        v = as_tensor(stereo_u8, dtype = torch.uint8, device = self.device)
        w = self.actor.vis_window
        if not exists(self.vis_buf):
            self.vis_buf = repeat(v, 'b v c h w -> b t v c h w', t = w).contiguous()
            self.vis_valid.fill_(True)
            return self.vis_buf
        self.vis_buf = cat((self.vis_buf[:, 1:], v.unsqueeze(1)), dim = 1) if w > 1 else v.unsqueeze(1)
        inv = ~self.vis_valid
        if inv.any():
            self.vis_buf[inv] = repeat(v[inv], 'b v c h w -> b t v c h w', t = w)
            self.vis_valid[inv] = True
        return self.vis_buf

    def __call__(
        self,
        state: Tensor,
        lidar_gt: Tensor | None = None,
        stereo_u8: np.ndarray | None = None,
        *,
        random: bool = False,
        use_gt: bool = False,
        return_aux: bool = False,
    ):
        pose = state[..., DIM_DYN : DIM_DYN + DIM_POSE]
        cmd = heading_cmd_from_pose(pose)
        prop_w, self.proprio_cache = self.actor.proprio_history.step(state[..., :DIM_PROPRIO], self.proprio_cache)
        lid_w, self.lidar_cache = self.lidar_history.step(lidar_gt, self.lidar_cache) if exists(lidar_gt) else (None, self.lidar_cache)
        past_act = self.actor.action_history.read(self.action_cache)
        vis_w = self._push_vision(stereo_u8) if (self.actor.use_vision and exists(stereo_u8)) else None

        if random or self.noise > 0.:
            rho = 0.90 if random else 0.85
            self.ar_noise = rho * self.ar_noise + math.sqrt(1. - rho * rho) * torch.randn_like(self.ar_noise)

        if random:
            action, aux = (self.ar_noise * 0.50).clamp(-1., 1.), None
        else:
            if not self.actor.has_perception or use_gt:
                h_seq = lid_w
            elif self.p_gt <= 0. or not self.env_use_gt.any():
                h_seq = self.actor.predict_heightmap(vis_w, prop_w)
            else:
                noisy_gt = add_lidar_noise(lid_w, self.env_bias, 0.40 * self.gt_noise_sigma)
                h_seq = noisy_gt if self.env_use_gt.all() else torch.where(
                    self.env_use_gt[:, None, None], noisy_gt, self.actor.predict_heightmap(vis_w, prop_w)
                )

            action = self.actor(dict(proprio = prop_w, past_act = past_act, cmd = cmd, lidar = h_seq))
            aux = h_seq[:, -1] if (return_aux and self.actor.has_perception and not use_gt) else None
            if self.noise > 0.:
                action = (action + self.ar_noise * self.noise).clamp(-1., 1.)

        self.action_cache = self.actor.action_history.push(action, self.action_cache)
        return (action, aux) if return_aux else action

    def reset(self, done: Tensor):
        self.proprio_cache = self.actor.proprio_history.reset(self.proprio_cache, done)
        self.lidar_cache = self.lidar_history.reset(self.lidar_cache, done)
        self.action_cache = self.actor.action_history.reset(self.action_cache, done)
        self.vis_valid[done] = False
        self.ar_noise[done] = 0.
        if done.any() and self.actor.has_perception:
            n_done = int(done.sum().item())
            self.env_use_gt[done] = torch.rand(n_done, device = self.device) < self.p_gt
            self.env_bias[done] = sample_correlated_lidar_noise(n_done, 0.70 * self.gt_noise_sigma, self.device)

# evaluation, rendering & plots

def default_eval_specs(level: float = 1.0, base_seed: int = 77_000) -> list[tuple[str, float, int]]:
    return [(kind, level, base_seed + ki * 100 + r) for ki, kind in enumerate(TERRAIN_KINDS) for r in range(2)]

def default_train_specs(num_envs: int = 16, level: float = 1.0, base_seed: int = 1000) -> list[tuple[str, float, int]]:
    return [
        (
            TERRAIN_KINDS[i % len(TERRAIN_KINDS)],
            level * (0.45 if i < 2 else (0.75 if i < 6 else 1.0)),
            base_seed + i * 17,
        )
        for i in range(num_envs)
    ]

def compose_eval_frame(
    main_rgb: np.ndarray,
    stereo_lr: np.ndarray | None,
    lidar_vec: np.ndarray,
    label: str,
    x: float,
    z: float,
    t_sec: float,
    *,
    map_label: str = 'LIDAR MAP',
    blind: bool = False
) -> np.ndarray:
    h, w = main_rgb.shape[:2]
    panel_w = 176
    cell_h = h // 3
    canvas = Image.new('RGB', (w + panel_w, h), (18, 22, 28))
    canvas.paste(Image.fromarray(main_rgb), (0, 0))
    if exists(stereo_lr) and not blind:
        canvas.paste(Image.fromarray(stereo_lr[0].transpose(1, 2, 0)).resize((panel_w, cell_h), Image.NEAREST), (w, 0))
        canvas.paste(Image.fromarray(stereo_lr[1].transpose(1, 2, 0)).resize((panel_w, cell_h), Image.NEAREST), (w, cell_h))
    lid_norm = np.clip((np.flipud(lidar_vec.reshape(LIDAR_NX, LIDAR_NY)) * HEIGHT_SCALE + 0.01) / 0.045, 0., 1.)
    lid_rgb = (plt.cm.viridis(lid_norm)[..., :3] * 255.).astype(np.uint8)
    canvas.paste(Image.fromarray(lid_rgb).resize((panel_w, h - 2 * cell_h), Image.NEAREST), (w, 2 * cell_h))

    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, w, 26], fill = (15, 20, 28))
    draw.text((8, 6), f'{label} | x={x:+.2f}m | z={z*100:.1f}cm | t={t_sec:.1f}s', fill = (235, 245, 255))
    eye_col = (140, 145, 155) if blind else (100, 240, 255)
    draw.text((w + 6, 4), 'NO VISION (BLIND)' if blind else 'LEFT EYE', fill = eye_col)
    draw.text((w + 6, cell_h + 4), 'PROPRIO ONLY' if blind else 'RIGHT EYE', fill = eye_col)
    draw.text((w + 6, 2 * cell_h + 4), map_label, fill = (255, 225, 110))
    return np.asarray(canvas)

def save_video_bundle(frames: list[np.ndarray], path: Path, *, num_strip: int = 6, max_webp_w: int = 800, webp_stride: int = 3):
    if not frames:
        return
    path.parent.mkdir(parents = True, exist_ok = True)
    imageio.mimsave(path, frames, fps = CONTROL_HZ)

    h, w = frames[0].shape[:2]
    scale = min(1., max_webp_w / float(w))
    size = (int(round(w * scale)), int(round(h * scale)))
    webp_frames = [
        Image.fromarray(f).resize(size, Image.BILINEAR) if scale < 1. else Image.fromarray(f)
        for f in frames[::webp_stride]
    ]
    webp_frames[0].save(
        path.with_suffix('.webp'),
        save_all = True,
        append_images = webp_frames[1:],
        duration = int(round(1000 * webp_stride / CONTROL_HZ)),
        loop = 0,
        quality = 75,
        method = 0,
    )

    idx = np.linspace(0, len(frames) - 1, min(num_strip, len(frames)), dtype = int)
    imageio.imwrite(path.with_name(f'filmstrip_{path.stem}.png'), np.concatenate([frames[j] for j in idx], axis = 1))

def stitch_grid_video(video_paths: list[Path], out_path: Path, *, cols: int = 2):
    clips = [imageio.mimread(p, memtest = False) for p in video_paths]
    n_frames = max(len(c) for c in clips)
    h, w = clips[0][0].shape[:2]
    rows = math.ceil(len(clips) / cols)
    frames = []
    for fi in range(n_frames):
        grid = np.zeros((rows * h, cols * w, 3), dtype = np.uint8)
        for idx, clip in enumerate(clips):
            r, c = divmod(idx, cols)
            grid[r * h : (r + 1) * h, c * w : (c + 1) * w] = clip[min(fi, len(clip) - 1)]
        frames.append(grid)
    save_video_bundle(frames, out_path, num_strip = 5)

@torch.no_grad()
def evaluate_policy(
    policy_kind: str,
    model_obj: Module,
    device: torch.device,
    *,
    eval_specs: list[tuple[str, float, int]] | None = None,
    horizon: int = 400,
    use_gt_diag: bool = False,
    render_path: Path | None = None,
    render_env_idx: int = 8,
    render_title: str = '',
    return_per_env: bool = False,
) -> dict:
    specs = default(eval_specs, default_eval_specs(1.0))
    n = len(specs)
    envs = MicroDuckRuggedEnvs(specs, horizon = horizon, seed = 99_000, reset_noise_scale = 0., random_x_spawn_prob = 0., device = device)
    envs.reset_all(clean = True)
    reward_fn = RuggedMicroDuckReward(envs.terrain_bank).to(device)
    tids_t = as_tensor(envs.terrain_ids, device = device)

    should_render = exists(render_path)
    r_idx = min(render_env_idx, n - 1)

    use_stereo = (policy_kind != 'flat_skill' and not use_gt_diag and getattr(model_obj, 'use_vision', False))
    stereo_rig = StereoEyesRig(envs.models) if (use_stereo or should_render) else None

    if policy_kind == 'flat_skill':
        runner, obs_cache, act_cache = None, None, model_obj.action_history.init_cache(n, device = device)
    else:
        runner = RuggedPolicyRunner(model_obj, n, device)

    alive = np.ones(n, dtype = bool)
    surv, x_end, z_max = np.zeros(n, dtype = np.int64), np.zeros(n), np.zeros(n)
    strikes, air_run, peak_clr = np.zeros((n, NUM_FEET), dtype = np.int64), np.zeros((n, NUM_FEET), dtype = np.int64), np.zeros((n, NUM_FEET))
    prev_c = envs.contacts > 0.5
    swing_ms, clear_mm, flats, da_sq = [], [], [], []
    lidar_all_mm, lidar_ahead_mm, lidar_under_mm = [], [], []
    eval_ns, eval_act, eval_alive, frames = [], [], [], []
    prev_act = None

    renderer = mujoco.Renderer(envs.models[r_idx], height = 352, width = 544) if should_render else None
    cam = mujoco.MjvCamera() if should_render else None
    if exists(cam):
        cam.type, cam.distance, cam.azimuth, cam.elevation = mujoco.mjtCamera.mjCAMERA_FREE, 0.95, 142, -18

    with temp_eval(model_obj):
        for step_i in range(horizon):
            if not alive.any():
                break
            step_alive = alive.copy()
            st_t = as_tensor(envs.states, device = device)
            pose_t = st_t[:, DIM_DYN : DIM_DYN + DIM_POSE]
            cmd_t = heading_cmd_from_pose(pose_t)
            lidar_gt = envs.terrain_bank.query_lidar(pose_t, tids_t)
            stereo_u8 = stereo_rig.render_uint8(envs.datas) if (use_stereo or should_render) else None
            pred_lidar = None

            if exists(runner):
                act_t, pred_lidar = runner(st_t, lidar_gt, stereo_u8 if use_stereo else None, use_gt = use_gt_diag, return_aux = True)
            else:
                cmd4 = torch.zeros((n, 4), device = device)
                cmd4[:, 0], cmd4[:, 2] = 0.85, (cmd_t[:, 0] / 0.90).clamp(-1., 1.)
                obs_w, obs_cache = model_obj.obs_history.step(cat((st_t[:, :DIM_PROPRIO], cmd4), dim = -1), obs_cache)
                pa = model_obj.action_history.read(act_cache)
                act_t = model_obj((rearrange(obs_w, 'b w d -> b (w d)'), rearrange(pa, 'b w d -> b (w d)')))
                act_cache = model_obj.action_history.push(act_t, act_cache)
                act_t = (act_t / ACTION_SCALE).clamp(-1., 1.)

            actions = act_t.cpu().numpy()

            if exists(pred_lidar):
                err_grid = ((pred_lidar - lidar_gt).abs() * HEIGHT_SCALE * 1000.).reshape(n, LIDAR_NX, LIDAR_NY).cpu().numpy()[step_alive]
                lidar_all_mm.append(float(err_grid.mean()))
                lidar_under_mm.append(float(err_grid[:, :4, :].mean()))
                lidar_ahead_mm.append(float(err_grid[:, 4:, :].mean()))

            if exists(prev_act):
                da_sq.append(float(np.mean((actions[step_alive] - prev_act[step_alive]) ** 2)))
            prev_act = actions.copy()

            next_st, next_c, term, trunc = envs.step(actions, auto_reset = False)
            eval_ns.append(next_st.copy())
            eval_act.append(actions.copy())
            eval_alive.append(step_alive)
            f_clr_np = envs.terrain_bank.query(as_tensor(next_st, device = device), tids_t).foot_clear.cpu().numpy()

            if should_render and alive[r_idx]:
                d_r = envs.datas[r_idx]
                cam.lookat[:] = [float(d_r.qpos[0]) + 0.15, float(d_r.qpos[1]), float(d_r.xpos[TRUNK_BODY, 2])]
                renderer.update_scene(d_r, camera = cam)
                if policy_kind == 'stereo' and use_stereo and exists(pred_lidar):
                    lid_r = pred_lidar[r_idx].cpu().numpy()
                    map_label = 'STEREO 3D MAP'
                else:
                    lid_r = lidar_gt[r_idx].cpu().numpy()
                    map_label = 'LIDAR MAP (GT)' if policy_kind != 'lidar' else 'LIDAR MAP'
                frames.append(compose_eval_frame(
                    renderer.render().copy(),
                    stereo_u8[r_idx] if exists(stereo_u8) else None,
                    lid_r,
                    render_title or f'{policy_kind.upper()} ({specs[r_idx][0]})',
                    float(d_r.qpos[0]), float(d_r.xpos[TRUNK_BODY, 2]), step_i * STEP_DT,
                    map_label = map_label,
                    blind = (policy_kind == 'flat_skill') or (policy_kind == 'stereo' and not use_stereo),
                ))

            for i in np.flatnonzero(step_alive):
                c = next_c[i] > 0.5
                flats.append(float(next_st[i, 40:42].mean()))
                for fi in range(NUM_FEET):
                    if not c[fi]:
                        air_run[i, fi] += 1
                        peak_clr[i, fi] = max(peak_clr[i, fi], float(f_clr_np[i, fi]))
                    elif air_run[i, fi] > 0:
                        swing_ms.append(air_run[i, fi] * STEP_DT * 1000.)
                        clear_mm.append(peak_clr[i, fi] * 1000.)
                        air_run[i, fi], peak_clr[i, fi] = 0, 0.
                strikes[i] += (~prev_c[i]) & c
                prev_c[i] = c
                x_end[i] = float(envs.datas[i].qpos[0])
                z_max[i] = max(z_max[i], float(envs._hmap_at(i, x_end[i], float(envs.datas[i].qpos[1]))))
                surv[i] += 1
                if term[i] or trunc[i]:
                    alive[i] = False

    ev_return = 0.
    if eval_ns:
        step_rews = reward_fn(
            as_tensor(np.stack(eval_ns, axis = 1), dtype = torch.float32, device = device),
            references = tids_t,
            actions = as_tensor(np.stack(eval_act, axis = 1), dtype = torch.float32, device = device),
            sim_context = tids_t,
        )
        ev_return = float((step_rews * as_tensor(np.stack(eval_alive, axis = 1), dtype = torch.float32, device = device)).sum(dim = 1).mean().item())

    if exists(renderer):
        renderer.close()
        save_video_bundle(frames, render_path)

    by_kind = {
        kind: dict(x = round(float(x_end[idxs].mean()), 3), surv = round(float((surv[idxs] / horizon).mean()), 3), max_h_cm = round(float(z_max[idxs].mean() * 100.), 2))
        for kind in TERRAIN_KINDS if (idxs := [i for i, sp in enumerate(specs) if sp[0] == kind])
    }
    res = dict(
        ev_return = round(ev_return, 2),
        ev_x = round(float(x_end.mean()), 3),
        ev_speed = round(float(x_end.mean() / max(1e-6, surv.mean() * STEP_DT)), 3),
        ev_survival = round(float((surv / horizon).mean()), 3),
        ev_max_h_cm = round(float(z_max.mean() * 100.), 2),
        ev_steps = round(float(strikes.sum(axis = 1).mean()), 1),
        ev_swing_ms = round(float(np.mean(swing_ms)), 1) if swing_ms else 0.,
        ev_clear_mm = round(float(np.mean(clear_mm)), 1) if clear_mm else 0.,
        ev_flat = round(float(np.mean(flats)), 3) if flats else 0.,
        ev_da_rms = round(float(math.sqrt(np.mean(da_sq))), 3) if da_sq else 0.,
        by_kind = by_kind,
    )
    if lidar_all_mm:
        res['ev_lidar_mae_mm'] = round(float(np.mean(lidar_all_mm)), 2)
        res['ev_lidar_ahead_mm'] = round(float(np.mean(lidar_ahead_mm)), 2)
        res['ev_lidar_under_mm'] = round(float(np.mean(lidar_under_mm)), 2)
    if return_per_env:
        res['per_env'] = [dict(spec = specs[i], surv = float(surv[i] / horizon), x = float(x_end[i]), max_h_cm = float(z_max[i] * 100.)) for i in range(n)]
    return res

def format_eval(ev: dict) -> str:
    bk = ' '.join(f'{k[:2]}:{v["x"]:+.2f}m({v["surv"]*100:.0f}%)' for k, v in ev.get('by_kind', {}).items())
    extra = f' | lid_e {ev["ev_lidar_mae_mm"]:.1f}mm' if 'ev_lidar_mae_mm' in ev else ''
    return f'ret {ev["ev_return"]:6.1f} | x {ev["ev_x"]:+.2f}m | v {ev["ev_speed"]:.3f} | surv {ev["ev_survival"]*100:4.0f}% | clr {ev["ev_clear_mm"]:4.1f}mm | h_max {ev["ev_max_h_cm"]:4.1f}cm{extra} | [{bk}]'

def save_training_plot(history: list[dict], out_path: Path, title: str):
    if len(history) < 2:
        return
    xs = [h['env_steps'] / 1000. for h in history]
    fig, axes = plt.subplots(2, 3, figsize = (14.5, 7.6), dpi = 150)

    axes[0, 0].plot(xs, [h['ev_return'] for h in history], '-o', ms = 3, color = '#1f77b4', label = 'Actor')
    if 'gt_diag_return' in history[-1]:
        axes[0, 0].plot(xs, [h.get('gt_diag_return', float('nan')) for h in history], '--', lw = 1.3, alpha = 0.7, color = '#9467bd', label = 'GT-LiDAR diag')
        axes[0, 0].legend(fontsize = 7.5)
    axes[0, 0].set(title = 'Held-Out Rugged Return', xlabel = 'Env steps (k)', ylabel = 'Return')

    axes[0, 1].plot(xs, [h['ev_x'] for h in history], '-o', ms = 3, color = '#2a9d8f', label = 'Mean x')
    for kind, col in zip(TERRAIN_KINDS, ('#e76f51', '#f4a261', '#457b9d', '#9b5de5', '#264653')):
        axes[0, 1].plot(xs, [h['by_kind'][kind]['x'] for h in history], '--', lw = 1.2, alpha = 0.8, color = col, label = kind)
    axes[0, 1].set(title = 'Forward Distance Across Rugged Archetypes', xlabel = 'Env steps (k)', ylabel = 'Meters (8s)')
    axes[0, 1].legend(fontsize = 7)

    axes[0, 2].plot(xs, [h['ev_survival'] * 100. for h in history], '-o', ms = 3, color = '#2a9d8f', label = 'Survival %')
    axes[0, 2].plot(xs, [h['ev_flat'] * 100. for h in history], '--s', ms = 2.5, color = '#264653', label = 'Sole Flat %')
    axes[0, 2].set(title = 'Survival & Sole Flatness', xlabel = 'Env steps (k)', ylabel = '%', ylim = (-5, 105))
    axes[0, 2].legend(fontsize = 7.5)

    axes[1, 0].plot(xs, [h['ev_clear_mm'] for h in history], '-o', ms = 3, color = '#e76f51', label = 'Foot Clearance (mm)')
    axes[1, 0].plot(xs, [h['ev_max_h_cm'] * 10. for h in history], '--s', ms = 2.5, color = '#457b9d', label = 'Max Terrain Climbed (mm)')
    axes[1, 0].set(title = 'Clearance & Elevation Climbed', xlabel = 'Env steps (k)', ylabel = 'mm')
    axes[1, 0].legend(fontsize = 7.5)

    if 'ev_lidar_mae_mm' in history[-1]:
        axes[1, 1].plot(xs, [h.get('ev_lidar_mae_mm', float('nan')) for h in history], '-o', ms = 3, color = '#2ca02c', label = 'Eval MAE (all)')
        if 'ev_lidar_ahead_mm' in history[-1]:
            axes[1, 1].plot(xs, [h.get('ev_lidar_ahead_mm', float('nan')) for h in history], '--', lw = 1.2, color = '#ff7f0e', label = 'Ahead (x>=10cm)')
            axes[1, 1].plot(xs, [h.get('ev_lidar_under_mm', float('nan')) for h in history], ':', lw = 1.2, color = '#1f77b4', label = 'Underfoot')
        axes[1, 1].set(title = 'Heightmap Reconstruction Error (L_rec)', xlabel = 'Env steps (k)', ylabel = 'MAE (mm)')
    else:
        axes[1, 1].plot(xs, [h['wm_loss'] for h in history], '-o', ms = 3, color = '#1f77b4', label = 'WM rollout loss')
        axes[1, 1].set(title = 'Terrain WorldModel Loss', xlabel = 'Env steps (k)', ylabel = 'Loss')
    axes[1, 1].legend(fontsize = 7.5)

    axes[1, 2].plot(xs, [h.get('level', 1.) * 100. for h in history], '-o', ms = 3, color = '#9b5de5', label = 'Difficulty %')
    if 'p_gt' in history[-1]:
        axes[1, 2].plot(xs, [h.get('p_gt', 0.) * 100. for h in history], ':', lw = 1.5, color = '#e76f51', label = 'Sensing p_gt %')
    if any('contact_foot_acc' in h for h in history):
        axes[1, 2].plot(xs, [h.get('contact_foot_acc', float('nan')) * 100. for h in history], '--s', ms = 2.5, color = '#2a9d8f', label = 'Contact Aux Acc %')
    axes[1, 2].set(title = 'Curriculum & Contact Aux Acc', xlabel = 'Env steps (k)', ylabel = '%', ylim = (-5, 105))
    axes[1, 2].legend(fontsize = 7.5)

    for ax in axes.flat:
        ax.grid(alpha = 0.3)
    fig.suptitle(title, fontsize = 12, fontweight = 'bold')
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches = 'tight')
    plt.close(fig)

# single-stage training (asymmetric stereo/blind when vision/blind enabled, or ground-truth LiDAR)

def train(
    use_vision: bool = True,
    blind: bool = False,
    out_dir: str = './results_microduck_rugged',
    seed: int = 42,
    num_iterations: int = 480,
    num_envs: int = 16,
    horizon: int = 400,
    wm_horizon: int = 12,
    imag_horizon: int = 20,
    batch_size: int = 256,
    vis_batch_size: int = 128,
    warmup_steps: int = 300,
    warmup_wm_updates: int = 240,
    warmup_vis_updates: int = 150,
    collect_steps: int = 32,
    wm_updates: int = 10,
    policy_updates: int = 4,
    critic_updates: int = 4,
    vis_updates: int = 4,
    obs_window: int = 6,
    action_window: int = 3,
    lidar_window: int = 2,
    vis_window: int = 2,
    wm_weight_decay: float = 1e-2,
    actor_lr: float = 3e-4,
    vis_lr: float = 5e-4,
    rec_joint_weight: float = 2.0,
    bptt_vis_grad_scale: float = 0.25,
    min_noise_sigma: float = 0.16,
    gt_start: float = 0.80,
    gt_anneal_iters: int = 110,
    risk_aversion: float = 0.5,
    curriculum_ramp_iters: int = 90,
    curriculum_refresh_every: int = 20,
    refresh_at_max_mult: int = 1,
    random_x_spawn_prob: float = 0.65,
    use_contact_aux: bool = True,
    contact_aux_weight: float = 0.45,
    contact_num_bins: int = 4,
    contact_bin_width: int = 5,
    contact_first_contact: bool = True,
    contact_competitive: bool = False,
    contact_onset_only: bool = False,
    contact_aux_updates: int = 4,
    eval_every: int = 15,
    resume_from: str | None = None,
    save_video: bool = True,
    device: str | None = None,
):
    dev = select_device(device)
    torch.manual_seed(seed)
    np.random.seed(seed)
    out_path = Path(out_dir)
    out_path.mkdir(parents = True, exist_ok = True)

    mode = 'blind' if blind else ('stereo' if use_vision else 'lidar')
    init_level = 1.0 if exists(resume_from) else (0.30 if curriculum_ramp_iters > 0 else 1.0)

    train_envs = MicroDuckRuggedEnvs(
        default_train_specs(num_envs, init_level, seed * 100),
        horizon = horizon,
        seed = seed,
        random_x_spawn_prob = random_x_spawn_prob,
        device = dev,
    )
    eval_specs = default_eval_specs(1.0)

    actor = MicroDuckActor(
        perception = mode,
        obs_window = obs_window,
        action_window = action_window,
        lidar_window = lidar_window,
        vis_window = vis_window,
    ).to(dev)
    asymmetric, use_stereo = actor.has_perception, actor.use_vision
    stereo_rig = StereoEyesRig(train_envs.models) if use_stereo else None

    ema_actor = EMA(actor, beta = 0.98, include_online_model = False, update_after_step = 0, update_every = 1).to(dev)
    world_model = TerrainWorldModel(train_envs.terrain_bank).to(dev)
    critic = TerrainCritic(train_envs.terrain_bank, world_model.state_normalizer).to(dev)
    reward_fn = RuggedMicroDuckReward(train_envs.terrain_bank).to(dev)

    # asymmetric WM-BPTT bridge: step 0 uses predicted h_hat (with grads); steps 1..H-1 use GT + correlated stereo noise
    imag_ctx = dict(step = 0, h0 = None, bias = None, step_sigma = 0.06)

    def state_to_obs(s: Tensor, sim_ctx: Tensor | None) -> Tensor:
        pose = s[..., DIM_DYN : DIM_DYN + DIM_POSE]
        cmd = heading_cmd_from_pose(pose)
        step = imag_ctx['step']
        imag_ctx['step'] = step + 1
        if asymmetric and step == 0 and exists(imag_ctx['h0']) and s.ndim == 2:
            h = imag_ctx['h0']
        else:
            h = train_envs.terrain_bank.query_lidar(pose, sim_ctx)
            if asymmetric and exists(imag_ctx['bias']) and s.ndim == 2:
                h = add_lidar_noise(h, imag_ctx['bias'], imag_ctx['step_sigma'])
        return cat((s[..., :DIM_PROPRIO], cmd, h), dim = -1)

    supermimic = SuperMimic(
        actor = actor,
        world_model = world_model,
        critic = critic,
        use_ema_critic = True,
        critic_ema_decay = 0.99,
        critic_ema_kwargs = dict(ignore_startswith_names = {'terrain_bank', 'inner.state_normalizer'}),
        state_to_obs = state_to_obs,
        obs_history = actor.obs_history,
        action_history = actor.action_history,
        obs_normalizer = None,
        reward_fn = reward_fn,
        termination_fn = lambda ns, refs = None: rugged_termination(ns, refs, terrain_bank = train_envs.terrain_bank),
        discount_factor = 0.99,
        observation_noise_scale = 0.015,
        use_median_grad_clip = False,
        risk_aversion = risk_aversion,
    ).to(dev)
    supermimic.ema_critic.ema_model.terrain_bank = train_envs.terrain_bank
    supermimic.ema_critic.ema_model.inner.state_normalizer = world_model.state_normalizer

    history, total_steps, best_score = [], 0, -float('inf')
    ema_h_rms = 0.16

    if exists(resume_from):
        ck = torch.load(resume_from, map_location = dev, weights_only = False)
        actor.load_state_dict(ck['actor'])
        ema_actor.ema_model.load_state_dict(ck['actor'])
        if 'world_model' in ck:
            wm_sd = {k: v for k, v in ck['world_model'].items() if not k.startswith('terrain_bank.')}
            world_model.load_state_dict(wm_sd, strict = False)
        if 'critic' in ck:
            cr_sd = {k: v for k, v in ck['critic'].items() if not k.startswith('terrain_bank.')}
            critic.load_state_dict(cr_sd, strict = False)
            supermimic.sync_ema_critic()
        if 'history' in ck:
            history = list(ck['history'])
            total_steps = int(history[-1]['env_steps']) if history else 0
        print(f'[SuperMimic Rugged {mode}] resumed from {resume_from} (env_steps={total_steps})', flush = True)

    buf_fields = dict(
        state = ('float', DIM_STATE),
        action = ('float', NUM_JOINTS),
        next_state = ('float', DIM_STATE),
        contacts = ('float', NUM_FEET),
        terminal = 'float',
        sim_context = ('float', 1),
        is_real = ('bool', (), False),
    )
    if asymmetric:
        buf_fields['lidar'] = ('float', DIM_LIDAR)
    if use_stereo:
        buf_fields['vision'] = ('uint8', (2, STEREO_C, STEREO_H, STEREO_W))

    buffer = StreamReplayBuffer(num_streams = num_envs, capacity = 160_000 if use_stereo else 220_000, fields = buf_fields)
    real_only = dict(is_real = True)
    recent_mix = [(0.55, dict(max_age = 45_000)), (0.45, dict())]
    wm_fit_kwargs = dict(
        batch_size = batch_size,
        horizon = wm_horizon,
        fields = ('state', 'action', 'next_state', 'contacts', 'sim_context'),
        sample_kwargs = dict(mixture = recent_mix),
    )

    wm_trainer = WorldModelTrainer(
        world_model,
        lr = 5e-4,
        weight_decay = wm_weight_decay,
        lr_end = 5e-5,
        total_steps = warmup_wm_updates + max(1, num_iterations) * wm_updates,
    )

    policy_params = actor.policy_parameters()
    policy_opt = AdamW(policy_params, lr = actor_lr, betas = (0.9, 0.95), weight_decay = 1e-5)
    policy_sched = CosineAnnealingLR(policy_opt, T_max = max(1, num_iterations * policy_updates), eta_min = actor_lr * 0.1)

    perc_params = actor.perception_parameters()
    total_vis_steps = warmup_vis_updates + max(1, num_iterations) * (policy_updates + vis_updates)
    vis_opt = AdamW(perc_params, lr = vis_lr, weight_decay = 1e-4) if asymmetric else None
    vis_sched = CosineAnnealingLR(vis_opt, T_max = max(1, total_vis_steps), eta_min = vis_lr * 0.1) if asymmetric else None

    critic_opt = AdamW(critic.parameters(), lr = 3e-4, weight_decay = 1e-5)
    runner = RuggedPolicyRunner(actor, num_envs, dev, noise = 0.18)
    seed_horizon = max(obs_window, action_window + 1, vis_window if use_stereo else 1, lidar_window)

    contact_head = contact_opt = contact_stats = None
    if use_contact_aux:
        contact_head = AnticipatoryContactHead.from_supermimic(
            supermimic,
            NUM_FEET,
            num_bins = contact_num_bins,
            bin_width = contact_bin_width,
            first_contact = contact_first_contact,
            competitive = contact_competitive,
            onset_only = contact_onset_only,
            num_feet = NUM_FEET,
        ).to(dev)
        contact_opt = AdamW(contact_head.parameters(), lr = 3e-4, weight_decay = 0.)

    t0 = time.perf_counter()
    ckpt_path = out_path / f'actor_{mode}_best.pt'
    last_path = out_path / f'actor_{mode}_last.pt'

    def cur_noise_sigma() -> float:
        return max(min_noise_sigma, min(0.26, 0.95 * ema_h_rms))

    def collect(n_steps: int, *, random: bool = False, noise: float = 0.16, p_gt: float = 0.):
        nonlocal total_steps
        runner.noise, runner.p_gt, runner.gt_noise_sigma = noise, p_gt, cur_noise_sigma()
        tids_t = as_tensor(train_envs.terrain_ids, device = dev)
        with temp_eval(actor), torch.no_grad():
            for _ in range(n_steps):
                cur_s = train_envs.states.copy()
                st_t = as_tensor(cur_s, device = dev)
                lidar_t = train_envs.terrain_bank.query_lidar(st_t[:, DIM_DYN : DIM_DYN + DIM_POSE], tids_t)
                lidar_np = lidar_t.cpu().numpy() if asymmetric else None
                stereo_u8 = stereo_rig.render_uint8(train_envs.datas) if use_stereo else None
                act_np = runner(st_t, lidar_t, stereo_u8, random = random).cpu().numpy()
                next_s, next_c, term, trunc = train_envs.step(act_np, auto_reset = True)
                done = term | trunc
                for i in range(num_envs):
                    step_kw = dict(
                        state = cur_s[i],
                        action = act_np[i],
                        next_state = next_s[i],
                        contacts = next_c[i],
                        terminal = float(term[i]),
                        sim_context = train_envs.terrain_ids[i],
                        is_real = True,
                        **({'lidar': lidar_np[i]} if asymmetric else {}),
                        **({'vision': stereo_u8[i]} if use_stereo else {}),
                    )
                    buffer.store_step(i, **step_kw)
                    if done[i]:
                        buffer.end_episode(i)
                total_steps += num_envs
                if done.any():
                    runner.reset(as_tensor(done, device = dev))

    def step_perception(n_updates: int) -> dict[str, float]:
        nonlocal ema_h_rms
        last_info = dict(loss = 0., mae_mm = 0., rms = ema_h_rms)
        if not asymmetric or n_updates <= 0:
            return last_info
        actor.train()
        fields = ('state', 'lidar') + (('vision',) if use_stereo else ())
        for _ in range(n_updates):
            try:
                vb = buffer.sample(
                    vis_batch_size,
                    horizon = seed_horizon,
                    filter_fields = real_only,
                    window_filter_mode = 'all',
                    to_named_tuple = fields,
                    device = dev,
                    mixture = recent_mix,
                )
            except ValueError:
                break
            prop_w = vb.state[:, -obs_window:, :DIM_PROPRIO]
            vis_w = augment_stereo(vb.vision[:, -vis_window:]) if use_stereo else None
            loss_rec, last_info = long_heightmap_loss(actor.predict_heightmap(vis_w, prop_w), vb.lidar[:, -lidar_window:])
            ema_h_rms = 0.95 * ema_h_rms + 0.05 * last_info['rms']

            vis_opt.zero_grad(set_to_none = True)
            loss_rec.backward()
            clip_grad_norm_(perc_params, 1.)
            vis_opt.step()
            if vis_sched.last_epoch < total_vis_steps:
                vis_sched.step()
            ema_actor.update()
        return last_info

    def step_contact_aux():
        if not exists(contact_head):
            return None
        t0_idx = seed_horizon - 1
        seq_len = t0_idx + contact_head.horizon
        last_st = None
        for mod in (actor, critic, contact_head):
            mod.train()

        sigma = cur_noise_sigma()
        fields = ('state', 'action', 'contacts', 'sim_context') + (('lidar',) if asymmetric else ())
        for _ in range(contact_aux_updates):
            try:
                sb = buffer.sample(
                    batch_size,
                    horizon = seq_len,
                    filter_fields = real_only,
                    window_filter_mode = 'all',
                    to_named_tuple = fields,
                    device = dev,
                    mixture = recent_mix,
                )
            except ValueError:
                return last_st

            if asymmetric:
                s_win = sb.state[:, :t0_idx + 1]
                bias = sample_correlated_lidar_noise(s_win.shape[0], 0.65 * sigma, dev)
                lid_noisy = add_lidar_noise(sb.lidar[:, :t0_idx + 1], bias, 0.35 * sigma)
                cmd_win = heading_cmd_from_pose(s_win[..., DIM_DYN : DIM_DYN + DIM_POSE])
                obs_w = cat((s_win[..., :DIM_PROPRIO], cmd_win, lid_noisy), dim = -1)[:, -obs_window:]
                past_act = sb.action[:, t0_idx - action_window : t0_idx]
                actor_lat = actor.latent((rearrange(obs_w, 'b w d -> b (w d)'), rearrange(past_act, 'b w d -> b (w d)')))
                critic_lat = critic.latent(s_win[:, -1], None, sb.sim_context[:, t0_idx])
                cur_c = sb.contacts[:, t0_idx - 1] if (contact_head.first_contact and contact_head.onset_only and t0_idx > 0) else None
                targets, mask = contact_head.targets(sb.contacts[:, t0_idx : t0_idx + contact_head.horizon], current_contacts = cur_c)
                a_loss, last_st = contact_head(actor_lat, sb.action[:, t0_idx], targets = targets, mask = mask, return_stats = True)
                c_loss = contact_head(critic_lat, targets = targets, mask = mask, critic = True)
            else:
                a_loss, c_loss, last_st = contact_head.actor_critic_losses(
                    supermimic, sb.state, sb.action, sb.contacts, sim_context = sb.sim_context[:, 0], t0 = t0_idx,
                )

            for opt in (policy_opt, critic_opt, contact_opt):
                opt.zero_grad(set_to_none = True)
            (contact_aux_weight * (a_loss + c_loss)).backward()
            for params in (policy_params, critic.parameters(), contact_head.parameters()):
                clip_grad_norm_(params, 0.5)
            for opt in (policy_opt, critic_opt, contact_opt):
                opt.step()
                opt.zero_grad(set_to_none = True)

        return last_st

    def save_ckpt(path: Path, eval_actor: Module, extra: dict = dict()):
        torch.save(
            dict(
                mode = mode,
                actor = eval_actor.state_dict(),
                critic = critic.state_dict(),
                world_model = world_model.state_dict(),
                config = dict(
                    perception = mode,
                    obs_window = obs_window,
                    action_window = action_window,
                    lidar_window = lidar_window,
                    vis_window = vis_window,
                ),
                history = history,
                **extra,
            ),
            path,
        )

    plot_title = {
        'stereo': 'Asymmetric SuperMimic Rugged MicroDuck — Single-Stage Stereo RGB (LoNG L_rec)',
        'blind': 'Asymmetric SuperMimic Rugged MicroDuck — Single-Stage Blind (Proprio Only)',
        'lidar': 'SuperMimic Rugged MicroDuck — Ground-Truth Local LiDAR Actor & Critic',
    }[mode]

    def eval_and_log(it: int, cur_level: float, p_gt: float, wm_loss: float, rec_info: dict[str, float]):
        nonlocal best_score
        ev = evaluate_policy('stereo' if asymmetric else 'lidar', ema_actor.ema_model, dev, eval_specs = eval_specs, horizon = horizon)
        ev_gt = evaluate_policy('stereo', ema_actor.ema_model, dev, eval_specs = eval_specs, horizon = horizon, use_gt_diag = True) if asymmetric else None
        elapsed = time.perf_counter() - t0
        c_extra = dict(contact_foot_acc = round(contact_stats.foot_acc, 4), contact_loss = round(contact_stats.loss, 4)) if exists(contact_stats) else dict()
        c_str = f'c_acc {contact_stats.foot_acc*100:4.1f}% | ' if exists(contact_stats) else ''
        asym_extra = dict(
            p_gt = round(p_gt, 2),
            rec_loss = round(rec_info['loss'], 5),
            train_mae_mm = round(rec_info['mae_mm'], 2),
            gt_diag_return = ev_gt['ev_return'],
            gt_diag_x = ev_gt['ev_x'],
            gt_diag_surv = ev_gt['ev_survival'],
        ) if asymmetric else dict()
        history.append(dict(mode = mode, iter = it, env_steps = total_steps, elapsed_s = round(elapsed, 1), level = round(cur_level, 2), wm_loss = round(wm_loss, 5), **c_extra, **asym_extra, **ev))
        asym_str = f' | pgt {p_gt:.2f} | rec {rec_info["mae_mm"]:4.1f}mm' if asymmetric else ''
        gt_str = f' | [GTdiag ret {ev_gt["ev_return"]:5.1f} x {ev_gt["ev_x"]:+.2f} surv {ev_gt["ev_survival"]*100:3.0f}%]' if exists(ev_gt) else ''
        print(f'[SuperMimic Rugged {mode}] it {it:3d}/{num_iterations} (lvl {cur_level:.2f}{asym_str}) | steps {total_steps:6d} | wm {wm_loss:.4f} | {c_str}{format_eval(ev)}{gt_str} | {elapsed:5.1f}s', flush = True)
        if rugged_score(ev) > best_score:
            best_score = rugged_score(ev)
            save_ckpt(ckpt_path, ema_actor.ema_model, extra = dict(best = ev))
        save_ckpt(last_path, ema_actor.ema_model)
        save_training_plot(history, out_path / f'convergence_{mode}.png', title = plot_title)
        (out_path / f'metrics_{mode}.json').write_text(json.dumps(dict(mode = mode, history = history, total_s = round(elapsed, 1)), indent = 2))

    p_gt_init = 0. if (not asymmetric or exists(resume_from) or gt_anneal_iters <= 0) else gt_start
    print(
        f'[SuperMimic Rugged {mode}] {"Asymmetric single-stage" if asymmetric else "Ground-truth actor & critic"} '
        f'(envs={num_envs}, iters={num_iterations}, imag_H={imag_horizon}, contact_aux={use_contact_aux}'
        f'{f"(fc={contact_first_contact},comp={contact_competitive},onset={contact_onset_only},{contact_num_bins}x{contact_bin_width})" if use_contact_aux else ""}, '
        f'{f"p_gt={p_gt_init:.2f}->0/{gt_anneal_iters}, " if asymmetric else ""}dev={dev})',
        flush = True,
    )
    runner.p_gt = p_gt_init
    runner.resample_modes()
    collect(warmup_steps, random = not exists(resume_from), noise = 0.10 if exists(resume_from) else 0.18, p_gt = p_gt_init)
    wm_loss = wm_trainer.fit(buffer, warmup_wm_updates // (2 if exists(resume_from) else 1), **wm_fit_kwargs)
    rec_info = step_perception(warmup_vis_updates // (2 if exists(resume_from) else 1))
    eval_and_log(0, init_level, p_gt_init, wm_loss, rec_info)

    cur_level, terrain_gen = init_level, 1
    for it in range(1, num_iterations + 1):
        frac = (it - 1) / max(1, num_iterations - 1)
        p_gt = 0. if (not asymmetric or exists(resume_from) or gt_anneal_iters <= 0) else max(0., gt_start * (1. - (it - 1) / float(gt_anneal_iters)))

        last_surv = history[-1]['ev_survival'] if history else 0.
        if exists(resume_from) or curriculum_ramp_iters <= 0:
            target_level = 1.0
        else:
            sched = min(1.0, init_level + (1.0 - init_level) * (it / curriculum_ramp_iters))
            gate_surv = max(last_surv, history[-1].get('gt_diag_surv', 0.)) if (asymmetric and p_gt > 0. and history) else last_surv
            target_level = sched if (gate_surv >= 0.30 or it >= curriculum_ramp_iters) else min(cur_level + 0.10, max(0.35, sched * 0.6))

        refresh_mult = max(1, refresh_at_max_mult) if asymmetric else 3
        if it % curriculum_refresh_every == 0 and (target_level > cur_level + 0.04 or it % (curriculum_refresh_every * refresh_mult) == 0):
            cur_level, terrain_gen = target_level, terrain_gen + 1
            for i, (kind, lvl, ts) in enumerate(default_train_specs(num_envs, cur_level, seed * 100 + terrain_gen * 1000)):
                train_envs.rebuild_env_terrain(i, kind, lvl, ts)
                buffer.end_episode(i)
            if exists(stereo_rig):
                stereo_rig.sync_models(train_envs.models)
            train_envs.reset_all()
            runner.p_gt = p_gt
            runner.reset(torch.ones(num_envs, dtype = torch.bool, device = dev))
            collect(48, noise = max(0.05, (0.10 if exists(resume_from) else 0.16) * (1. - 0.6 * frac)), p_gt = p_gt)
            wm_loss = wm_trainer.fit(buffer, wm_updates * 2, **wm_fit_kwargs)
            rec_info = step_perception(vis_updates * 2)

        start_noise = 0.10 if exists(resume_from) else 0.18
        collect(collect_steps, noise = start_noise + (0.03 - start_noise) * frac, p_gt = p_gt)
        wm_loss = wm_trainer.fit(buffer, wm_updates, **wm_fit_kwargs)
        rec_info = step_perception(vis_updates)

        actor.train()
        critic.train()
        cur_risk = cosine_decay(risk_aversion, 0., frac) if risk_aversion != 0. else 0.
        sigma = cur_noise_sigma()
        seed_fields = ('state', 'action', 'sim_context') + (('lidar',) if asymmetric else ()) + (('vision',) if use_stereo else ())

        for _ in range(policy_updates):
            sb = buffer.sample(
                batch_size,
                horizon = seed_horizon,
                filter_fields = real_only,
                window_filter_mode = 'all',
                max_age = max(16_000, curriculum_refresh_every * collect_steps * num_envs),
                fallback_on_empty = True,
                to_named_tuple = seed_fields,
                device = dev,
            )
            s0, tids0 = sb.state[:, -1], sb.sim_context[:, -1]
            past_act = sb.action[:, -(action_window + 1) : -1]

            loss_rec_joint = None
            if asymmetric:
                prop_w = sb.state[:, -obs_window:, :DIM_PROPRIO]
                vis_w = augment_stereo(sb.vision[:, -vis_window:]) if use_stereo else None
                gt_seq = sb.lidar[:, -lidar_window:]
                h_hat_seq = actor.predict_heightmap(vis_w, prop_w)
                loss_rec_joint, rec_info = long_heightmap_loss(h_hat_seq, gt_seq)
                ema_h_rms = 0.96 * ema_h_rms + 0.04 * rec_info['rms']

                h_hat_bptt = scale_grad(h_hat_seq, bptt_vis_grad_scale)
                bias = sample_correlated_lidar_noise(batch_size, 0.70 * sigma, dev)
                if p_gt > 0.:
                    use_gt_mask = torch.rand((batch_size, 1, 1), device = dev) < p_gt
                    h0_seq = torch.where(use_gt_mask, add_lidar_noise(gt_seq, bias, 0.35 * sigma), h_hat_bptt)
                else:
                    h0_seq = h_hat_bptt

                s_past = sb.state[:, :-1]
                cmd_past = heading_cmd_from_pose(s_past[..., DIM_DYN : DIM_DYN + DIM_POSE])
                lid_past = cat((add_lidar_noise(sb.lidar[:, :-2], bias, 0.35 * sigma), h0_seq[:, 0:1]), dim = 1)
                past_obs = cat((s_past[..., :DIM_PROPRIO], cmd_past, lid_past), dim = -1)

                imag_ctx.update(step = 0, h0 = h0_seq[:, 1], bias = bias, step_sigma = 0.45 * sigma)
            else:
                past_obs = state_to_obs(sb.state[:, :-1], tids0)

            rollout = supermimic(
                s0,
                sim_context = tids0,
                references = tids0,
                past_obs = past_obs,
                past_actions = past_act,
                num_rollout_timesteps = imag_horizon,
            )
            imag_ctx.update(h0 = None, bias = None)

            with torch.no_grad(), frozen(supermimic.target_critic, eval = True):
                v0 = supermimic.target_critic(s0, None, tids0)

            actor_loss = supermimic.actor_loss(
                rollout.rewards,
                pred_terminal = rollout.terminals,
                final_state = rollout.states[:, -1],
                sim_context = tids0,
                baseline_value = v0,
                risk_aversion = cur_risk,
            )
            if asymmetric:
                actor_loss = actor_loss + rec_joint_weight * loss_rec_joint

            policy_opt.zero_grad(set_to_none = True)
            if exists(vis_opt):
                vis_opt.zero_grad(set_to_none = True)
            actor_loss.backward()
            clip_grad_norm_(policy_params, 1.)
            clip_grad_value_(policy_params, 0.1)
            policy_opt.step()
            policy_sched.step()
            if exists(vis_opt):
                clip_grad_norm_(perc_params, 1.)
                vis_opt.step()
                if vis_sched.last_epoch < total_vis_steps:
                    vis_sched.step()
            ema_actor.update()

            for c_i in range(critic_updates):
                if c_i % 2 == 0:
                    c_loss = supermimic.critic_loss(
                        rollout.states,
                        rollout.rewards,
                        pred_terminal = rollout.terminals,
                        sim_context = tids0,
                        lam = 0.95,
                    )
                else:
                    rb = buffer.sample(
                        batch_size,
                        horizon = 24,
                        max_age = 24_000,
                        fallback_on_empty = True,
                        to_named_tuple = ('state', 'action', 'next_state', 'terminal', 'sim_context'),
                        device = dev,
                    )
                    r_tids = rb.sim_context[:, 0]
                    with torch.no_grad():
                        r_rews = reward_fn(rb.next_state, references = r_tids, actions = rb.action, sim_context = r_tids)
                    c_loss = supermimic.critic_loss(
                        cat((rb.state, rb.next_state[:, -1:]), dim = 1),
                        r_rews,
                        pred_terminal = rb.terminal,
                        sim_context = r_tids,
                        lam = 0.95,
                    )
                critic_opt.zero_grad(set_to_none = True)
                c_loss.backward()
                clip_grad_norm_(critic.parameters(), 1.)
                critic_opt.step()
                supermimic.update_ema()

        if use_contact_aux:
            contact_stats = step_contact_aux()
            ema_actor.update()
            supermimic.update_ema()

        if it % eval_every == 0 or it == num_iterations:
            eval_and_log(it, cur_level, p_gt, wm_loss, rec_info)

    actor.load_state_dict(torch.load(ckpt_path, map_location = dev, weights_only = False)['actor'])
    titles = dict(
        stereo = 'Stereo Actor (Asymmetric SuperMimic)',
        blind = 'Blind Actor (Proprio Only)',
        lidar = 'LiDAR Actor (Ground-Truth SuperMimic)',
    )
    final_ev = evaluate_policy(
        'stereo' if asymmetric else 'lidar',
        actor,
        dev,
        eval_specs = eval_specs,
        horizon = horizon,
        render_path = (out_path / f'microduck_rugged_{mode}.mp4') if save_video else None,
        render_title = titles[mode],
    )
    save_ckpt(ckpt_path, actor, extra = dict(best = final_ev))
    payload = dict(mode = mode, history = history, final = final_ev, total_s = round(time.perf_counter() - t0, 1))
    (out_path / f'metrics_{mode}.json').write_text(json.dumps(payload, indent = 2))
    print(f'[DONE {mode.upper()}] {format_eval(final_ev)} | total={payload["total_s"]:.1f}s', flush = True)
    return payload

# comparison & showcase rendering

def load_checkpoint_policy(path: Path | str, device: torch.device) -> tuple[str, Module, str, str]:
    ck = torch.load(path, map_location = device, weights_only = False)
    cfg = ck.get('config', {})
    perception = cfg.get('perception') or ck.get('mode')
    if not exists(perception):
        perception = ('stereo' if cfg.get('use_vision', 'vision_encoder.out_norm.weight' in ck['actor']) else 'blind') if ('heightmap_head.layers.0.0.weight' in ck['actor']) else 'lidar'

    pol = MicroDuckActor(
        perception = perception,
        obs_window = cfg.get('obs_window', 6),
        action_window = cfg.get('action_window', 3),
        lidar_window = cfg.get('lidar_window', 2),
        vis_window = cfg.get('vis_window', 2),
    ).to(device)
    pol.load_state_dict(ck['actor'])
    meta = dict(
        stereo = ('stereo', 'stereo_actor', 'Stereo Actor'),
        blind = ('stereo', 'blind_actor', 'Blind Actor'),
        lidar = ('lidar', 'lidar_actor', 'LiDAR Actor (GT)'),
    )[perception]
    return meta[0], pol, meta[1], meta[2]

def render_comparison(
    out_dir: str = './results_microduck_rugged',
    horizon: int = 400,
    render_env_idx: int = 9,
    device: str | None = None
):
    dev = select_device(device)
    out_path = Path(out_dir)
    eval_specs = default_eval_specs(1.0)
    summary, videos = {}, {}

    flat_skill_dir = Path(__file__).resolve().parent / 'skills' / 'gait'
    if flat_skill_dir.exists():
        flat_actor, _, _ = load_skill(flat_skill_dir, device = dev)
        videos['flat'] = out_path / 'compare_flat_gait.mp4'
        summary['flat_gait_zeroshot'] = evaluate_policy(
            'flat_skill',
            flat_actor,
            dev,
            eval_specs = eval_specs,
            horizon = horizon,
            render_path = videos['flat'],
            render_env_idx = render_env_idx,
            render_title = 'Flat-Ground Gait (Zero-Shot)',
        )
        print(f'[EVAL flat_gait]   {format_eval(summary["flat_gait_zeroshot"])}', flush = True)

    for tag, candidates, title in (
        ('lidar_actor', ('actor_lidar_best.pt', 'teacher_lidar_best.pt'), 'LiDAR Actor (Ground-Truth)'),
        ('stereo_actor', ('actor_stereo_best.pt',), 'Stereo Actor (Asymmetric 2-Eye RGB)'),
        ('blind_actor', ('actor_blind_best.pt',), 'Blind Actor (Proprio Only)'),
    ):
        c_path = next((out_path / name for name in candidates if (out_path / name).exists()), None)
        if exists(c_path):
            kind, pol, _, _ = load_checkpoint_policy(c_path, dev)
            videos[tag] = out_path / f'compare_{tag}.mp4'
            summary[tag] = evaluate_policy(
                kind,
                pol,
                dev,
                eval_specs = eval_specs,
                horizon = horizon,
                render_path = videos[tag],
                render_env_idx = render_env_idx,
                render_title = title,
            )
            print(f'[EVAL {tag:12s}] {format_eval(summary[tag])}', flush = True)

    order = [videos[k] for k in ('flat', 'blind_actor', 'lidar_actor', 'stereo_actor') if k in videos and videos[k].exists()]
    if len(order) >= 2:
        stitch_grid_video(order, out_path / 'microduck_rugged_comparison.mp4')
        print(f'[SAVED COMPARISON] {out_path / "microduck_rugged_comparison.mp4"}', flush = True)

    (out_path / 'comparison_summary.json').write_text(json.dumps(summary, indent = 2))
    return summary

def render_showcase(
    ckpt: str = './results_microduck_rugged/actor_stereo_best.pt',
    out_dir: str = './results_microduck_rugged/videos',
    horizon: int = 400,
    num_seeds: int = 4,
    grid_kinds: tuple[str, ...] | None = None,
    device: str | None = None
):
    dev = select_device(device)
    out = Path(out_dir)
    out.mkdir(parents = True, exist_ok = True)
    kind, pol, prefix, title_base = load_checkpoint_policy(ckpt, dev)

    cand_specs = [(name, 1.0, 77_000 + ki * 100 + r) for ki, name in enumerate(TERRAIN_KINDS) for r in range(num_seeds)]
    screened = evaluate_policy(kind, pol, dev, eval_specs = cand_specs, horizon = horizon, return_per_env = True)['per_env']

    best_by_kind = {}
    for name in TERRAIN_KINDS:
        cands = [(i, e) for i, e in enumerate(screened) if e['spec'][0] == name]
        best_i, best_e = max(cands, key = lambda item: (1 if item[1]['surv'] >= 0.999 else 0, item[1]['surv'], item[1]['x']))
        best_by_kind[name] = (best_i, best_e)

    chosen_grid = list(grid_kinds) if exists(grid_kinds) else [
        k for k in TERRAIN_KINDS
        if k in sorted(TERRAIN_KINDS, key = lambda t: (1 if best_by_kind[t][1]['surv'] >= 0.999 else 0, best_by_kind[t][1]['surv'], best_by_kind[t][1]['x']), reverse = True)[:4]
    ]

    rendered = {}
    for name in chosen_grid:
        best_i, best_e = best_by_kind[name]
        p = out / f'{prefix}_{name}.mp4'
        evaluate_policy(
            kind,
            pol,
            dev,
            eval_specs = cand_specs,
            horizon = horizon,
            render_path = p,
            render_env_idx = best_i,
            render_title = f'{title_base} - {name}',
        )
        rendered[name] = p
        print(f'Rendered {p.name} (seed {best_e["spec"][2]}): x={best_e["x"]:+.2f}m surv={best_e["surv"]*100:.0f}% max_h={best_e["max_h_cm"]:.1f}cm', flush = True)

    stitch_grid_video([rendered[k] for k in chosen_grid], out / f'{prefix}_4terrains.mp4')
    print(f'[SAVED SHOWCASE] {out / f"{prefix}_4terrains.mp4"} ({", ".join(chosen_grid)})', flush = True)

def run_all(out_dir: str = './results_microduck_rugged', seed: int = 42, device: str | None = None):
    train(use_vision = True, out_dir = out_dir, seed = seed, device = device)
    train(use_vision = False, out_dir = out_dir, seed = seed, device = device)
    train(blind = True, out_dir = out_dir, seed = seed, device = device)
    return render_comparison(out_dir = out_dir, device = device)

if __name__ == '__main__':
    fire.Fire(dict(
        train = train,
        render_comparison = render_comparison,
        render_showcase = render_showcase,
        run_all = run_all,
    ))
