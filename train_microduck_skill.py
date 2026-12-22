#!/usr/bin/env python3
# /// script
# requires-python = ">= 3.10"
# dependencies = [
#     "supermimic-pytorch>=0.4.0",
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
#     "numpy",
#     "pillow",
# ]
# [tool.uv.sources]
# supermimic-pytorch = { path = ".", editable = true }
# ///

"""
Unified MicroDuck skill & commander harness (gait, standup, dodge, spin, stereo soccer skills, or external Task -> commander).

  uv run train_microduck_skill.py train --task gait --algo supermimic
  uv run train_microduck_skill.py train --task backwalk --algo supermimic
  uv run train_microduck_skill.py train --task gait --bidirectional=True --algo supermimic
  uv run train_microduck_skill.py train --task standup --algo supermimic
  uv run train_microduck_skill.py train --task dodge --algo cotrain --warmstart_from ./skills/gait
  uv run train_microduck_skill.py train --task spin --algo supermimic
  uv run train_microduck_skill.py train --task chase_ball --algo ppo --warmstart_from ./skills/gait
  uv run train_microduck_skill.py train --task kick --algo ppo --warmstart_from ./skills/gait
  uv run train_microduck_skill.py train --task ./my_skill.py:MyTask --algo supermimic
  uv run train_microduck_skill.py train_commander --task gauntlet --skills gait,standup,dodge
  uv run train_microduck_skill.py merge --skills gait,standup,dodge --method ties
  uv run train_microduck_skill.py list_all
"""

from __future__ import annotations

import os
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')

from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, nullcontext
import copy
import importlib
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import fire
import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

import torch
import torch.nn.functional as F
from torch import Tensor, as_tensor, cat
from torch.distributions import Categorical, Normal
from torch.nn import Conv2d, Linear, Module, Parameter, RMSNorm, Sequential, SiLU
from torch.nn.utils import clip_grad_norm_, clip_grad_value_
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from einops import einsum, pack, rearrange, reduce, repeat, unpack
from ema_pytorch import EMA
from memmap_replay_buffer import StreamReplayBuffer
from torch_einops_utils import frozen, temp_eval
from x_mlps_pytorch.normed_mlp import MLP as NormedMLP

from supermimic_pytorch import (
    AnticipatoryContactHead,
    CommanderSpec,
    Critic,
    SkillActor,
    SkillBank,
    SkillCommander,
    SkillMacroWorldModel,
    SkillSpec,
    SuperMimic,
    WelfordNormalizer,
    WorldModel,
    WorldModelTrainer,
    ensure_base_init,
    list_skills,
    load_commander,
    load_skill,
    merge_skills,
    project_conflicting_grads,
    save_commander,
    save_skill
)

# constants

CONTROL_HZ = 50
N_SUBSTEPS = 5
PHYSICS_DT = 1. / (CONTROL_HZ * N_SUBSTEPS)
STEP_DT = PHYSICS_DT * N_SUBSTEPS

ACTION_SCALE = 1.
HEAD_LOOK_ACTION_SCALE = (0.35,) * 5 + (0.80, 1.00, 2.65, 0.40) + (0.35,) * 5
KP_MULT = 3.
KV = 0.1

NUM_JOINTS = 14
NUM_FEET = 2
TRUNK_BODY = 1
DIM_PROPRIO = 34
DIM_CMD = 4
DIM_CORE_STATE = 47

WORLD_UP = np.array([0., 0., 1.], dtype = np.float64)
HEAD_ROT_STAND = np.array([[0., 0., -1.], [0., 1., 0.], [1., 0., 0.]], dtype = np.float64)
MICRODUCK_PROPRIO_SCALE = (1.,) * 3 + (5.,) * 3 + (1.,) * NUM_JOINTS + (10.,) * NUM_JOINTS

TWO_FEET = (
    ('left_foot',  'ankle_left'),
    ('right_foot', 'ankle_right')
)
EIGHT_BODIES = TWO_FEET + (
    ('left_shin',  'leg'),
    ('right_shin', 'leg_2'),
    ('left_hip',   'hip_l'),
    ('right_hip',  'hip_l_2'),
    ('trunk',      'trunk_base'),
    ('head',       'jaw_soft')
)

LEG_IDX = (0, 1, 2, 3, 4, 9, 10, 11, 12, 13)
HEAD_IDX = (5, 6, 7, 8)
POSE_STDS = np.array([
    0.30, 0.05, 0.40, 0.40, 0.25,
    0.35, 0.35, 0.35, 0.35,
    0.30, 0.05, 0.40, 0.40, 0.25
], dtype = np.float32)
SIT_OVERRIDES = {1: 0., 2: -0.4079, 3: 1.35, 4: 0., 10: 0., 11: 0.4079, 12: -1.35, 13: 0.}

SPIDER_CFG = dict(
    num_eyes = 8,
    eye_h = 10,
    eye_w = 10,
    fov = 94.,
    pitch_deg = -18.,
    supersample = 3,
    vis_window = 2,
    dim_embed = 128
)
SPIDER_H = SPIDER_CFG['eye_h']
SPIDER_W = SPIDER_CFG['num_eyes'] * SPIDER_CFG['eye_w']
SPIDER_DIM = 3 * SPIDER_H * SPIDER_W

STEREO_CFG = dict(
    num_eyes = 2,
    eye_h = 24,
    eye_w = 32,
    fov = 92.,
    baseline = 0.070,
    pitch_deg = 20.,
    supersample = 2,
    vis_window = 2,
    dim_embed = 64,
    render_every = 5,   # 10 Hz stereo refresh (matches soccer arena)
)
STEREO_H = STEREO_CFG['eye_h']
STEREO_W = STEREO_CFG['num_eyes'] * STEREO_CFG['eye_w']
STEREO_DIM = 3 * STEREO_H * STEREO_W

BALL_RADIUS = 0.055
BALL_MASS = 0.12
BALL_RGBA = (1., 0.28, 0.03, 1.)
THROW_INTERVAL = 100

GAIT_VX_SCALE = 0.18
GAIT_VY_SCALE = 0.08
GAIT_WZ_SCALE = 0.90
SPIN_WZ_SCALE = 2.00
SIT_Z, STAND_Z, STAND_HEAD_Z = 0.060, 0.115, 0.230

SKILL_COLORS = (
    (100, 235, 165),
    (255, 215, 95),
    (95, 215, 255),
    (255, 130, 195),
    (210, 170, 255)
)

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def select_device(device_str: str | None = None) -> torch.device:
    if exists(device_str):
        return torch.device(device_str)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')

def clear_accel_cache(device: torch.device):
    try:
        import mlx.core as mx
        mx.clear_cache()
    except ImportError:
        pass
    if device.type == 'mps':
        torch.mps.empty_cache()

def parse_csv(val, cast = str) -> list:
    items = val.split(',') if isinstance(val, str) else val
    return [cast(x.strip()) if isinstance(x, str) else cast(x) for x in items]

def euler_to_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    return np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy
    ], dtype = np.float64)

def yaw_from_quat(q: np.ndarray) -> float:
    return math.atan2(2. * (q[0] * q[3] + q[1] * q[2]), 1. - 2. * (q[2] * q[2] + q[3] * q[3]))

def rotate_heading(v: np.ndarray, yaw: float) -> np.ndarray:
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = cy * v[0] + sy * v[1]
    ry = -sy * v[0] + cy * v[1]
    return np.array([rx, ry] if len(v) == 2 else [rx, ry, v[2]])

def action_smoothness(actions: Tensor, past_actions: Tensor | None = None) -> tuple[Tensor, Tensor]:
    if exists(past_actions) and past_actions.shape[1] >= 2:
        prev = past_actions[:, -2:]
    else:
        prev = repeat(actions[:, :1], 'b 1 d -> b 2 d')
    seq = cat((prev, actions), dim = 1)
    da = reduce((seq[:, 2:] - seq[:, 1:-1]).square(), '... d -> ...', 'mean')
    d2a = reduce((seq[:, 2:] - 2. * seq[:, 1:-1] + seq[:, :-2]).square(), '... d -> ...', 'mean')
    return da, d2a

def ep_mean(episodes: list[dict], key: str) -> float:
    return float(np.mean([e[key] for e in episodes]))

def xy_stay_reward(
    ts: Tensor,
    gate: Tensor,
    *,
    sig_tight: float,
    sig_wide: float,
    w_tight: float,
    w_wide: float,
    w_pen: float,
    pen_scale: float
) -> tuple[Tensor, Tensor]:
    if ts.shape[-1] < 2:
        z = gate * 0.
        return z, z
    xy = ts[..., :2]
    xy_sq = einsum(xy, xy, '... d, ... d -> ...')
    bonus = gate * (w_tight * torch.exp(-xy_sq / sig_tight) + w_wide * torch.exp(-xy_sq / sig_wide))
    return bonus - w_pen * torch.tanh(xy_sq / pen_scale), xy_sq

def fall_prob(s: Tensor, *, min_up: float = 0.35, min_h: float = 0.055) -> Tensor:
    upright = (-s[..., 2]).clamp(-1., 1.)
    return (1. - torch.sigmoid((upright - min_up) * 18.) * torch.sigmoid((s[..., 37] - min_h) * 80.)).clamp(0., 1.)

def smooth_penalty(
    dq: Tensor,
    actions: Tensor | None,
    past_actions: Tensor | None,
    *,
    w_dq = 0.025,
    w_da = 3.5,
    w_d2a = 2.,
    w_act = 0.04
) -> Tensor:
    r = -w_dq * reduce(dq.square(), '... d -> ...', 'mean')
    if exists(actions):
        da, d2a = action_smoothness(actions, past_actions)
        r = r - w_da * da - w_d2a * d2a - w_act * reduce(actions.square(), '... d -> ...', 'mean')
    return r

def alternating_stride(
    foot_z: Tensor,
    *,
    clear_h: float = 0.025,
    w_sustained: float = 5.,
    w_min: float = 4.,
    w_sym: float = 3.
) -> tuple[Tensor, Tensor]:
    clear = (foot_z / clear_h).clamp(0., 1.)
    single = clear * (1. - clear.flip(-1))
    sustained = rearrange(F.avg_pool1d(rearrange(single, 'b t f -> b f t'), 7, stride = 1, padding = 3), 'b f t -> b t f')
    lr_mean = reduce(clear, 'b t f -> b 1 f', 'mean')
    bonus = (
        w_sustained * reduce(sustained, '... f -> ...', 'sum')
        + w_min * reduce(lr_mean, '... f -> ...', 'min')
        - w_sym * (lr_mean[..., 0] - lr_mean[..., 1]).square()
    )
    return clear, bonus

def unpack_core(s: Tensor, leg_idx: Tensor, head_idx: Tensor, leg_stds: Tensor) -> SimpleNamespace:
    upright = (-s[..., 2]).clamp(-1., 1.)
    vx, vy, vz, trunk_h = s[..., 34], s[..., 35], s[..., 36], s[..., 37]
    q_rel = s[..., 6:20]
    return SimpleNamespace(
        upright = upright,
        ang = s[..., 3:6],
        q_rel = q_rel,
        dq = s[..., 20:34],
        leg_q = q_rel.index_select(-1, leg_idx),
        head_q = q_rel.index_select(-1, head_idx),
        leg_stds = leg_stds,
        vx = vx,
        vy = vy,
        vz = vz,
        lin_xy = s[..., 34:36],
        vxy_sq = vx.square() + vy.square(),
        trunk_h = trunk_h,
        foot_z = s[..., 38:40],
        foot_flat = s[..., 40:42].clamp(0., 1.),
        foot_vxy = s[..., 42:46],
        head_z = s[..., 46],
        cmd = s[..., DIM_CORE_STATE : DIM_CORE_STATE + DIM_CMD],
        ts = s[..., DIM_CORE_STATE + DIM_CMD:],
        stand = torch.sigmoid((upright - 0.82) * 15.) * torch.sigmoid((trunk_h - 0.092) * 60.),
        fall = fall_prob(s)
    )

def compute_gae(
    rewards: Tensor,
    values: Tensor,
    next_values: Tensor,
    terminals: Tensor,
    dones: Tensor,
    last_value: Tensor,
    gamma: float = 0.99,
    lam: float = 0.95
) -> tuple[Tensor, Tensor]:
    T, N = rewards.shape
    adv = torch.zeros((T, N))
    gae = torch.zeros(N)

    for t in reversed(range(T)):
        next_ep_v = last_value if t == T - 1 else values[t + 1]
        is_trunc = dones[t] * (1. - terminals[t])
        next_v = is_trunc * next_values[t] + (1. - is_trunc) * next_ep_v
        delta = rewards[t] + gamma * next_v * (1. - terminals[t]) - values[t]
        gae = delta + gamma * lam * (1. - dones[t]) * gae
        adv[t] = gae

    return adv, adv + values

# mujoco model, state & projectile physics

def ensure_microduck_dir() -> Path:
    here = Path(__file__).resolve().parent
    rel = Path('microduck_rl/src/mjlab_microduck/robot/microduck')
    for root in (here, here.parent, Path.home() / 'dl'):
        if (root / rel / 'scene.xml').exists():
            return root / rel

    target = here.parent / 'microduck_rl'
    subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/pollen-robotics/microduck_rl', str(target)], check = True)
    return here.parent / rel

def compile_microduck_model(*, use_vision: bool = False, use_stereo_vision: bool = False, build_spec = None) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(ensure_microduck_dir() / 'scene.xml'))
    if use_stereo_vision:
        attach_stereo_eyes(spec)
    elif use_vision:
        attach_spider_eyes(spec)
    if exists(build_spec):
        build_spec(spec)

    model = spec.compile()
    model.opt.timestep = PHYSICS_DT
    model.actuator_gainprm[:, 0] *= KP_MULT
    model.actuator_biasprm[:, 1] = -model.actuator_gainprm[:, 0]
    model.actuator_biasprm[:, 2] = -KV

    for gi in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gi) or ''
        keep = name in ('floor', 'left_foot_collision', 'right_foot_collision') or name.startswith('ball')
        if (model.geom_contype[gi] or model.geom_conaffinity[gi]) and not keep:
            model.geom_condim[gi] = 1

    return model

def resolve_handles(model: mujoco.MjModel) -> SimpleNamespace:
    stand = model.key('STAND')
    foot_geoms = np.array([
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f'{s}_foot_collision')
        for s in ('left', 'right')
    ], dtype = np.int64)

    return SimpleNamespace(
        home_qpos = stand.qpos[:21].copy(),
        home_ctrl = stand.ctrl[:NUM_JOINTS].copy(),
        jnt_lo = model.jnt_range[1 : 1 + NUM_JOINTS, 0].copy(),
        jnt_hi = model.jnt_range[1 : 1 + NUM_JOINTS, 1].copy(),
        foot_geoms = foot_geoms,
        foot_sizes = model.geom_size[foot_geoms].copy(),
        foot_bodies = np.array([model.geom_bodyid[g] for g in foot_geoms], dtype = np.int64),
        head_body = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'jaw_soft')),
        floor_geom = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'floor'))
    )

def extract_core_state(model: mujoco.MjModel, d: mujoco.MjData, h: SimpleNamespace, vbuf: np.ndarray) -> np.ndarray:
    g = -(d.xmat[TRUNK_BODY].reshape(3, 3).T @ WORLD_UP)
    mujoco.mj_objectVelocity(model, d, mujoco.mjtObj.mjOBJ_BODY, TRUNK_BODY, vbuf, 1)
    ang_local = vbuf[:3].copy()
    mujoco.mj_objectVelocity(model, d, mujoco.mjtObj.mjOBJ_BODY, TRUNK_BODY, vbuf, 0)

    yaw = yaw_from_quat(d.qpos[3:7])
    lin_heading = rotate_heading(vbuf[3:6].copy(), yaw)

    foot_z = np.empty(NUM_FEET)
    foot_flat = np.empty(NUM_FEET)
    foot_vxy = np.empty(4)

    for fi in range(NUM_FEET):
        gid = int(h.foot_geoms[fi])
        rz = d.geom_xmat[gid, 6:9]
        foot_z[fi] = d.geom_xpos[gid, 2] - float(np.abs(rz) @ h.foot_sizes[fi])
        foot_flat[fi] = max(0., float(rz[0]))
        mujoco.mj_objectVelocity(model, d, mujoco.mjtObj.mjOBJ_BODY, int(h.foot_bodies[fi]), vbuf, 0)
        foot_vxy[2 * fi : 2 * fi + 2] = rotate_heading(vbuf[3:5], yaw)

    return np.concatenate([
        g, ang_local,
        d.qpos[7 : 7 + NUM_JOINTS] - h.home_qpos[7:],
        d.qvel[6 : 6 + NUM_JOINTS],
        lin_heading, [d.xpos[TRUNK_BODY, 2]],
        foot_z, foot_flat, foot_vxy, [d.xpos[h.head_body, 2]]
    ]).astype(np.float32)

def settle_pose(
    model: mujoco.MjModel,
    d: mujoco.MjData,
    home_q: np.ndarray,
    j_lo: np.ndarray,
    j_hi: np.ndarray,
    roll: float,
    pitch: float,
    yaw: float,
    qj: np.ndarray,
    dz: float,
    n_steps: int,
    on_reset = None
) -> np.ndarray:
    mujoco.mj_resetData(model, d)
    d.qpos[:21] = home_q
    d.qpos[:3] = (0., 0., dz)
    d.qpos[3:7] = euler_to_quat(roll, pitch, yaw)
    d.qpos[7:21] = np.clip(qj, j_lo + 0.03, j_hi - 0.03)
    d.qvel[:] = 0.
    if exists(on_reset):
        on_reset(model, d)
    d.ctrl[:NUM_JOINTS] = d.qpos[7:21].copy()
    mujoco.mj_forward(model, d)

    for _ in range(n_steps):
        mujoco.mj_step(model, d, nstep = N_SUBSTEPS)
        if not np.isfinite(d.qpos).all():
            break

    qpos = d.qpos[:21].copy()
    qpos[:2] = 0.
    return qpos

def reset_standing(
    model: mujoco.MjModel,
    d: mujoco.MjData,
    rng: np.random.Generator,
    *,
    eval_mode: bool = False,
    tilt_noise: float = 0.10,
    joint_noise: float = 0.10,
    vel_noise: float = 0.,
    ang_noise: float = 0.,
    dz_noise: float = 0.
):
    stand = model.key('STAND')
    d.qpos[:21] = stand.qpos[:21]
    d.qvel[:] = 0.

    if not eval_mode:
        if dz_noise > 0.:
            d.qpos[2] += float(rng.uniform(0., dz_noise))
        d.qpos[3:7] = euler_to_quat(
            float(rng.uniform(-tilt_noise, tilt_noise)),
            float(rng.uniform(-tilt_noise, tilt_noise)),
            float(rng.uniform(-math.pi, math.pi))
        )
        d.qpos[7:21] = np.clip(
            d.qpos[7:21] + rng.uniform(-joint_noise, joint_noise, size = NUM_JOINTS),
            model.jnt_range[1:15, 0] + 0.02,
            model.jnt_range[1:15, 1] - 0.02
        )
        if vel_noise > 0.:
            d.qvel[0:3] = rng.uniform(-vel_noise, vel_noise, size = 3)
        if ang_noise > 0.:
            d.qvel[3:6] = rng.uniform(-ang_noise, ang_noise, size = 3)

    d.ctrl[:NUM_JOINTS] = stand.ctrl[:NUM_JOINTS]

def reset_pose(
    model: mujoco.MjModel,
    d: mujoco.MjData,
    qp: np.ndarray,
    rng: np.random.Generator,
    *,
    eval_mode: bool = False,
    joint_noise: float = 0.05,
    vel_noise: float = 0.04
):
    d.qpos[:21] = qp
    d.qvel[:] = 0.
    if not eval_mode:
        if joint_noise > 0.:
            d.qpos[7:21] = np.clip(
                d.qpos[7:21] + rng.uniform(-joint_noise, joint_noise, size = NUM_JOINTS),
                model.jnt_range[1:15, 0] + 0.02,
                model.jnt_range[1:15, 1] - 0.02
            )
        if vel_noise > 0.:
            d.qvel[:20] = rng.uniform(-vel_noise, vel_noise, size = 20)
    d.ctrl[:NUM_JOINTS] = d.qpos[7:21].copy()

def extract_xy_heading(d: mujoco.MjData) -> np.ndarray:
    return rotate_heading(d.xpos[TRUNK_BODY, :2], yaw_from_quat(d.qpos[3:7])).astype(np.float32)

def build_pose_bank(model: mujoco.MjModel, *, on_reset = None, full: bool = True) -> dict[str, list[np.ndarray]]:
    d = mujoco.MjData(model)
    home_q = model.key('STAND').qpos[:21].copy()
    j_lo, j_hi = model.jnt_range[1:15, 0], model.jnt_range[1:15, 1]
    sit_j = home_q[7:].copy()
    for k, v in SIT_OVERRIDES.items():
        sit_j[k] = v

    if not full:
        sp = lambda r, p, qj, dz, st: settle_pose(model, d, home_q, j_lo, j_hi, r, p, 0., qj, dz, st, on_reset = on_reset)
        return dict(
            sitting = [sp(0., 0., sit_j, 0.070, 35)],
            prone = [sp(0., math.pi / 2, home_q[7:], 0.075, 55)],
            side = [sp(1.4835, 0., home_q[7:], 0.080, 55), sp(-1.4835, 0., home_q[7:], 0.080, 55)],
            supine = [sp(0.15, -math.pi / 2, home_q[7:], 0.080, 55)]
        )

    rng = np.random.default_rng(44_444)
    specs = (
        ('standing', 12, (0., 0.),             (-0.06, 0.06), (-0.06, 0.06), 0.118, 15, home_q[7:], 0.05),
        ('sitting',  16, (0., 0.),             (-0.14, 0.14), (-0.14, 0.14), 0.070, 35, sit_j,      0.12),
        ('prone',    16, (0., math.pi / 2),    (-0.20, 0.20), (1.38, 1.78),  0.075, 60, home_q[7:], 0.35),
        ('side',     16, (1.4835, 0.),         (1.25, 1.70),  (-0.22, 0.22), 0.080, 60, home_q[7:], 0.35),
        ('supine',   16, (0.15, -math.pi / 2), (-0.90, 0.90), (-1.78, -1.35), 0.080, 60, home_q[7:], 0.35)
    )
    bank: dict[str, list[np.ndarray]] = {k: [] for k in ('standing', 'crouch', 'sitting', 'prone', 'side', 'supine')}

    for name, n, (cr, cp), rr, pr, dz, st, bj, jn in specs:
        is_side = (name == 'side')
        n_canon = 2 if is_side else 1
        for k in range(n):
            sgn = (1. if k % 2 == 0 else -1.) if is_side else 1.
            if k < n_canon:
                r, p, y, qj = sgn * cr, cp, 0., bj
            else:
                r, p, y = sgn * float(rng.uniform(*rr)), float(rng.uniform(*pr)), float(rng.uniform(-math.pi, math.pi))
                qj = bj + rng.uniform(-jn, jn, size = NUM_JOINTS)
            bank[name].append(settle_pose(model, d, home_q, j_lo, j_hi, r, p, y, qj, dz, st, on_reset = on_reset))

    for _ in range(48):
        if len(bank['crouch']) >= 12:
            break
        a = float(rng.uniform(0.15, 0.50))
        qj = (1. - a) * home_q[7:] + a * sit_j
        qj[4], qj[13] = home_q[11] + 0.55 * a, home_q[20] - 0.55 * a
        qp = settle_pose(
            model, d, home_q, j_lo, j_hi,
            float(rng.uniform(-0.04, 0.04)), float(rng.uniform(-0.04, 0.04)), float(rng.uniform(-math.pi, math.pi)),
            qj, (1. - a) * 0.116 + a * 0.080, 25, on_reset = on_reset
        )
        if float((d.xmat[TRUNK_BODY].reshape(3, 3).T @ WORLD_UP)[2]) >= 0.88 and float(d.xpos[TRUNK_BODY, 2]) >= 0.075:
            bank['crouch'].append(qp)
    bank['crouch'] = bank['crouch'] or list(bank['standing'])

    head_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'jaw_soft')
    rewind = []
    for _ in range(48):
        mujoco.mj_resetData(model, d)
        d.qpos[:21] = home_q
        d.qvel[:] = 0.
        ang, mag = float(rng.uniform(-math.pi, math.pi)), float(rng.uniform(2.5, 5.5))
        d.qvel[3], d.qvel[4] = mag * math.sin(ang), mag * math.cos(ang)
        d.ctrl[:NUM_JOINTS] = np.clip(home_q[7:] + rng.uniform(-0.35, 0.35, size = NUM_JOINTS), j_lo + 0.03, j_hi - 0.03)
        mujoco.mj_forward(model, d)
        for _ in range(45):
            mujoco.mj_step(model, d, nstep = N_SUBSTEPS)
            if not np.isfinite(d.qpos).all():
                break
            up = float((d.xmat[TRUNK_BODY].reshape(3, 3).T @ WORLD_UP)[2])
            h, hd = float(d.xpos[TRUNK_BODY, 2]), float(d.xpos[head_id, 2])
            if 0.50 <= up <= 0.88 and 0.072 <= h <= 0.112 and 0.10 <= hd <= 0.205:
                qp = d.qpos[:21].copy()
                qp[:2] = 0.
                rewind.append(qp)
                break

    bank['rewind'] = rewind or list(bank['crouch'])
    return bank

def add_dodgeball(spec: mujoco.MjSpec):
    ball = spec.worldbody.add_body()
    ball.name = 'ball_proj'
    ball.pos[:] = [1.5, 0., 0.25]
    ball.add_freejoint().name = 'ball_free'

    geom = ball.add_geom()
    geom.name = 'ball_geom'
    geom.type = mujoco.mjtGeom.mjGEOM_SPHERE
    geom.mass = BALL_MASS
    geom.size[:] = [BALL_RADIUS, 0., 0.]
    geom.rgba[:] = BALL_RGBA
    geom.solref[:] = [0.008, 0.6]
    geom.contype = geom.conaffinity = 1

def resolve_ball_ids(model: mujoco.MjModel) -> SimpleNamespace:
    bj = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'ball_free')
    bg = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'ball_geom')
    hb = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'jaw_soft')
    ball_body = int(model.geom_bodyid[bg])
    return SimpleNamespace(
        qpos_adr = int(model.jnt_qposadr[bj]),
        dof_adr = int(model.jnt_dofadr[bj]),
        geom_id = int(bg),
        head_body = int(hb),
        duck_bodies = {b for b in range(1, model.nbody) if b != ball_body}
    )

def ball_hit_and_min_d(model: mujoco.MjModel, d: mujoco.MjData, ball: SimpleNamespace) -> tuple[float, float]:
    bpos = d.qpos[ball.qpos_adr : ball.qpos_adr + 3]
    d_trunk = float(np.linalg.norm(bpos - d.xpos[TRUNK_BODY]))
    d_head = float(np.linalg.norm(bpos - d.xpos[ball.head_body]))
    min_d = max(0., min(d_trunk, d_head) - BALL_RADIUS)

    hit = 0.
    for ci in range(d.ncon):
        g1, g2 = int(d.contact[ci].geom1), int(d.contact[ci].geom2)
        if ball.geom_id in (g1, g2):
            other = g2 if g1 == ball.geom_id else g1
            if int(model.geom_bodyid[other]) in ball.duck_bodies:
                hit = 1.
                break

    return hit, min_d

def extract_ball_state(model: mujoco.MjModel, d: mujoco.MjData, ball: SimpleNamespace) -> np.ndarray:
    tpos = d.xpos[TRUNK_BODY]
    bpos = d.qpos[ball.qpos_adr : ball.qpos_adr + 3]
    bvel = d.qvel[ball.dof_adr : ball.dof_adr + 3]
    yaw = yaw_from_quat(d.qpos[3:7])

    rel_w = bpos - tpos
    rel_h = rotate_heading(rel_w, yaw)
    vel_h = rotate_heading(bvel, yaw)
    hit, min_d = ball_hit_and_min_d(model, d, ball)

    dist_xy = max(1e-4, float(np.linalg.norm(rel_w[:2])))
    closing = float(-np.dot(bvel[:2], rel_w[:2]) / dist_xy)
    v_sq = float(bvel[0] ** 2 + bvel[1] ** 2)

    if v_sq > 0.04 and closing > 0.:
        t_ca = float(np.clip(-np.dot(rel_w[:2], bvel[:2]) / v_sq, 0., 1.3))
        miss_xy = float(np.linalg.norm(rel_w[:2] + t_ca * bvel[:2]))
    else:
        miss_xy = dist_xy

    return np.array([
        *rel_h, *vel_h,
        min_d, closing, miss_xy, hit,
        float(tpos[0]), float(tpos[1]), float(bpos[2])
    ], dtype = np.float32)

def ball_threat(rel_xy: Tensor, vel_xy: Tensor, lin_xy: Tensor, min_d: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    dist_xy = (einsum(rel_xy, rel_xy, '... d, ... d -> ...') + 1e-6).sqrt()
    rv_dot = einsum(rel_xy, vel_xy, '... d, ... d -> ...')
    closing = -rv_dot / dist_xy
    v_sq = einsum(vel_xy, vel_xy, '... d, ... d -> ...') + 1e-4
    t_ca = (-rv_dot / v_sq).clamp(0., 1.3)
    miss_xy = rel_xy + rearrange(t_ca, '... -> ... 1') * vel_xy
    miss_d = (einsum(miss_xy, miss_xy, '... d, ... d -> ...') + 1e-6).sqrt()
    u_dir = vel_xy / rearrange(v_sq.sqrt(), '... -> ... 1')
    v_perp = (lin_xy[..., 0] * (-u_dir[..., 1]) + lin_xy[..., 1] * u_dir[..., 0]).abs()
    threat = torch.sigmoid((closing - 0.35) * 6.) * torch.sigmoid((1.85 - min_d) * 4.5)
    return threat, miss_d, v_perp

def launch_ball(
    model: mujoco.MjModel,
    d: mujoco.MjData,
    ball: SimpleNamespace,
    rng: np.random.Generator,
    *,
    az: float | None = None,
    dist_range: tuple[float, float] = (1.28, 1.55),
    ft_range: tuple[float, float] = (0.76, 0.92),
    tz_range: tuple[float, float] = (0.12, 0.23),
    lead: float = 0.
):
    tx, ty = float(d.xpos[TRUNK_BODY, 0]), float(d.xpos[TRUNK_BODY, 1])
    theta = float(az) if exists(az) else float(rng.uniform(0., 2. * math.pi))
    dist = float(rng.uniform(*dist_range))
    ft = float(rng.uniform(*ft_range))
    tz = float(rng.uniform(*tz_range))
    bx = tx + dist * math.cos(theta)
    by = ty + dist * math.sin(theta)
    bz = float(rng.uniform(0.28, 0.40))

    if lead > 0.:
        vbuf = np.zeros(6, dtype = np.float64)
        mujoco.mj_objectVelocity(model, d, mujoco.mjtObj.mjOBJ_BODY, TRUNK_BODY, vbuf, 0)
        tx += lead * float(np.clip(vbuf[3], -0.25, 0.25)) * ft
        ty += lead * float(np.clip(vbuf[4], -0.25, 0.25)) * ft

    d.qpos[ball.qpos_adr : ball.qpos_adr + 7] = [bx, by, bz, 1., 0., 0., 0.]
    d.qvel[ball.dof_adr : ball.dof_adr + 6] = [
        (tx - bx) / ft, (ty - by) / ft, (tz - bz) / ft + 0.5 * 9.81 * ft, 0., 0., 0.
    ]

# 360-degree spider-eye vision

def _spider_az_grid(num_eyes: int, eye_w: int, fov: float, device = None, dtype = None) -> tuple[Tensor, Tensor]:
    half = 0.5 * math.radians(fov)
    local = torch.linspace(half, -half, eye_w, device = device, dtype = dtype)
    az = cat([2. * math.pi * k / num_eyes + local for k in range(num_eyes)], dim = 0)
    return rearrange(torch.cos(az), 'w -> 1 1 w'), rearrange(torch.sin(az), 'w -> 1 1 w')

def attach_spider_eyes(spec: mujoco.MjSpec):
    head = spec.body('jaw_soft')
    num_eyes = SPIDER_CFG['num_eyes']
    fov = SPIDER_CFG['fov']
    pitch = math.radians(SPIDER_CFG['pitch_deg'])
    cx, cy, cz, rx, ry = 0.024, 0., 0.023, 0.060, 0.046

    def shell_xy(az_rad: float, pad: float) -> tuple[float, float]:
        ca, sa = math.cos(az_rad), math.sin(az_rad)
        r_u = (abs(ca) ** 2.6 + abs(sa) ** 2.6) ** (-1. / 2.6)
        return cx + (rx + pad) * r_u * ca, cy + (ry + pad) * r_u * sa

    for k in range(num_eyes):
        az = 2. * math.pi * k / num_eyes
        d_w = np.array([math.cos(az) * math.cos(pitch), math.sin(az) * math.cos(pitch), -math.sin(pitch)])
        d_w /= np.linalg.norm(d_w)
        r_w = np.cross(d_w, WORLD_UP)
        r_w /= np.linalg.norm(r_w)
        u_w = np.cross(r_w, d_w)

        quat = np.zeros(4, dtype = np.float64)
        mujoco.mju_mat2Quat(quat, (HEAD_ROT_STAND.T @ np.column_stack([r_w, u_w, -d_w])).reshape(-1))

        cam = head.add_camera()
        cam.name = f'spider_eye_{k}'
        cam.pos[:] = HEAD_ROT_STAND.T @ np.array([*shell_xy(az, 0.008), cz])
        cam.quat[:] = quat
        cam.fovy = fov

        lens_rgba = [0.05, 0.95, 0.92, 1.] if k == 0 else [0.98, 0.16, 0.22, 1.]
        for name, pad, rad, rgba in (
            (f'spider_socket_{k}', -0.001, 0.0082, [0.08, 0.10, 0.14, 1.]),
            (f'spider_lens_{k}',    0.003, 0.0062, lens_rgba)
        ):
            g = head.add_geom()
            g.name = name
            g.type = mujoco.mjtGeom.mjGEOM_SPHERE
            g.pos[:] = HEAD_ROT_STAND.T @ np.array([*shell_xy(az, pad), cz])
            g.size[:] = [rad, 0., 0.]
            g.rgba[:] = rgba
            g.contype = g.conaffinity = 0
            g.density = 0.

class SpiderEyesRig:
    def __init__(self, model: mujoco.MjModel, max_worlds: int, color_overrides: dict | None = None):
        self.max_worlds = int(max_worlds)
        self.num_eyes = SPIDER_CFG['num_eyes']
        self.eye_h = SPIDER_CFG['eye_h']
        self.eye_w = SPIDER_CFG['eye_w']
        self.ss = SPIDER_CFG['supersample']
        self.last_hwc: np.ndarray | None = None

        try:
            import mlx.core as mx
            from mujoco_warp.mps.robot import BatchedEngine
            self._mx, self._metal = mx, True
        except ImportError:
            self._mx, self._metal = None, False
            self._cpu_ren = mujoco.Renderer(model, height = self.eye_h, width = self.eye_w)
            return

        supported = {int(getattr(mujoco.mjtGeom, f'mjGEOM_{t}')) for t in ('PLANE', 'SPHERE', 'CAPSULE', 'BOX')}
        robot_bodies = {
            b for b in range(1, model.nbody)
            if not any((mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or '').startswith(p) for p in ('ball', 'obs_', 'target'))
        }
        overrides = color_overrides or {}
        gids, rgbas = [], []

        for g in range(model.ngeom):
            if int(model.geom_type[g]) not in supported or int(model.geom_bodyid[g]) in robot_bodies:
                continue
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ''
            if name in overrides:
                col = list(overrides[name])
            elif name == 'floor':
                col = [0.20, 0.26, 0.34, 1.]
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
                model,
                camera = f'spider_eye_{k}',
                width = self.eye_w * self.ss,
                height = self.eye_h * self.ss,
                geom_ids = gids,
                geom_rgba = rgba_arr,
                checker_scale = 3.,
                checker_rgb1 = (0.20, 0.26, 0.34),
                checker_rgb2 = (0.14, 0.19, 0.26),
                light_dir = (0., 0., 1.),
                ambient = 0.55,
                diffuse = 0.25,
                headlight = 0.45,
                haze_dist = 8.
            )
            for k in range(self.num_eyes)
        ]

    def _downsample(self, rgb):
        mx, s = self._mx, self.ss
        if s <= 1:
            return rgb
        blk = rgb.reshape(rgb.shape[0], self.eye_h, s, self.eye_w, s, 3).transpose(0, 1, 3, 2, 4, 5)
        blk = blk.reshape(rgb.shape[0], self.eye_h, self.eye_w, s * s, 3)
        chroma = mx.max(blk, axis = -1) - mx.min(blk, axis = -1)
        warm = blk[..., 0] - blk[..., 2]
        score = mx.maximum(chroma, 1.5 * warm)
        idx = mx.argmax(score, axis = -1)[..., None, None]
        return mx.take_along_axis(blk, idx, axis = 3)[..., 0, :]

    def render(self, datas: list[mujoco.MjData]) -> np.ndarray:
        n = len(datas)
        if not self._metal:
            hwc = np.empty((n, SPIDER_H, SPIDER_W, 3), dtype = np.float32)
            for i, d in enumerate(datas):
                eyes = []
                for k in range(self.num_eyes):
                    self._cpu_ren.update_scene(d, camera = f'spider_eye_{k}')
                    eyes.append(self._cpu_ren.render().astype(np.float32) / 255.)
                hwc[i] = np.concatenate(eyes, axis = 1)
        else:
            mx = self._mx
            pad = datas + [datas[-1]] * (self.max_worlds - n) if n < self.max_worlds else datas[:self.max_worlds]
            self.eng.xpos = mx.array(np.stack([d.xpos for d in pad], 0).astype(np.float32))
            self.eng.xmat = mx.array(np.stack([d.xmat.reshape(-1, 3, 3) for d in pad], 0).astype(np.float32))
            self.eng.geom_xpos = mx.array(np.stack([d.geom_xpos for d in pad], 0).astype(np.float32))
            self.eng.geom_xmat = mx.array(np.stack([d.geom_xmat.reshape(-1, 3, 3) for d in pad], 0).astype(np.float32))
            self.eng._kin_dirty = False
            pano = mx.concatenate([self._downsample(r.render(self.eng)) for r in self.renderers], axis = 2)
            mx.eval(pano)
            hwc = np.asarray(pano, dtype = np.float32)[:n]

        self.last_hwc = hwc
        return np.ascontiguousarray(rearrange(hwc, 'n h w c -> n (c h w)'))

def extract_spider_cues(
    pano_flat: Tensor,
    *,
    pano_h: int = SPIDER_H,
    pano_w: int = SPIDER_W,
    cos_az: Tensor | None = None,
    sin_az: Tensor | None = None,
    v_grid: Tensor | None = None
) -> Tensor:
    flat, ps = pack([pano_flat], '* d')
    img = rearrange(flat, 'b (c h w) -> b c h w', c = 3, h = pano_h, w = pano_w)

    if not exists(cos_az):
        n_eyes = max(1, pano_w // pano_h)
        cos_az, sin_az = _spider_az_grid(n_eyes, pano_w // n_eyes, SPIDER_CFG['fov'], img.device, img.dtype)
    if not exists(v_grid):
        v_grid = rearrange(torch.linspace(-1., 1., pano_h, device = img.device, dtype = img.dtype), 'h -> 1 h 1')

    mask = torch.sigmoid(24. * ((img[:, 0] - img[:, 2]) - 0.40)) * torch.sigmoid(24. * ((img[:, 0] - img[:, 1]) - 0.16))
    mass = reduce(mask, 'b h w -> b', 'sum')
    denom = mass + 0.15

    cues = torch.stack((
        mass / denom,
        reduce(mask * sin_az, 'b h w -> b', 'sum') / denom,
        reduce(mask * cos_az, 'b h w -> b', 'sum') / denom,
        reduce(mask * v_grid, 'b h w -> b', 'sum') / denom,
        torch.log1p(mass) / 3.5,
        reduce(mask, 'b h w -> b', 'max')
    ), dim = -1)
    cues, = unpack(cues, ps, '* f')
    return cues

class SpiderEyesEncoder(Module):
    def __init__(
        self,
        *,
        num_eyes: int = SPIDER_CFG['num_eyes'],
        eye_h: int = SPIDER_CFG['eye_h'],
        eye_w: int = SPIDER_CFG['eye_w'],
        fov: float = SPIDER_CFG['fov'],
        vis_window: int = SPIDER_CFG['vis_window'],
        dim_embed: int = SPIDER_CFG['dim_embed']
    ):
        super().__init__()
        self.pano_h = eye_h
        self.pano_w = num_eyes * eye_w
        self.vis_window = vis_window

        cos_az, sin_az = _spider_az_grid(num_eyes, eye_w, fov)
        self.register_buffer('cos_az', cos_az, persistent = False)
        self.register_buffer('sin_az', sin_az, persistent = False)
        self.register_buffer('v_grid', rearrange(torch.linspace(-1., 1., eye_h), 'h -> 1 h 1'), persistent = False)

        self.conv1 = Conv2d(vis_window * 3, 24, kernel_size = (3, 5), stride = (2, 2), padding = (1, 0))
        self.conv2 = Conv2d(24, 48, kernel_size = (3, 5), stride = (2, 2), padding = (1, 0))
        self.conv3 = Conv2d(48, 64, kernel_size = (3, 3), stride = (1, 2), padding = (1, 0))
        self.cue_mlp = Sequential(Linear(vis_window * 6 + 4, 64), SiLU(), RMSNorm(64))
        self.out_proj = Sequential(Linear(128, dim_embed), SiLU(), RMSNorm(dim_embed))

    def forward(self, sensor_seq: Tensor) -> Tensor:
        recent = sensor_seq[:, -self.vis_window:]
        cues = extract_spider_cues(
            recent,
            pano_h = self.pano_h,
            pano_w = self.pano_w,
            cos_az = self.cos_az,
            sin_az = self.sin_az,
            v_grid = self.v_grid
        )
        both_vis = (cues[:, -1, 0] * cues[:, -2, 0]).unsqueeze(-1)
        loom = (cues[:, -1, 1:5] - cues[:, -2, 1:5]) * both_vis
        cue_feat = self.cue_mlp(cat((rearrange(cues, 'b w f -> b (w f)'), loom), dim = -1))

        h = rearrange(recent, 'b w (c h wp) -> b (w c) h wp', c = 3, h = self.pano_h, wp = self.pano_w)
        for conv, pad_w in ((self.conv1, 2), (self.conv2, 2), (self.conv3, 1)):
            h = F.silu(conv(F.pad(h, (pad_w, pad_w, 0, 0), mode = 'circular')))

        return self.out_proj(cat((reduce(h, 'b c h w -> b c', 'mean'), cue_feat), dim = -1))

class NeuralSpiderCam(Module):
    def __init__(self, dim_state: int, norm: WelfordNormalizer, dim_out: int = SPIDER_DIM, dim_hidden: int = 384):
        super().__init__()
        self.state_normalizer = norm
        self.net = NormedMLP(dim_state, dim_hidden, dim_hidden, dim_out, activation = SiLU())

    def forward(self, state: Tensor) -> Tensor:
        return self.net(self.state_normalizer.normalize(state)).sigmoid()

def spider_cam_loss(pred_flat: Tensor, tgt_u8: Tensor) -> tuple[Tensor, float]:
    tgt_f = tgt_u8.float() / 255.
    pred = rearrange(pred_flat, 'b (c h w) -> b c h w', c = 3, h = SPIDER_H, w = SPIDER_W)
    tgt = rearrange(tgt_f, 'b (c h w) -> b c h w', c = 3, h = SPIDER_H, w = SPIDER_W)

    sal = reduce((tgt - reduce(tgt, 'b c h w -> b c 1 1', 'mean')).square(), 'b c h w -> b 1 h w', 'sum')
    weight = 1. + 45. * sal
    diff = pred - tgt
    px_loss = (weight * diff.square()).mean() + 0.20 * (weight * diff.abs()).mean()
    cue_loss = F.smooth_l1_loss(extract_spider_cues(pred_flat), extract_spider_cues(tgt_f))

    with torch.no_grad():
        fg_mask = (sal > 0.12).expand_as(diff)
        fg = float(diff.square()[fg_mask].mean() if fg_mask.any() else diff.square().mean())
    return px_loss + 0.45 * cue_loss, fg

def attach_stereo_eyes(spec: mujoco.MjSpec):
    """Attach head-mounted 2-eye stereo RGB rig matching `train_microduck_soccer.py` pixel-for-pixel."""
    head = spec.body('jaw_soft')
    p = math.radians(STEREO_CFG['pitch_deg'])
    d_w = np.array([math.cos(p), 0., -math.sin(p)], dtype = np.float64)
    r_w = np.cross(d_w, WORLD_UP)
    r_w /= np.linalg.norm(r_w)
    u_w = np.cross(r_w, d_w)
    quat = np.zeros(4, dtype = np.float64)
    mujoco.mju_mat2Quat(quat, (HEAD_ROT_STAND.T @ np.column_stack([r_w, u_w, -d_w])).reshape(-1))

    half_b = 0.5 * STEREO_CFG['baseline']
    for k, sy in enumerate((+half_b, -half_b)):
        cam = head.add_camera()
        cam.name = f'stereo_eye_{k}'
        cam.pos[:] = HEAD_ROT_STAND.T @ np.array([0.076, sy, 0.022])
        cam.quat[:] = quat
        cam.fovy = STEREO_CFG['fov']
        for tag, off_x, rad, rgba in (
            (f'stereo_housing_{k}', -0.004, 0.0085, [0.10, 0.12, 0.16, 1.]),
            (f'stereo_lens_{k}',     0.001, 0.0058, [0.08, 0.90, 0.96, 1.])
        ):
            g = head.add_geom()
            g.name = tag
            g.type = mujoco.mjtGeom.mjGEOM_SPHERE
            g.pos[:] = HEAD_ROT_STAND.T @ np.array([0.076 + off_x, sy, 0.022])
            g.size[:] = [rad, 0., 0.]
            g.rgba[:] = rgba
            g.contype = g.conaffinity = 0
            g.density = 0.

class StereoEyesRig:
    """Metal GPU 2-eye stereo RGB renderer matching soccer turf, walls, opponents & orange ball."""
    def __init__(
        self,
        model: mujoco.MjModel,
        max_worlds: int,
        color_overrides: dict | None = None,
        render_every: int = STEREO_CFG['render_every']
    ):
        self.max_worlds = int(max_worlds)
        self.num_eyes = STEREO_CFG['num_eyes']
        self.eye_h = STEREO_CFG['eye_h']
        self.eye_w = STEREO_CFG['eye_w']
        self.ss = STEREO_CFG['supersample']
        self.render_every = max(1, int(render_every))
        self.last_hwc: np.ndarray | None = None

        try:
            import mlx.core as mx
            from mujoco_warp.mps.robot import BatchedEngine
            self._mx, self._metal = mx, True
        except ImportError:
            self._mx, self._metal = None, False
            self._cpu_ren = mujoco.Renderer(model, height = self.eye_h, width = self.eye_w)
            return

        supported = {int(getattr(mujoco.mjtGeom, f'mjGEOM_{t}')) for t in ('PLANE', 'SPHERE', 'CAPSULE', 'BOX')}
        scene_prefixes = ('ball', 'soccer_ball', 'obs_', 'target')
        robot_bodies = {
            b for b in range(1, model.nbody)
            if not (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or '').startswith(scene_prefixes)
        }
        overrides = color_overrides or {}
        gids, rgbas = [], []
        for g in range(model.ngeom):
            if int(model.geom_type[g]) not in supported or int(model.geom_bodyid[g]) in robot_bodies:
                continue
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ''
            if name in overrides:
                col = list(overrides[name])
            elif name == 'floor':
                col = [0.16, 0.36, 0.22, 1.]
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
                model,
                camera = f'stereo_eye_{k}',
                width = self.eye_w * self.ss,
                height = self.eye_h * self.ss,
                geom_ids = gids,
                geom_rgba = rgba_arr,
                checker_scale = 3.,
                checker_rgb1 = (0.16, 0.36, 0.22),
                checker_rgb2 = (0.13, 0.30, 0.18),
                light_dir = (0., 0., 1.),
                ambient = 0.55,
                diffuse = 0.25,
                headlight = 0.45,
                haze_dist = 8.
            )
            for k in range(self.num_eyes)
        ]

    def _downsample(self, rgb):
        mx, s = self._mx, self.ss
        if s <= 1:
            return rgb
        blk = rgb.reshape(rgb.shape[0], self.eye_h, s, self.eye_w, s, 3).transpose(0, 1, 3, 2, 4, 5)
        blk = blk.reshape(rgb.shape[0], self.eye_h, self.eye_w, s * s, 3)
        chroma = mx.max(blk, axis = -1) - mx.min(blk, axis = -1)
        warm = blk[..., 0] - blk[..., 2]
        score = mx.maximum(chroma, 1.5 * warm)
        idx = mx.argmax(score, axis = -1)[..., None, None]
        return mx.take_along_axis(blk, idx, axis = 3)[..., 0, :]

    def render(self, datas: list[mujoco.MjData]) -> np.ndarray:
        n = len(datas)
        if not self._metal:
            hwc = np.empty((n, STEREO_H, STEREO_W, 3), dtype = np.float32)
            for i, d in enumerate(datas):
                eyes = []
                for k in range(self.num_eyes):
                    self._cpu_ren.update_scene(d, camera = f'stereo_eye_{k}')
                    eyes.append(self._cpu_ren.render().astype(np.float32) / 255.)
                hwc[i] = np.concatenate(eyes, axis = 1)
        else:
            mx = self._mx
            pad = datas + [datas[-1]] * (self.max_worlds - n) if n < self.max_worlds else datas[:self.max_worlds]
            self.eng.xpos = mx.array(np.stack([d.xpos for d in pad], 0).astype(np.float32))
            self.eng.xmat = mx.array(np.stack([d.xmat.reshape(-1, 3, 3) for d in pad], 0).astype(np.float32))
            self.eng.geom_xpos = mx.array(np.stack([d.geom_xpos for d in pad], 0).astype(np.float32))
            self.eng.geom_xmat = mx.array(np.stack([d.geom_xmat.reshape(-1, 3, 3) for d in pad], 0).astype(np.float32))
            self.eng._kin_dirty = False
            pano = mx.concatenate([self._downsample(r.render(self.eng)) for r in self.renderers], axis = 2)
            mx.eval(pano)
            hwc = np.asarray(pano, dtype = np.float32)[:n]
        self.last_hwc = hwc
        return np.ascontiguousarray(rearrange(hwc, 'n h w c -> n (c h w)'))

class StereoEyesEncoder(Module):
    """Lightweight 2-eye stereovision obstacle/wall/ball encoder for 50 Hz MicroDuck skills."""

    def __init__(
        self,
        *,
        eye_h: int = STEREO_CFG['eye_h'],
        eye_w: int = STEREO_CFG['eye_w'],
        vis_window: int = STEREO_CFG['vis_window'],
        dim_embed: int = STEREO_CFG['dim_embed']
    ):
        super().__init__()
        self.eye_h = int(eye_h)
        self.eye_w = int(eye_w)
        self.vis_window = int(vis_window)

        self.register_buffer('x_grid', rearrange(torch.linspace(-1., 1., eye_w), 'w -> 1 1 w'), persistent = False)
        self.register_buffer('y_grid', rearrange(torch.linspace(-1., 1., eye_h), 'h -> 1 h 1'), persistent = False)

        self.conv = Sequential(
            Conv2d(vis_window * 6, 16, kernel_size = 3, stride = 2, padding = 1), SiLU(),
            Conv2d(16, 32, kernel_size = 3, stride = 2, padding = 1), SiLU(),
            Conv2d(32, 32, kernel_size = 3, stride = 2, padding = 1), SiLU()
        )
        self.cue_mlp = Sequential(Linear(18, 48), SiLU(), RMSNorm(48))
        self.out_proj = Sequential(Linear(32 + 48, dim_embed), SiLU(), RMSNorm(dim_embed))

    def _stereo_cues(self, left: Tensor, right: Tensor) -> Tensor:
        xg, yg = self.x_grid, self.y_grid
        w3 = self.eye_w // 3

        def obj_cues(m_l: Tensor, m_r: Tensor) -> list[Tensor]:
            ml = reduce(m_l, 'b h w -> b', 'sum')
            mr = reduce(m_r, 'b h w -> b', 'sum')
            dl, dr = ml + 0.15, mr + 0.15
            xl = reduce(m_l * xg, 'b h w -> b', 'sum') / dl
            xr = reduce(m_r * xg, 'b h w -> b', 'sum') / dr
            yl = reduce(m_l * yg, 'b h w -> b', 'sum') / dl
            disp = (xl - xr) * (ml / dl) * (mr / dr)
            return [ml / dl, 0.5 * (xl + xr), yl, disp, torch.log1p(ml) / 4.]

        def sector_prox(m_l: Tensor, m_r: Tensor) -> list[Tensor]:
            mw = 0.5 * (m_l + m_r) * (0.5 + 0.5 * yg).clamp(min = 0.1)
            slices = (slice(None, w3), slice(w3, 2 * w3), slice(2 * w3, None))
            return [torch.log1p(reduce(mw[..., s], 'b h w -> b', 'sum')) / 4. for s in slices]

        def wall_mask(im: Tensor) -> Tensor:
            chroma = reduce(im, 'b c h w -> b h w', 'max') - reduce(im, 'b c h w -> b h w', 'min')
            lum = reduce(im, 'b c h w -> b h w', 'mean')
            return (
                torch.sigmoid(24. * (0.14 - chroma))
                * torch.sigmoid(18. * (lum - 0.35))
                * torch.sigmoid(18. * (0.86 - lum))
            )

        ball_l, ball_r = [
            torch.sigmoid(22. * (im[:, 0] - im[:, 2] - 0.42)) * torch.sigmoid(22. * (im[:, 0] - im[:, 1] - 0.16))
            for im in (left, right)
        ]
        opp_l, opp_r = [
            torch.sigmoid(20. * (im[:, 0] - im[:, 1] - 0.35)) * torch.sigmoid(20. * (im[:, 2] - im[:, 1] - 0.15))
            for im in (left, right)
        ]
        tm_l, tm_r = [
            torch.sigmoid(20. * (im[:, 0] - im[:, 2] - 0.35)) * torch.sigmoid(20. * (im[:, 1] - im[:, 2] - 0.30))
            for im in (left, right)
        ]

        duck_l, duck_r = (opp_l + tm_l).clamp(0., 1.), (opp_r + tm_r).clamp(0., 1.)
        wall_l, wall_r = wall_mask(left), wall_mask(right)

        return torch.stack(
            obj_cues(ball_l, ball_r)
            + obj_cues(duck_l, duck_r)
            + sector_prox(duck_l, duck_r)
            + sector_prox(wall_l, wall_r)
            + [
                torch.log1p(reduce(opp_l, 'b h w -> b', 'sum')) / 4.,
                torch.log1p(reduce(wall_l, 'b h w -> b', 'sum')) / 5.
            ],
            dim = -1
        )

    def forward(self, sensor_seq: Tensor) -> Tensor:
        recent = sensor_seq[:, -self.vis_window:]
        img = rearrange(recent, 'b w (c h wp) -> b w c h wp', c = 3, h = self.eye_h, wp = 2 * self.eye_w)
        left_all, right_all = img[..., :self.eye_w], img[..., self.eye_w:]
        cue_f = self.cue_mlp(self._stereo_cues(left_all[:, -1], right_all[:, -1]))
        stacked = rearrange(cat((left_all, right_all), dim = 2), 'b w c2 h w0 -> b (w c2) h w0')
        conv_f = reduce(self.conv(stacked), 'b c h w -> b c', 'mean')
        return self.out_proj(cat((conv_f, cue_f), dim = -1))

def make_sensor_encoder(spec: SkillSpec | CommanderSpec) -> Module | None:
    if spec.dim_sensor <= 0:
        return None
    if spec.sensor_type == 'stereo_eyes':
        c = {**STEREO_CFG, **spec.sensor_cfg}
        return StereoEyesEncoder(
            eye_h = int(c['eye_h']),
            eye_w = int(c['eye_w']),
            vis_window = int(c['vis_window']),
            dim_embed = int(c['dim_embed'])
        )
    if spec.sensor_type != 'spider_eyes':
        return None
    c = {**SPIDER_CFG, **spec.sensor_cfg}
    return SpiderEyesEncoder(
        num_eyes = int(c['num_eyes']),
        eye_h = int(c['eye_h']),
        eye_w = int(c['eye_w']),
        fov = float(c['fov']),
        vis_window = int(c['vis_window']),
        dim_embed = int(c['dim_embed'])
    )

# empowerment oracle (standup)

_EMP_W: dict = {}

def _init_emp_worker(probes: np.ndarray):
    m = compile_microduck_model()
    _EMP_W.update(
        m = m,
        d = mujoco.MjData(m),
        home = m.key('STAND').ctrl[:NUM_JOINTS].copy(),
        lo = m.jnt_range[1:15, 0].copy(),
        hi = m.jnt_range[1:15, 1].copy(),
        head = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'jaw_soft'),
        probes = probes
    )

def _eval_emp_chunk(chunk: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    m, d, home, lo, hi, head, probes = (_EMP_W[k] for k in ('m', 'd', 'home', 'lo', 'hi', 'head', 'probes'))
    M, K, _ = probes.shape
    eye7 = np.eye(7)
    out = np.zeros(len(chunk), dtype = np.float32)

    for idx, (qpos, qvel) in enumerate(chunk):
        Y, valid = np.empty((M, 7)), 0
        for p_i in range(M):
            mujoco.mj_resetData(m, d)
            d.qpos[:len(qpos)] = qpos
            d.qvel[:len(qvel)] = qvel
            mujoco.mj_forward(m, d)
            xy0 = d.xpos[TRUNK_BODY, :2].copy()

            for t in range(K):
                d.ctrl[:NUM_JOINTS] = np.clip(home + probes[p_i, t], lo, hi)
                mujoco.mj_step(m, d, nstep = N_SUBSTEPS)
                if not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()):
                    break
            else:
                g = -(rearrange(d.xmat[TRUNK_BODY], '(i j) -> i j', i = 3, j = 3).T @ WORLD_UP)
                Y[valid] = np.concatenate([
                    (d.xpos[TRUNK_BODY, :2] - xy0) / 0.02,
                    [d.xpos[TRUNK_BODY, 2] / 0.02, d.xpos[head, 2] / 0.03],
                    g / 0.25
                ])
                valid += 1

        if valid >= 4:
            Yc = Y[:valid] - Y[:valid].mean(axis = 0, keepdims = True)
            sign, ld = np.linalg.slogdet(eye7 + (Yc.T @ Yc) / max(1, valid - 1))
            out[idx] = float(max(0., 0.5 * ld)) if sign > 0 else 0.

    return out

class _EmpowermentNet(Module):
    def __init__(self, dim_state: int = DIM_CORE_STATE, dim_hidden: int = 256, max_nats: float = 6.5):
        super().__init__()
        self.max_nats = max_nats
        self.state_normalizer = WelfordNormalizer(data_shape = dim_state)
        self.net = Sequential(
            Linear(dim_state, dim_hidden), SiLU(),
            Linear(dim_hidden, dim_hidden), SiLU(),
            Linear(dim_hidden, dim_hidden), SiLU(),
            Linear(dim_hidden, 1)
        )

    def forward(self, state: Tensor, *, update_normalizer: bool = False) -> Tensor:
        s = state[..., :DIM_CORE_STATE]
        self.state_normalizer.update(s) if update_normalizer else self.state_normalizer.init_stats(s)
        sn = ((s - self.state_normalizer.mean) / self.state_normalizer.std.clamp_min(0.10)).clamp(-10., 10.)
        return self.max_nats * torch.sigmoid(self.net(sn).squeeze(-1))

class EmpowermentOracle:
    def __init__(self, device: torch.device, seed: int = 0, num_workers: int = 8, max_size: int = 16_000):
        self.device = device
        self.num_workers = num_workers
        self.max_size = max_size
        self.net = _EmpowermentNet().to(device)
        self.ema = EMA(self.net, beta = 0.98, include_online_model = False, update_after_step = 0, update_every = 1).to(device)
        self.ema.ema_model.state_normalizer = self.net.state_normalizer
        self.opt = AdamW(self.net.parameters(), lr = 4e-4, weight_decay = 5e-3)

        self.s_buf = np.zeros((max_size, DIM_CORE_STATE), dtype = np.float32)
        self.v_buf = np.zeros(max_size, dtype = np.float32)
        self.ptr = 0
        self.size = 0
        self.rng = np.random.default_rng(1)
        self.pending_s: list[np.ndarray] = []
        self.pending_qq: list[tuple[np.ndarray, np.ndarray]] = []

        rng = np.random.default_rng(seed + 7)
        probes = np.zeros((20, 25, NUM_JOINTS))
        a = np.zeros((20, NUM_JOINTS))
        for t in range(25):
            a = 0.85 * a + math.sqrt(1. - 0.85 ** 2) * rng.standard_normal(a.shape) * 0.45
            probes[:, t] = np.clip(a, -1., 1.)

        self.pool = ProcessPoolExecutor(max_workers = num_workers, initializer = _init_emp_worker, initargs = (probes,))

    def record(self, states: np.ndarray, datas: list[mujoco.MjData], step_idx: int):
        if step_idx % 8 != 0:
            return
        for i, d in enumerate(datas):
            self.pending_s.append(states[i, :DIM_CORE_STATE].copy())
            self.pending_qq.append((d.qpos[:21].copy(), d.qvel[:20].copy()))

    def update(self, it: int):
        if self.pending_qq:
            max_n = 384 if it == 0 else 32
            sel = np.random.default_rng(it * 97 + len(self.pending_qq)).choice(
                len(self.pending_qq), size = min(len(self.pending_qq), max_n), replace = False
            )
            s_sel = np.stack([self.pending_s[j] for j in sel])
            qq_sel = [self.pending_qq[j] for j in sel]
            self.pending_s.clear()
            self.pending_qq.clear()

            csz = max(1, math.ceil(len(qq_sel) / self.num_workers))
            chunks = [qq_sel[i : i + csz] for i in range(0, len(qq_sel), csz)]
            vals = np.concatenate(list(self.pool.map(_eval_emp_chunk, chunks)))

            idx = (self.ptr + np.arange(len(vals))) % self.max_size
            self.s_buf[idx] = s_sel
            self.v_buf[idx] = vals
            self.ptr = (self.ptr + len(vals)) % self.max_size
            self.size = min(self.size + len(vals), self.max_size)

        if self.size < 64:
            return

        self.net.train()
        for _ in range(180 if it == 0 else 20):
            ids = self.rng.integers(0, self.size, size = min(256, self.size))
            sb = as_tensor(self.s_buf[ids], device = self.device)
            vb = as_tensor(self.v_buf[ids], device = self.device)
            loss = F.smooth_l1_loss(self.net(sb, update_normalizer = True), vb)
            self.opt.zero_grad(set_to_none = True)
            loss.backward()
            clip_grad_norm_(self.net.parameters(), 2.)
            self.opt.step()
            self.ema.update()

        if it == 0:
            self.ema.copy_params_from_model_to_ema()

    def close(self):
        self.pool.shutdown(wait = True)

# task contract & skill / commander tasks

class _TaskReward(Module):
    def __init__(self, task: Task, *, num_skills: int = 0, ema_emp: EMA | None = None):
        super().__init__()
        self.task = task
        self.num_skills = int(num_skills)
        self.ema_emp = ema_emp
        self.register_buffer('leg_idx', as_tensor(LEG_IDX, dtype = torch.long))
        self.register_buffer('head_idx', as_tensor(HEAD_IDX, dtype = torch.long))
        self.register_buffer('leg_stds', as_tensor(POSE_STDS[list(LEG_IDX)], dtype = torch.float32))

    def forward(self, s: Tensor, references = None, *, actions = None, past_actions = None, **_) -> Tensor:
        core = unpack_core(s, self.leg_idx, self.head_idx, self.leg_stds)
        r = self.task.reward(core, s, actions = actions, past_actions = past_actions, num_skills = self.num_skills)
        if exists(self.ema_emp) and self.task.emp_weight > 0.:
            with frozen(self.ema_emp.ema_model, eval = True):
                r = r + self.task.emp_weight * self.ema_emp.ema_model(s)
        return r

class Task:
    name: str = 'unnamed'
    dim_task_state: int = 0
    contact_bodies: tuple[tuple[str, str], ...] = TWO_FEET
    extra_contact_names: tuple[str, ...] = ()
    contact_bin_width: int = 5
    use_vision: bool = False
    use_stereo_vision: bool = False
    stereo_render_every: int = STEREO_CFG['render_every']
    action_scale: float | tuple[float, ...] = ACTION_SCALE
    gru_dim: int = 0
    ppo_ent_coef: float = 0.0005
    ppo_init_lstd: float | tuple[float, ...] | None = None
    ppo_max_lstd: float | tuple[float, ...] = -1.25
    ppo_ar_rho: float | tuple[float, ...] = 0.
    horizon: int = 300
    eval_horizon: int | None = None
    entry_upright_min: float = 0.
    cmd_mask: tuple[float, ...] = (1., 1., 1., 1.)
    macro_substeps: int = 1
    dim_goal: int = 4
    imag_horizon: int = 12
    warmup_steps: int = 100
    collect_steps: int = 24
    wm_updates: int = 16
    policy_updates: int = 6
    critic_updates: int = 4
    ema_decay: float = 0.96
    actor_lr: float = 3.5e-4
    init_noise: float = 0.24
    per_env_noise_scale: bool = False
    wm_jacobian_reg: float = 0.
    use_mppi: bool = False
    use_empowerment: bool = False
    emp_weight: float = 0.55
    hit_state_idx: int | None = None
    render_grid: tuple[tuple[int, str], ...] = ()

    @property
    def all_contact_names(self) -> tuple[str, ...]:
        return tuple(n for n, _ in self.contact_bodies) + tuple(self.extra_contact_names)

    @property
    def resolved_eval_horizon(self) -> int:
        return int(default(self.eval_horizon, self.horizon))

    def dim_state(self, num_skills: int = 0) -> int:
        if num_skills > 0:
            return DIM_CORE_STATE + num_skills + DIM_CMD + self.dim_goal + self.dim_task_state
        return DIM_CORE_STATE + DIM_CMD + self.dim_task_state

    @property
    def has_visual_sensor(self) -> bool:
        return bool(self.use_vision or self.use_stereo_vision)

    @property
    def visual_sensor_type(self) -> str:
        if self.use_stereo_vision:
            return 'stereo_eyes'
        return 'spider_eyes' if self.use_vision else 'none'

    @property
    def visual_sensor_dim(self) -> int:
        if self.use_stereo_vision:
            return STEREO_DIM
        return SPIDER_DIM if self.use_vision else 0

    @property
    def visual_sensor_cfg(self) -> dict:
        if self.use_stereo_vision:
            return {**STEREO_CFG, 'render_every': int(self.stereo_render_every)}
        return dict(SPIDER_CFG) if self.use_vision else {}

    def resolved_action_scale(self) -> np.ndarray:
        if isinstance(self.action_scale, (tuple, list, np.ndarray)):
            arr = np.asarray(self.action_scale, dtype = np.float64)
            assert arr.shape == (NUM_JOINTS,), f'expected {NUM_JOINTS} action scales, got {arr.shape}'
            return arr
        return np.full(NUM_JOINTS, float(self.action_scale), dtype = np.float64)

    def skill_spec(self) -> SkillSpec:
        meta = dict(joint_action_scale = [float(x) for x in self.action_scale]) if isinstance(self.action_scale, (tuple, list, np.ndarray)) else {}
        return SkillSpec(
            name = self.name,
            robot = 'microduck',
            dim_proprio = DIM_PROPRIO,
            dim_action = NUM_JOINTS,
            dim_cmd = DIM_CMD,
            gru_dim = int(self.gru_dim),
            proprio_scale = MICRODUCK_PROPRIO_SCALE,
            cmd_mask = self.cmd_mask,
            contact_bodies = self.all_contact_names,
            entry_upright_min = self.entry_upright_min,
            sensor_type = self.visual_sensor_type,
            dim_sensor = self.visual_sensor_dim,
            sensor_cfg = self.visual_sensor_cfg,
            metadata = meta
        )

    def commander_spec(self, bank: SkillBank, skill_hashes: dict[str, str]) -> CommanderSpec:
        return CommanderSpec(
            name = self.name,
            robot = 'microduck',
            skill_names = tuple(bank.names),
            dim_proprio = DIM_PROPRIO,
            dim_action = NUM_JOINTS,
            dim_cmd = DIM_CMD,
            dim_goal = self.dim_goal,
            macro_substeps = self.macro_substeps,
            proprio_scale = MICRODUCK_PROPRIO_SCALE,
            sensor_type = self.visual_sensor_type,
            dim_sensor = self.visual_sensor_dim,
            sensor_cfg = self.visual_sensor_cfg,
            skill_hashes = dict(skill_hashes)
        )

    def build_spec(self, spec: mujoco.MjSpec):
        pass

    def compile_model(self) -> mujoco.MjModel:
        return compile_microduck_model(
            use_vision = self.use_vision,
            use_stereo_vision = self.use_stereo_vision,
            build_spec = self.build_spec
        )

    def apply_action(self, d: mujoco.MjData, low_act: np.ndarray, h: SimpleNamespace, action_scale: np.ndarray, *, env_idx: int = 0):
        d.ctrl[:NUM_JOINTS] = np.clip(h.home_ctrl + action_scale * low_act, h.jnt_lo, h.jnt_hi)

    def reset_env(self, model, d, rng, *, env_idx: int = 0, eval_mode: bool = False) -> np.ndarray:
        raise NotImplementedError

    def step_sim(self, model, d, sim_step: int, rng, *, env_idx: int = 0, eval_mode: bool = False):
        pass

    def update_cmd(self, model, d, cmd: np.ndarray, sim_step: int, rng, *, env_idx: int = 0, eval_mode: bool = False) -> np.ndarray:
        return cmd

    def is_discontinuity(self, step_idx: int) -> bool:
        return False

    def extract_task_state(self, model, d) -> np.ndarray:
        return np.zeros(0, dtype = np.float32)

    def extract_extra_contacts(self, model, d) -> np.ndarray:
        return np.zeros(len(self.extra_contact_names), dtype = np.float32)

    def is_hit(self, model, d) -> bool:
        return False

    def terminate(self, next_states: Tensor, references = None) -> Tensor | None:
        return None

    def should_early_terminate(self, env_idx: int, next_state: np.ndarray, *, eval_mode: bool = False) -> bool:
        return False

    def is_converged(self, metrics: dict) -> bool:
        return False

    def on_progress(self, frac: float):
        pass

    def num_scheduled_events(self, env_idx: int) -> int:
        return 0

    def reward(self, c: SimpleNamespace, s: Tensor, **kwargs) -> Tensor:
        raise NotImplementedError

    def make_reward(self, *, num_skills: int = 0, ema_emp: EMA | None = None) -> Module:
        return _TaskReward(self, num_skills = num_skills, ema_emp = ema_emp)

    def format_tile(self, env_idx: int, label: str, d, stats: dict) -> tuple[str, tuple[int, int, int]]:
        h_cm = d.xpos[TRUNK_BODY, 2] * 100.
        d_cm = stats['xy_drift'][env_idx] * 100.
        return f'{label} [h={h_cm:.1f}cm d={d_cm:.0f}cm]', (110, 240, 165)

    def make_eval_metrics(self, episodes: list[dict], skill_names: list[str] | None = None) -> dict:
        return dict(mean_upright = round(float(np.mean([e['mean_up'] for e in episodes])), 3))

class BallTask(Task):
    dim_task_state = 13
    use_vision = True
    hit_state_idx = 9

    def __init__(self):
        self._ball: SimpleNamespace | None = None

    def build_spec(self, spec: mujoco.MjSpec):
        add_dodgeball(spec)

    def _get_ball(self, model: mujoco.MjModel) -> SimpleNamespace:
        if not exists(self._ball):
            self._ball = resolve_ball_ids(model)
        return self._ball

    def _park_ball(self, model: mujoco.MjModel, d: mujoco.MjData):
        b = self._get_ball(model)
        d.qpos[b.qpos_adr : b.qpos_adr + 7] = [25., 25., 0.06, 1., 0., 0., 0.]
        d.qvel[b.dof_adr : b.dof_adr + 6] = 0.

    def extract_task_state(self, model, d) -> np.ndarray:
        return extract_ball_state(model, d, self._get_ball(model))

    def is_hit(self, model, d) -> bool:
        return ball_hit_and_min_d(model, d, self._get_ball(model))[0] > 0.5

# higher-level gauntlet commander (walk + 360-deg dodgeball + fall recovery)

class GauntletTask(BallTask):
    name = 'gauntlet'
    default_skills = ('gait', 'standup', 'dodge')
    macro_substeps, horizon, imag_horizon = 5, 90, 8
    warmup_steps, collect_steps, wm_updates, policy_updates = 48, 20, 12, 4
    actor_lr, init_noise = 3e-4, 0.55
    render_grid = ((0, 'WALK+DODGE'), (1, 'PRONE→GAUNTLET'), (2, 'SIDE→GAUNTLET'), (3, '360° REAR BLITZ'))

    def __init__(self):
        super().__init__()
        self._fallen: dict[str, list[np.ndarray]] | None = None
        self._scheds: dict[int, list[tuple[int, float | None]]] = {}
        self._last_launch: dict[int, int] = {}

    def format_tile(self, env_idx: int, label: str, d, stats: dict) -> tuple[str, tuple[int, int, int]]:
        si = int(stats['sk_ids'][env_idx])
        dx = d.xpos[TRUNK_BODY, 0] - stats['xy0'][env_idx, 0]
        return f'{label} [{stats["skill_names"][si].upper()}] x={dx:+.2f}m', SKILL_COLORS[si % len(SKILL_COLORS)]

    def reset_env(self, model, d, rng, *, env_idx = 0, eval_mode = False) -> np.ndarray:
        if not exists(self._fallen):
            self._fallen = build_pose_bank(model, on_reset = self._park_ball, full = False)
        stand = model.key('STAND')
        d.qpos[:21], d.qvel[:], fallen = stand.qpos[:21], 0., False

        if eval_mode:
            mode = env_idx % 4
            if mode in (1, 2):
                d.qpos[:21], fallen = self._fallen['prone' if mode == 1 else 'side'][0], True
                sched = [(175, 0.), (325, math.pi)] if mode == 1 else [(185, 0.5 * math.pi), (335, 1.5 * math.pi)]
            else:
                sched = (
                    [(75, math.pi), (215, 1.5 * math.pi), (345, 0.5 * math.pi)]
                    if mode == 3 else [(80, 0.), (225, 0.35 * math.pi), (355, math.pi)]
                )
        else:
            u = rng.random()
            if u < 0.28:
                p = str(rng.choice(['sitting', 'prone', 'side', 'supine'], p = [0.25, 0.30, 0.25, 0.20]))
                d.qpos[:21], fallen = self._fallen[p][int(rng.integers(0, len(self._fallen[p])))], True
                sched = [(int(rng.integers(150, 210)), None), (int(rng.integers(300, 370)), None)]
            elif u < 0.38:
                sched = []
            else:
                t1 = int(rng.integers(55, 110))
                t2 = t1 + int(rng.integers(125, 165))
                sched = [(t1, None), (t2, None), (t2 + int(rng.integers(125, 165)), None)]

            if fallen:
                reset_pose(model, d, d.qpos[:21].copy(), rng, joint_noise = 0.06, vel_noise = 0.)
            else:
                reset_standing(model, d, rng, tilt_noise = 0.08, joint_noise = 0.06)

        d.ctrl[:NUM_JOINTS] = d.qpos[7:21].copy() if fallen else stand.ctrl[:NUM_JOINTS]
        self._park_ball(model, d)
        self._scheds[env_idx], self._last_launch[env_idx] = sched, -999
        return np.array([0.85, 0., 0., 0.], dtype = np.float32)

    def step_sim(self, model, d, sim_step, rng, *, env_idx = 0, eval_mode = False):
        for t_launch, az in self._scheds.get(env_idx, ()):
            if sim_step == t_launch:
                launch_ball(
                    model, d, self._get_ball(model), rng,
                    az = az, dist_range = (1.30, 1.55), ft_range = (0.78, 0.92), tz_range = (0.12, 0.22), lead = 0.75
                )
                self._last_launch[env_idx] = sim_step
                return
        if self._last_launch.get(env_idx, -999) >= 0 and sim_step - self._last_launch[env_idx] == 75:
            self._park_ball(model, d)

    def num_scheduled_events(self, env_idx: int) -> int:
        return len(self._scheds.get(env_idx, ()))

    def reward(self, c, s, *, actions = None, past_actions = None, num_skills = 3, **_) -> Tensor:
        goal_off = DIM_CORE_STATE + num_skills + DIM_CMD
        task_off = goal_off + self.dim_goal
        goal, ts = s[..., goal_off:task_off], s[..., task_off:]
        threat, miss_d, v_perp = ball_threat(ts[..., 0:2], ts[..., 3:5], c.lin_xy, ts[..., 6])
        stand = torch.sigmoid((c.upright - 0.82) * 16.) * torch.sigmoid((c.trunk_h - 0.095) * 65.)
        safe = (1. - threat).clamp(0., 1.)

        r_up = (
            2.2 * ((c.upright + 0.15) / 1.15).clamp(0., 1.) + 2.4 * (c.trunk_h / 0.115).clamp(0., 1.)
            + (c.head_z / 0.230).clamp(0., 1.) + 2. * stand - 2.5 * (1. - c.upright).square()
            - 160. * F.relu(c.trunk_h - 0.120).square()
        )
        ang_xy = c.ang[..., :2]
        ang_xy_sq = einsum(ang_xy, ang_xy, '... d, ... d -> ...')
        cmd_x = goal[..., 0].clamp(-0.3, 1.) * GAIT_VX_SCALE
        cmd_w = goal[..., 2].clamp(-1., 1.) * GAIT_WZ_SCALE
        r_walk = stand * safe * (
            6.5 * (torch.exp(-(c.vx - cmd_x).square() / 0.025) - torch.exp(-cmd_x.square() / 0.025))
            + 2.8 * torch.tanh(c.vx / 0.35)
            - 1.4 * (c.ang[..., 2] - cmd_w).square()
            - 0.8 * c.vy.square()
            - 0.4 * c.vz.square()
            - 0.15 * ang_xy_sq
        )
        r_dodge = (
            -110. * ts[..., 9]
            - 14. * threat * F.relu(0.26 - ts[..., 6]).square() / (0.26 ** 2)
            + stand * threat * (
                16. * (miss_d / 0.26).clamp(0., 1.)
                + 4. * ((ts[..., 6] - 0.08) / 0.22).clamp(0., 1.)
                + 5. * (v_perp / 0.22).clamp(0., 1.)
            )
        )
        r_smooth = 0.
        if exists(actions) and exists(past_actions) and past_actions.shape[1] >= 1:
            seq = cat((past_actions[:, -1:], actions), dim = 1)[:, :, num_skills : num_skills + DIM_CMD]
            r_smooth = -0.15 * reduce((seq[:, 1:] - seq[:, :-1]).square(), '... d -> ...', 'mean')
        return (r_up + r_walk + r_dodge + r_smooth) * 0.25

    def make_eval_metrics(self, episodes: list[dict], skill_names: list[str] | None = None) -> dict:
        names = skill_names or list(self.default_skills)
        x_m, up_m, end_up = (float(np.mean([e[k] for e in episodes])) for k in ('x_disp', 'mean_up', 'end_up'))
        throws, hits = sum(e['throws'] for e in episodes), sum(e['hit_events'] for e in episodes)
        dodge_r = max(0., 1. - hits / max(1, throws))
        fallen = [e for e in episodes if e['started_fallen']]
        rec_r = float(np.mean([1. if e['recovered'] else 0. for e in fallen])) if fallen else 1.
        counts = np.sum([e['skill_counts'] for e in episodes], axis = 0).astype(np.float64)
        probs = counts / max(1., counts.sum())
        ent = float(-np.sum(probs * np.log(probs + 1e-12)) / max(1e-6, math.log(len(names))))
        score = 0.65 * min(1.5, max(0., x_m)) + 0.90 * dodge_r + 0.70 * rec_r + 0.35 * up_m + 0.35 * ent
        return dict(
            mean_x_m = round(x_m, 3), dodge_clean_rate = round(dodge_r, 3), hit_events = int(hits), throws = int(throws),
            recovery_rate = round(rec_r, 3), mean_upright = round(up_m, 3), end_upright = round(end_up, 3),
            skill_entropy = round(ent, 3), skill_pct = {n: round(float(p * 100.), 1) for n, p in zip(names, probs)},
            primary_score = round(score, 3)
        )

# skills auto-discovered from microduck_skills/

sys.modules.setdefault('train_microduck_skill', sys.modules[__name__])
from microduck_skills import TaskRegistry

TASKS: dict[str, type[Task]] = TaskRegistry()
COMMANDERS: dict[str, type[Task]] = dict(gauntlet = GauntletTask)

def resolve_task(spec: str, registry: dict[str, type[Task]], **kwargs) -> Task:
    """Resolve a registered task name or external plug-in (`module:Class` or `file.py:Class`)."""
    if ':' in spec:
        mod_ref, cls_name = spec.split(':', 1)
        if mod_ref.endswith('.py'):
            p = Path(mod_ref).resolve()
            mspec = importlib.util.spec_from_file_location(p.stem, p)
            mod = importlib.util.module_from_spec(mspec)
            mspec.loader.exec_module(mod)
        else:
            mod = importlib.import_module(mod_ref)
        return getattr(mod, cls_name)(**kwargs)
    assert spec in registry, f'unknown task {spec!r}; available: {sorted(registry)} (or pass module:Class or file.py:Class)'
    return registry[spec](**kwargs)

# unified vectorized environment, deploy runner & evaluator

class PhysicsDR:
    """Per-episode log-uniform MuJoCo friction, mass/inertia, and servo-gain randomization."""

    def __init__(self, model: mujoco.MjModel, scale: float = 0.):
        self.scale = float(max(0., scale))
        self.base = (
            model.geom_friction.copy(),
            model.body_mass.copy(),
            model.body_inertia.copy(),
            model.actuator_gainprm[:, 0].copy()
        ) if self.scale > 0. else None

    def apply(self, model: mujoco.MjModel, data: mujoco.MjData, rng):
        if not exists(self.base):
            return
        fric, mass, inertia, gain = self.base
        f_sc, m_sc, kp_sc = np.exp(rng.uniform(-1., 1., 3) * (1.6 * self.scale, self.scale, self.scale))
        model.geom_friction[:] = fric * f_sc
        model.body_mass[1:] = mass[1:] * m_sc
        model.body_inertia[1:] = inertia[1:] * m_sc
        model.actuator_gainprm[:, 0] = gain * kp_sc
        model.actuator_biasprm[:, 1] = -model.actuator_gainprm[:, 0]
        mujoco.mj_setConst(model, data)

class MicroDuckEnvs:
    """Vectorized MuJoCo environment for both low-level skills (bank=None) and commanders (bank=SkillBank)."""

    def __init__(
        self,
        model: mujoco.MjModel,
        task: Task,
        *,
        bank: SkillBank | None = None,
        num_envs: int = 16,
        seed: int = 0,
        eval_mode: bool = False,
        cam_rig: SpiderEyesRig | None = None,
        phys_dr: float = 0.
    ):
        assert not exists(bank) or bank.batch_size == num_envs
        self.model = model
        self.task = task
        self.bank = bank
        self.num_envs = int(num_envs)
        self.eval_mode = bool(eval_mode)
        self.h = resolve_handles(model)
        self.action_scale = task.resolved_action_scale()

        self.num_skills = bank.num_skills if exists(bank) else 0
        self.dim_state = task.dim_state(self.num_skills)
        self.num_contacts = len(task.all_contact_names)
        self._n_floor = len(task.contact_bodies)
        self._body_ch = {
            int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b)): ch
            for ch, (_, b) in enumerate(task.contact_bodies)
        }

        self._phys_dr = PhysicsDR(model, 0. if eval_mode else phys_dr)
        self.models = [task.compile_model() for _ in range(self.num_envs)] if self._phys_dr.scale > 0. else [model] * self.num_envs

        self.datas = [mujoco.MjData(self.models[i]) for i in range(self.num_envs)]
        self.rngs = [np.random.default_rng(seed + i * 1009) for i in range(self.num_envs)]
        self.steps = np.zeros(self.num_envs, dtype = np.int64)
        self.sim_steps = np.zeros(self.num_envs, dtype = np.int64)
        self.cmds = np.zeros((self.num_envs, task.dim_goal if exists(bank) else DIM_CMD), dtype = np.float32)
        self.states = np.zeros((self.num_envs, self.dim_state), dtype = np.float32)
        self.contacts = np.zeros((self.num_envs, self.num_contacts), dtype = np.float32)
        self._vbuf = np.zeros(6, dtype = np.float64)

        self.sensors = np.zeros((self.num_envs, task.visual_sensor_dim), dtype = np.float32) if task.has_visual_sensor else None
        if exists(cam_rig):
            self.cam_rig = cam_rig
        elif task.use_stereo_vision:
            self.cam_rig = StereoEyesRig(model, self.num_envs, render_every = task.stereo_render_every)
        elif task.use_vision:
            self.cam_rig = SpiderEyesRig(model, self.num_envs, {'ball_geom': BALL_RGBA})
        else:
            self.cam_rig = None
        self._cam_tick = 0

        self.reset_all()

    def _contacts(self, d: mujoco.MjData) -> np.ndarray:
        out = np.zeros(self.num_contacts, dtype = np.float32)
        fg = self.h.floor_geom
        for ci in range(d.ncon):
            g1, g2 = int(d.contact[ci].geom1), int(d.contact[ci].geom2)
            if fg in (g1, g2):
                ch = self._body_ch.get(int(self.model.geom_bodyid[g2 if g1 == fg else g1]))
                if exists(ch):
                    out[ch] = 1.
        if self.num_contacts > self._n_floor:
            out[self._n_floor:] = self.task.extract_extra_contacts(self.model, d)
        return out

    def _pack_all(self, hit_override: np.ndarray | None = None) -> np.ndarray:
        fb = self.bank.feedback().detach().cpu().numpy() if exists(self.bank) else None
        out = np.empty((self.num_envs, self.dim_state), dtype = np.float32)

        for i, d in enumerate(self.datas):
            core = extract_core_state(self.model, d, self.h, self._vbuf)
            extra = self.task.extract_task_state(self.model, d)
            if exists(hit_override) and exists(self.task.hit_state_idx) and hit_override[i] > 0.5:
                extra = extra.copy()
                extra[self.task.hit_state_idx] = 1.

            parts = [core, fb[i], self.cmds[i]] if exists(fb) else [core, self.cmds[i]]
            if extra.size > 0:
                parts.append(extra)
            out[i] = np.concatenate(parts).astype(np.float32)

        return out

    def reset_one(self, i: int):
        m_i, d = self.models[i], self.datas[i]
        self._phys_dr.apply(m_i, d, self.rngs[i])
        mujoco.mj_resetData(m_i, d)
        cmd = self.task.reset_env(m_i, d, self.rngs[i], env_idx = i, eval_mode = self.eval_mode)
        self.cmds[i] = np.asarray(cmd, dtype = np.float32)[:self.cmds.shape[1]]
        mujoco.mj_forward(m_i, d)
        self.steps[i] = 0
        self.sim_steps[i] = 0
        self.contacts[i] = self._contacts(d)

    def reset_all(self):
        if exists(self.bank):
            self.bank.reset()
        for i in range(self.num_envs):
            self.reset_one(i)
        self.states[:] = self._pack_all()
        if exists(self.cam_rig):
            self.sensors[:] = self.cam_rig.render(self.datas)

    @torch.no_grad()
    def step(
        self,
        actions: Tensor | np.ndarray,
        *,
        commander: SkillCommander | None = None,
        auto_reset: bool = True,
        on_substep = None
    ):
        ep_h = self.task.resolved_eval_horizon if self.eval_mode else self.task.horizon
        decision = commander.decode(as_tensor(actions, device = self.bank.device)) if exists(self.bank) else None
        n_sub = self.task.macro_substeps if exists(self.bank) else 1

        next_c = np.zeros_like(self.contacts)
        hit_any = np.zeros(self.num_envs, dtype = np.float32)
        nonfinite = np.zeros(self.num_envs, dtype = bool)

        for sub in range(n_sub):
            if exists(self.bank):
                prop = np.stack([extract_core_state(self.model, d, self.h, self._vbuf)[:DIM_PROPRIO] for d in self.datas], 0)
                sens = {self.task.visual_sensor_type: self.sensors} if exists(self.sensors) else None
                low_act = self.bank.step_decision(
                    as_tensor(prop, device = self.bank.device),
                    decision,
                    sensors = sens,
                    routing = commander.spec.routing
                ).cpu().numpy()
            else:
                low_act = np.clip(np.asarray(actions, dtype = np.float32), -1., 1.)

            for i, d in enumerate(self.datas):
                m_i = self.models[i]
                self.task.step_sim(m_i, d, int(self.sim_steps[i]), self.rngs[i], env_idx = i, eval_mode = self.eval_mode)
                self.task.apply_action(d, low_act[i], self.h, self.action_scale, env_idx = i)
                for _ in range(N_SUBSTEPS):
                    mujoco.mj_step(m_i, d, nstep = 1)
                    if not exists(self.bank):
                        next_c[i] = np.maximum(next_c[i], self._contacts(d))
                    if self.task.is_hit(m_i, d):
                        hit_any[i] = 1.
                self.sim_steps[i] += 1
                if not exists(self.bank):
                    self.cmds[i] = np.asarray(
                        self.task.update_cmd(m_i, d, self.cmds[i], int(self.sim_steps[i]), self.rngs[i], env_idx = i, eval_mode = self.eval_mode),
                        dtype = np.float32
                    )[:self.cmds.shape[1]]
                if not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()):
                    nonfinite[i] = True

            if exists(self.cam_rig):
                self._cam_tick += 1
                re = getattr(self.cam_rig, 'render_every', 1)
                if re <= 1 or (self._cam_tick % re == 0):
                    self.sensors[:] = self.cam_rig.render(self.datas)
            if exists(on_substep):
                on_substep(sub, decision, hit_any)

        self.steps += 1
        next_states = self._pack_all(hit_override = hit_any if exists(self.bank) else None)
        next_states[nonfinite] = self.states[nonfinite]

        terms = nonfinite.copy()
        t_val = self.task.terminate(torch.from_numpy(next_states))
        if exists(t_val):
            terms |= (t_val.numpy() > 0.5)
        for i in range(self.num_envs):
            if not terms[i] and self.task.should_early_terminate(i, next_states[i], eval_mode = self.eval_mode):
                terms[i] = True

        truncs = (~terms) & (self.steps >= ep_h)
        done = terms | truncs
        next_sensors = self.sensors.copy() if exists(self.sensors) else None

        if auto_reset and done.any():
            for i in np.flatnonzero(done):
                self.reset_one(int(i))
            if exists(self.bank):
                self.bank.reset(as_tensor(done, dtype = torch.bool, device = self.bank.device))
            self.states[:] = self._pack_all()
            if exists(self.cam_rig):
                self._cam_tick += 1
                self.sensors[:] = self.cam_rig.render(self.datas)
        else:
            self.states[:] = next_states
            self.contacts[:] = next_c

        return next_states, next_sensors, next_c, hit_any, terms, truncs

def pack_obs(states: Tensor, sensors: Tensor | None, n_extra: int) -> Tensor:
    base = cat((states[..., :DIM_PROPRIO], states[..., DIM_CORE_STATE : DIM_CORE_STATE + n_extra]), dim = -1)
    return cat((base, sensors), dim = -1) if exists(sensors) else base

class DeployRunner:
    def __init__(
        self,
        policy: SkillActor | SkillCommander,
        n_extra: int,
        batch_size: int,
        device: torch.device,
        *,
        noise: float = 0.,
        ar_rho: float = 0.85,
        per_env_scale: bool = False
    ):
        self.policy = policy
        self.n_extra = n_extra
        self.batch_size = batch_size
        self.device = device
        self.noise = float(noise)
        self.ar_rho = float(ar_rho)
        self.is_cmd = isinstance(policy, SkillCommander)
        self.is_rec = bool(getattr(policy, 'is_recurrent', False))
        self.obs_cache = None
        self.action_cache = policy.action_history.init_cache(batch_size, device = device)
        self.h = policy.init_hidden(batch_size, device = device) if self.is_rec else None
        self.ar_noise = torch.zeros((batch_size, policy.dim_action), device = device)
        self.env_scale = (
            torch.linspace(0.20, 1., batch_size, device = device).unsqueeze(-1)
            if (per_env_scale and batch_size > 1) else torch.ones((1, 1), device = device)
        )

    def reset(self, done: Tensor | None = None):
        if not exists(done):
            done = torch.ones(self.batch_size, dtype = torch.bool, device = self.device)
        self.obs_cache = self.policy.obs_history.reset(self.obs_cache, done)
        self.action_cache = self.policy.action_history.reset(self.action_cache, done)
        if exists(self.h):
            self.h[:, done] = 0.
        self.ar_noise[done] = 0.

    @torch.no_grad()
    def __call__(self, states: Tensor, sensors: Tensor | None = None, *, random: bool = False) -> Tensor:
        obs_w, self.obs_cache = self.policy.obs_history.step(pack_obs(states, sensors, self.n_extra), self.obs_cache)
        past_act = self.policy.action_history.read(self.action_cache)

        if random or self.noise > 0.:
            scale = math.sqrt(max(1e-6, 1. - self.ar_rho ** 2))
            self.ar_noise = self.ar_rho * self.ar_noise + scale * torch.randn_like(self.ar_noise)

        if random:
            act = self.ar_noise * (0.9 if self.is_cmd else (0.38 * self.env_scale))
        else:
            feat = cat((rearrange(obs_w, 'b w d -> b (w d)'), rearrange(past_act, 'b w d -> b (w d)')), dim = -1)
            if self.is_rec:
                act, self.h = self.policy.step_hidden(feat, self.h)
            else:
                act = self.policy(feat)
            if self.noise > 0.:
                act = act + self.ar_noise * (self.noise * self.env_scale)

        if self.is_cmd:
            k, lb = self.policy.num_skills, self.policy.spec.logit_bound
            act = cat((act[..., :k].clamp(-lb, lb), act[..., k:].clamp(-1., 1.)), dim = -1)
        else:
            act = act.clamp(-1., 1.)

        self.action_cache = self.policy.action_history.push(act, self.action_cache)
        return act

@torch.no_grad()
def wm_mppi(
    world_model: WorldModel,
    reward_fn: Module,
    critic: Critic,
    states: Tensor,
    base_action: Tensor,
    *,
    num_samples: int = 48,
    horizon: int = 16,
    noise_std: float = 0.28
) -> Tensor:
    N, A = base_action.shape
    dev = states.device
    eps = torch.randn((N, num_samples, horizon, A), device = dev) * noise_std
    smooth = torch.empty_like(eps)
    smooth[:, :, 0] = eps[:, :, 0]
    for t in range(1, horizon):
        smooth[:, :, t] = 0.80 * smooth[:, :, t - 1] + 0.60 * eps[:, :, t]
    smooth[:, 0] = 0.

    cand = (rearrange(base_action, 'b a -> b 1 1 a') + smooth).clamp(-1., 1.)
    s = repeat(states, 'b d -> (b s) d', s = num_samples)
    total_ret = torch.zeros(N * num_samples, device = dev)
    disc = 1.

    with temp_eval(world_model), temp_eval(reward_fn), temp_eval(critic):
        for t in range(horizon):
            s = world_model(s, rearrange(cand[:, :, t], 'b s a -> (b s) a')).state
            total_ret = total_ret + disc * reward_fn(rearrange(s, 'bs d -> bs 1 d')).squeeze(-1)
            disc *= 0.99
        total_ret = total_ret + disc * critic(s).squeeze(-1)

    ret = rearrange(total_ret, '(b s) -> b s', b = N)
    weights = torch.softmax((ret - reduce(ret, 'b s -> b 1', 'max')) / 0.45, dim = -1)
    return einsum(weights, cand[:, :, 0], 'b s, b s a -> b a').clamp(-1., 1.)

def _render_tile(ren, mcam, d, text: str, color: tuple[int, int, int], sensor_hwc = None) -> np.ndarray:
    mcam.lookat[0] = float(d.xpos[TRUNK_BODY, 0])
    mcam.lookat[1] = float(d.xpos[TRUNK_BODY, 1])
    ren.update_scene(d, camera = mcam)
    pil = Image.fromarray(ren.render().copy())
    draw = ImageDraw.Draw(pil)
    draw.rectangle([0, 0, pil.width, 22], fill = (14, 17, 25))
    draw.text((6, 4), text, fill = color)

    if exists(sensor_hwc):
        sh, sw = sensor_hwc.shape[:2]
        if sw == STEREO_W and sh == STEREO_H:
            strip = Image.fromarray(np.clip(sensor_hwc * 255. + 0.5, 0, 255).astype(np.uint8)).resize((128, 48), Image.NEAREST)
            pil.paste(strip, (8, pil.height - 52))
            draw.rectangle([7, pil.height - 53, 136, pil.height - 4], outline = (80, 220, 230))
        else:
            strip = Image.fromarray(np.clip(sensor_hwc * 255. + 0.5, 0, 255).astype(np.uint8)).resize((240, 28), Image.NEAREST)
            pil.paste(strip, (40, pil.height - 32))
            draw.rectangle([39, pil.height - 33, 280, pil.height - 4], outline = (80, 220, 230))
    return np.asarray(pil)

def _save_video(frames: list[np.ndarray], path: Path):
    if not frames:
        return
    path.parent.mkdir(parents = True, exist_ok = True)
    imageio.mimsave(path, frames + [frames[-1]] * 8, fps = 25)
    idxs = np.linspace(0, len(frames) - 1, min(6, len(frames))).round().astype(int)
    Image.fromarray(np.concatenate([frames[i] for i in idxs], axis = 1)).save(path.with_name('filmstrip.png'))

@torch.no_grad()
def evaluate_policy(
    model: mujoco.MjModel,
    task: Task,
    policy: SkillActor | SkillCommander,
    device: torch.device,
    *,
    skills_root: str | Path | None = None,
    num_episodes: int = 8,
    cam_rig: SpiderEyesRig | None = None,
    render_path: Path | None = None,
    seed: int = 91_000
) -> dict:
    is_cmd = isinstance(policy, SkillCommander)
    bank = (
        SkillBank.from_folder(
            skills_root, list(policy.spec.skill_names),
            batch_size = num_episodes, device = device, sensor_encoder_factory = make_sensor_encoder
        )
        if is_cmd else None
    )
    envs = MicroDuckEnvs(model, task, bank = bank, num_envs = num_episodes, seed = seed, eval_mode = True, cam_rig = cam_rig)
    n_extra = (policy.dim_feedback + policy.dim_goal) if is_cmd else DIM_CMD
    runner = DeployRunner(policy, n_extra, num_episodes, device)

    alive = np.ones(num_episodes, dtype = bool)
    started_fallen = np.array([(-envs.states[i, 2] < 0.70) for i in range(num_episodes)], dtype = bool)
    recovered = np.zeros(num_episodes, dtype = bool)
    in_hit = np.zeros(num_episodes, dtype = bool)

    steps = np.zeros(num_episodes, dtype = np.int64)
    hits = np.zeros(num_episodes, dtype = np.int64)
    hit_events = np.zeros(num_episodes, dtype = np.int64)
    throws = np.array([task.num_scheduled_events(i) for i in range(num_episodes)], dtype = np.int64)
    skill_counts = np.zeros((num_episodes, max(1, envs.num_skills)), dtype = np.int64)

    up_sums = np.zeros(num_episodes)
    end_ups = np.zeros(num_episodes)
    end_hs = np.zeros(num_episodes)
    end_hds = np.zeros(num_episodes)
    peak_hs = np.zeros(num_episodes)
    x_disp = np.zeros(num_episodes)
    xy_drift = np.zeros(num_episodes)
    max_xy = np.zeros(num_episodes)
    xy0 = np.array([d.xpos[TRUNK_BODY, :2].copy() for d in envs.datas])
    prev_yaw = np.array([yaw_from_quat(d.qpos[3:7]) for d in envs.datas])
    yaw_accum = np.zeros(num_episodes)

    grid = task.render_grid if (len(task.render_grid) == 4 and num_episodes > max(i for i, _ in task.render_grid)) else ()
    ren = mujoco.Renderer(model, height = 224 if grid else 420, width = 320 if grid else 640) if exists(render_path) else None
    mcam = mujoco.MjvCamera() if exists(render_path) else None
    if exists(mcam):
        mcam.type = mujoco.mjtCamera.mjCAMERA_FREE
        mcam.distance = 1.15 if (is_cmd or not grid) else 1.05
        mcam.azimuth, mcam.elevation = 135., -22.
        mcam.lookat[:] = [0., 0., 0.14]
    frames: list[np.ndarray] = []

    def capture(step_i: int, dec = None):
        if not exists(ren) or step_i % 2 != 0:
            return
        hwc = envs.cam_rig.last_hwc if (exists(envs.cam_rig) and exists(envs.cam_rig.last_hwc)) else None
        if grid:
            tile_stats = dict(
                alive = alive,
                hits = hits,
                xy0 = xy0,
                xy_drift = xy_drift,
                yaw_accum = yaw_accum,
                sk_ids = dec.skill_ids.detach().cpu().numpy() if exists(dec) else None,
                skill_names = bank.names if exists(bank) else ()
            )
            tiles = []
            for gi, lbl in grid:
                txt, col = task.format_tile(gi, lbl, envs.datas[gi], tile_stats)
                tiles.append(_render_tile(ren, mcam, envs.datas[gi], txt, col, hwc[gi] if exists(hwc) else None))
            frames.append(np.concatenate([np.concatenate(tiles[:2], axis = 1), np.concatenate(tiles[2:4], axis = 1)], axis = 0))
        else:
            title = f'MicroDuck: {task.name}  |  t={step_i * STEP_DT:4.2f}s'
            frames.append(_render_tile(ren, mcam, envs.datas[0], title, (225, 235, 245), hwc[0] if exists(hwc) else None))

    with temp_eval(policy):
        for st in range(task.resolved_eval_horizon):
            if not alive.any():
                break
            sens_t = as_tensor(envs.sensors, device = device) if exists(envs.sensors) else None
            act = runner(as_tensor(envs.states, device = device), sens_t)
            sk_np = policy.decode(act).skill_ids.detach().cpu().numpy() if is_cmd else None

            on_sub = (lambda sub, dec, _: capture(st * task.macro_substeps + sub, dec)) if is_cmd else None
            ns, _, _, hit_any, terms, truncs = envs.step(
                act if is_cmd else act.cpu().numpy(),
                commander = policy if is_cmd else None,
                auto_reset = False,
                on_substep = on_sub
            )

            for i in np.flatnonzero(alive):
                steps[i] += 1
                up_i, h_i, hd_i = float(-ns[i, 2]), float(ns[i, 37]), float(ns[i, 46])
                up_sums[i] += up_i
                end_ups[i], end_hs[i], end_hds[i] = up_i, h_i, hd_i
                peak_hs[i] = max(peak_hs[i], h_i)
                x_disp[i] = float(envs.datas[i].xpos[TRUNK_BODY, 0] - xy0[i, 0])
                dxy = float(np.linalg.norm(envs.datas[i].xpos[TRUNK_BODY, :2] - xy0[i]))
                xy_drift[i], max_xy[i] = dxy, max(max_xy[i], dxy)
                cur_yaw = yaw_from_quat(envs.datas[i].qpos[3:7])
                dyaw = ((cur_yaw - prev_yaw[i] + math.pi) % (2. * math.pi)) - math.pi
                prev_yaw[i] = cur_yaw
                yaw_accum[i] += dyaw * (1. if envs.cmds[i, 0] >= 0. else -1.)

                if is_cmd:
                    skill_counts[i, int(sk_np[i])] += 1
                    if started_fallen[i] and up_i >= 0.88 and h_i >= 0.098:
                        recovered[i] = True
                if hit_any[i] > 0.5:
                    hits[i] += 1
                    if not in_hit[i]:
                        hit_events[i] += 1
                in_hit[i] = bool(hit_any[i] > 0.5)

                if not is_cmd and (terms[i] or truncs[i]):
                    alive[i] = False

            if not is_cmd:
                capture(st)

    if exists(ren):
        ren.close()
        _save_video(frames, render_path)

    episodes = [
        dict(
            steps = int(steps[i]),
            mean_up = float(up_sums[i] / max(1, steps[i])),
            end_up = float(end_ups[i]),
            end_h = float(end_hs[i]),
            end_hd = float(end_hds[i]),
            peak_h = float(peak_hs[i]),
            x_disp = float(x_disp[i]),
            xy_drift = float(xy_drift[i]),
            max_xy_drift = float(max_xy[i]),
            yaw_turns = float(yaw_accum[i] / (2. * math.pi)),
            hits = int(hits[i]),
            hit_events = int(hit_events[i]),
            throws = int(throws[i]),
            started_fallen = bool(started_fallen[i]),
            recovered = bool(recovered[i]),
            skill_counts = skill_counts[i].tolist()
        )
        for i in range(num_episodes)
    ]
    return task.make_eval_metrics(episodes, bank.names if exists(bank) else None)

# unified trainers (wm-bptt & ppo/cotrain)

def _fit_cam(cam, opt, buf, n_steps: int, batch_size: int, mix: list, dev: torch.device):
    if not exists(cam):
        return
    cam.train()
    for _ in range(n_steps):
        b = buf.sample(batch_size, horizon = 1, mixture = mix, to_named_tuple = ('state', 'sensor'), device = dev)
        loss, _ = spider_cam_loss(cam(b.state[:, 0]), b.sensor[:, 0])
        opt.zero_grad(set_to_none = True)
        loss.backward()
        clip_grad_norm_(cam.parameters(), 1.)
        opt.step()

def _sample_seed(buf, batch_size: int, seed_h: int, act_w: int, n_extra: int, mix: list, has_sens: bool, dev: torch.device):
    fields = ('state', 'sensor', 'action') if has_sens else ('state', 'action')
    sb = buf.sample(batch_size, horizon = seed_h, mixture = mix, to_named_tuple = fields, device = dev)
    past_sens = (sb.sensor[:, :-1].float() / 255.) if has_sens else None
    return sb.state[:, -1], pack_obs(sb.state[:, :-1], past_sens, n_extra), sb.action[:, -(act_w + 1) : -1]

def _store_batch(buf, states, actions, next_states, terms, dones, sensors, *, contacts = None, skip_fn = None):
    u8 = np.clip(sensors * 255. + 0.5, 0, 255).astype(np.uint8) if exists(sensors) else None
    for i in range(len(states)):
        if exists(skip_fn) and skip_fn(i):
            continue
        kw = dict(state = states[i], action = actions[i], next_state = next_states[i], terminal = float(terms[i]))
        if exists(contacts):
            kw['contacts'] = contacts[i]
        if exists(u8):
            kw['sensor'] = u8[i]
        buf.store_step(i, **kw)
        if dones[i]:
            buf.end_episode(i)

@contextmanager
def imagined_trunk_push(world_model: WorldModel, impulses: Tensor | None):
    """Inject per-step physical trunk velocity impulses (ang_vel [3:6], lin_vel [34:37]) during imagined rollouts."""
    if not exists(impulses):
        yield
        return

    step = 0

    def hook(_mod, _inp, out):
        nonlocal step
        t, step = step, step + 1
        if t >= impulses.shape[1] or not hasattr(out, 'state'):
            return out
        delta = torch.zeros_like(out.state)
        delta[:, 3:6] = impulses[:, t, :3]
        delta[:, 34:37] = impulses[:, t, 3:]
        return out._replace(state = out.state + delta)

    handle = world_model.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()

def apply_critic_adv_push(
    critic: Critic,
    states_t: Tensor,
    envs: MicroDuckEnvs,
    scale: float,
    cooldown: np.ndarray,
    *,
    push_prob: float = 0.025
):
    """Apply critic-gradient (-dV/dv_trunk) trunk shoves to off-cooldown envs in real MuJoCo."""
    if scale <= 0. or envs.eval_mode:
        return

    cooldown[:] = np.maximum(0, cooldown - 1)
    ready = np.flatnonzero(cooldown <= 0)
    if ready.size == 0:
        return

    with torch.enable_grad():
        s_var = states_t.detach().clone().requires_grad_(True)
        g_s, = torch.autograd.grad(critic(s_var).sum(), s_var)

    g_w, g_v = g_s[:, 3:5].detach(), g_s[:, 34:36].detach()
    w_norm, v_norm = g_w.norm(dim = -1), g_v.norm(dim = -1)
    dv_dir = -F.normalize(g_v, dim = -1, eps = 1e-6).cpu().numpy()
    dw_dir = -F.normalize(g_w, dim = -1, eps = 1e-6).cpu().numpy()

    vuln = (v_norm + 0.30 * w_norm).cpu().numpy()
    v_norm_np, w_norm_np = v_norm.cpu().numpy(), w_norm.cpu().numpy()
    med_vuln = float(np.median(vuln))

    for i in ready:
        rng = envs.rngs[i]
        p_fire = push_prob * (1.8 if vuln[i] >= med_vuln else 0.4)
        if rng.random() >= p_fire or (v_norm_np[i] < 1e-6 and w_norm_np[i] < 1e-6):
            continue

        d = envs.datas[i]
        yaw = yaw_from_quat(d.qpos[3:7])
        cy, sy = math.cos(yaw), math.sin(yaw)
        rot = np.array([[cy, -sy], [sy, cy]])

        d.qvel[:2] += float(rng.uniform(0.45, 1.)) * 0.28 * scale * (rot @ dv_dir[i])
        if w_norm_np[i] > 1e-6:
            d.qvel[3:5] += float(rng.uniform(0.45, 1.)) * 1.35 * scale * (rot @ dw_dir[i])

        cooldown[i] = int(rng.integers(38, 82))

def _compute_adv_imag_push(
    supermimic: SuperMimic,
    cam: NeuralSpiderCam | None,
    s0: Tensor,
    past_obs: Tensor,
    past_act: Tensor,
    v0: Tensor,
    imag_h: int,
    scale: float,
    dev: torch.device
) -> Tensor | None:
    wm = supermimic.world_model
    norm = getattr(wm, 'state_normalizer', None)
    if scale <= 0. or not exists(norm):
        return None

    s_std = norm.std.to(dev)
    vel_std = rearrange(cat((s_std[3:6], s_std[34:37])), 'd -> 1 1 d')
    probe = torch.zeros((s0.shape[0], imag_h, 6), device = dev, requires_grad = True)
    cam_ctx = frozen(cam, eval = True) if exists(cam) else nullcontext()

    with frozen(supermimic.actor, eval = True), cam_ctx:
        with imagined_trunk_push(wm, probe):
            ro = supermimic(s0, past_obs = past_obs, past_actions = past_act, num_rollout_timesteps = imag_h, update_normalizer = False, use_median_grad_clip = False)
        adv_obj = supermimic.actor_loss(ro.rewards, pred_terminal = ro.terminals, final_state = ro.states[:, -1], baseline_value = v0, use_median_grad_clip = False)
        g_imp, = torch.autograd.grad(adv_obj, probe)

    return (scale * vel_std * F.normalize(g_imp, dim = -1, eps = 1e-6)).detach()

def _bptt_step(
    supermimic: SuperMimic,
    cam: NeuralSpiderCam | None,
    buf: StreamReplayBuffer,
    opt: AdamW,
    params: list[Parameter],
    *,
    batch_size: int,
    seed_h: int,
    act_w: int,
    n_extra: int,
    imag_h: int,
    mix: list,
    dev: torch.device,
    ppo_ref: list[Tensor] | None = None,
    adv_imag_push: float = 0.
):
    s0, past_obs, past_act = _sample_seed(buf, batch_size, seed_h, act_w, n_extra, mix, exists(cam), dev)
    with torch.no_grad(), frozen(supermimic.target_critic, eval = True):
        v0 = supermimic.target_critic(s0)

    imp_adv = _compute_adv_imag_push(supermimic, cam, s0, past_obs, past_act, v0, imag_h, adv_imag_push, dev)
    cam_ctx = frozen(cam, eval = True) if exists(cam) else nullcontext()
    with cam_ctx, imagined_trunk_push(supermimic.world_model, imp_adv):
        ro = supermimic(s0, past_obs = past_obs, past_actions = past_act, num_rollout_timesteps = imag_h, update_normalizer = False)

    loss = supermimic.actor_loss(ro.rewards, pred_terminal = ro.terminals, final_state = ro.states[:, -1], baseline_value = v0)
    opt.zero_grad(set_to_none = True)
    loss.backward()
    if exists(ppo_ref):
        project_conflicting_grads(params, ppo_ref)
    clip_grad_norm_(params, 1.)
    clip_grad_value_(params, 0.1)
    opt.step()
    return ro

def _split_actor_groups(policy: Module, *, warmstart: bool, trunk_lr: float, port_lr: float, default_lr: float, extra = ()):
    if warmstart and hasattr(policy, 'net'):
        trunk_ids = {id(p) for p in policy.net.parameters()}
        trunk_p = [p for p in policy.parameters() if p.requires_grad and id(p) in trunk_ids]
        port_p = [p for p in policy.parameters() if p.requires_grad and id(p) not in trunk_ids]
        groups = [dict(params = trunk_p, lr = trunk_lr)]
        if port_p:
            groups.append(dict(params = port_p, lr = port_lr))
    else:
        groups = [dict(params = [p for p in policy.parameters() if p.requires_grad], lr = default_lr)]
    return groups + list(extra)

def _make_replay_buffer(envs: MicroDuckEnvs, dim_action: int, *, is_cmd: bool, use_vision: bool, capacity: int) -> StreamReplayBuffer:
    fields = dict(state = ('float', envs.dim_state), action = ('float', dim_action), next_state = ('float', envs.dim_state), terminal = 'float')
    if not is_cmd:
        fields['contacts'] = ('float', envs.num_contacts)
    if use_vision:
        fields['sensor'] = ('uint8', envs.task.visual_sensor_dim)
    return StreamReplayBuffer(num_streams = envs.num_envs, capacity = capacity, fields = fields)

def train_wm_bptt(
    policy: SkillActor | SkillCommander,
    task: Task,
    envs: MicroDuckEnvs,
    world_model: WorldModel,
    critic: Critic,
    reward_fn: Module,
    supermimic: SuperMimic,
    *,
    cam: NeuralSpiderCam | None = None,
    contact_head: AnticipatoryContactHead | None = None,
    contact_aux_weight: float = 0.08,
    contact_ch_slice: slice | None = None,
    contact_censored_windows: bool = True,
    emp: EmpowermentOracle | None = None,
    warmstart: bool = False,
    same_resume: bool = False,
    adv_imag_push: float = 0.,
    iters: int = 260,
    eval_every: int = 65,
    eval_and_save,
    device: torch.device
):
    is_cmd = isinstance(policy, SkillCommander)
    n_extra = (policy.dim_feedback + policy.dim_goal) if is_cmd else DIM_CMD
    wm_fields = ('state', 'action', 'next_state') if is_cmd else ('state', 'action', 'next_state', 'contacts')
    buf = _make_replay_buffer(envs, policy.dim_action, is_cmd = is_cmd, use_vision = task.use_vision, capacity = 80_000 if is_cmd else 240_000)

    batch_size = 160 if is_cmd else (192 if task.use_vision else 256)
    wm_h = 6 if is_cmd else 8
    warmup_wm = 120 if is_cmd else max(200, task.warmup_steps)

    ema_policy = EMA(policy, beta = task.ema_decay, include_online_model = False, update_after_step = 0, update_every = 1).to(device)
    wm_trainer = WorldModelTrainer(world_model, lr = 5e-4, weight_decay = 1e-2, lr_end = 5e-5, total_steps = warmup_wm + iters * task.wm_updates)
    cam_opt = AdamW(cam.parameters(), lr = 1.2e-3, weight_decay = 1e-4) if exists(cam) else None

    extra_a = [dict(params = list(contact_head.actor_parameters()), lr = 4e-4, weight_decay = 1e-4)] if exists(contact_head) else []
    actor_groups = _split_actor_groups(
        policy, warmstart = warmstart,
        trunk_lr = min(task.actor_lr, 8e-5 if same_resume else 2.2e-4),
        port_lr = 4e-4, default_lr = task.actor_lr, extra = extra_a
    )
    critic_groups = [dict(params = list(critic.parameters()), lr = 3e-4)]
    if exists(contact_head):
        critic_groups.append(dict(params = list(contact_head.critic_parameters()), lr = 3e-4, weight_decay = 1e-4))

    actor_opt = AdamW(actor_groups, betas = (0.9, 0.95), weight_decay = 1e-5)
    critic_opt = AdamW(critic_groups, weight_decay = 1e-5)
    actor_sched = CosineAnnealingLR(actor_opt, T_max = max(1, iters * task.policy_updates), eta_min = 3e-5)

    runner = DeployRunner(
        policy, n_extra, envs.num_envs, device,
        noise = task.init_noise, ar_rho = 0.75 if is_cmd else 0.85, per_env_scale = task.per_env_noise_scale
    )
    seed_h = max(policy.obs_window, policy.action_window + 1)
    mix = [(0.65, dict(max_age = 35_000)), (0.35, dict())]
    params = [p for p in policy.parameters() if p.requires_grad]
    total_steps, t0 = 0, time.perf_counter()

    def collect(n_steps: int, *, random: bool = False, noise: float = 0.16, mppi: bool = False):
        nonlocal total_steps
        runner.noise = noise
        with temp_eval(policy), torch.no_grad():
            for sk in range(n_steps):
                for i in range(envs.num_envs):
                    if task.is_discontinuity(int(envs.steps[i])):
                        buf.end_episode(i)
                s_cur = envs.states.copy()
                sens_cur = envs.sensors.copy() if exists(envs.sensors) else None
                if exists(emp):
                    emp.record(s_cur, envs.datas, sk)

                s_t = as_tensor(s_cur, device = device)
                sens_t = as_tensor(sens_cur, device = device) if exists(sens_cur) else None
                act_t = runner(s_t, sens_t, random = random)

                if mppi and not random and sk % 2 == 0 and envs.num_envs >= 2:
                    half = envs.num_envs // 2
                    mppi_a = wm_mppi(world_model, reward_fn, critic, s_t[half:], act_t[half:])
                    act_t = cat((act_t[:half], mppi_a), dim = 0)
                    runner.action_cache.frames[half:, -1] = mppi_a

                act_np = act_t.cpu().numpy()
                ns, _, nc, _, terms, truncs = envs.step(act_t if is_cmd else act_np, commander = policy if is_cmd else None, auto_reset = True)
                dones = terms | truncs
                _store_batch(
                    buf, s_cur, act_np, ns, terms, dones, sens_cur,
                    contacts = None if is_cmd else nc,
                    skip_fn = lambda i: task.is_discontinuity(int(envs.steps[i]) - 1)
                )
                total_steps += envs.num_envs
                if dones.any():
                    runner.reset(as_tensor(dones, device = device))

    collect(task.warmup_steps, random = not warmstart, noise = task.init_noise)
    world_model.state_normalizer.update(buf.sample(min(2048, task.warmup_steps * envs.num_envs), fields = ('state',), device = device)['state'])
    wm_loss = wm_trainer.fit(buf, warmup_wm, batch_size = batch_size, horizon = wm_h, fields = wm_fields, sample_kwargs = dict(mixture = mix))
    _fit_cam(cam, cam_opt, buf, warmup_wm // 2, batch_size, mix, device)
    if exists(emp):
        emp.update(0)
    print(f'[{task.name} SM warmup] steps={total_steps} wm={wm_loss:.4f} ({time.perf_counter() - t0:.1f}s)', flush = True)

    for it in range(1, iters + 1):
        frac = it / max(1, iters)
        task.on_progress(frac)

        collect(task.collect_steps, noise = max(0.03, task.init_noise * (1. - 0.72 * frac)), mppi = task.use_mppi and it >= 5)
        wm_loss = wm_trainer.fit(
            buf, task.wm_updates,
            batch_size = batch_size, horizon = wm_h, fields = wm_fields, sample_kwargs = dict(mixture = mix)
        )
        _fit_cam(cam, cam_opt, buf, task.wm_updates, batch_size, mix, device)
        if exists(emp):
            emp.update(it)

        policy.train()
        critic.train()
        if exists(contact_head):
            contact_head.train()

        cur_adv_push = adv_imag_push if (adv_imag_push > 0. and (warmstart or frac >= 0.30)) else 0.
        for _ in range(task.policy_updates):
            ro = _bptt_step(
                supermimic, cam, buf, actor_opt, params,
                batch_size = batch_size, seed_h = seed_h, act_w = policy.action_window,
                n_extra = n_extra, imag_h = task.imag_horizon, mix = mix, dev = device,
                adv_imag_push = cur_adv_push
            )
            actor_sched.step()
            ema_policy.update()

            ca_critic = None
            if exists(contact_head):
                try:
                    c_fields = ('state', 'action', 'contacts') + (('sensor',) if exists(cam) else ())
                    t0_c = seed_h - 1
                    win_h = t0_c + contact_head.horizon
                    if contact_censored_windows:
                        cb = buf.sample(
                            int(batch_size * 1.25), horizon = win_h,
                            strict_horizon = False, return_mask = True,
                            mixture = mix, fields = c_fields, device = device
                        )
                        v_idx = torch.nonzero(cb['_lens'] >= seed_h, as_tuple = True)[0][:batch_size]
                        if v_idx.numel() > 0:
                            s_cb = cb['state'][v_idx]
                            a_cb = cb['action'][v_idx]
                            c_cb = cb['contacts'][v_idx, t0_c : win_h]
                            if exists(contact_ch_slice):
                                c_cb = c_cb[..., contact_ch_slice]
                            sm_cb = cb['_mask'][v_idx, t0_c : win_h]
                            tg, mk = contact_head.targets(c_cb, step_mask = sm_cb)
                            if exists(cam):
                                obs_f = rearrange(pack_obs(s_cb[:, :t0_c + 1], cb['sensor'][v_idx, :t0_c + 1].float() / 255., n_extra), 'b w d -> b (w d)')
                                act_f = rearrange(a_cb[:, t0_c - policy.action_window : t0_c], 'b w d -> b (w d)')
                                ca_a = contact_head(policy.latent(cat((obs_f, act_f), dim = -1)), a_cb[:, t0_c], targets = tg, mask = mk)
                                ca_critic = contact_head(critic.latent(s_cb[:, t0_c]), targets = tg, mask = mk, critic = True)
                            else:
                                feat = rearrange(pack_obs(s_cb[:, :t0_c + 1], None, n_extra), 'b w d -> b (w d)')
                                act_f = rearrange(a_cb[:, t0_c - policy.action_window : t0_c], 'b w d -> b (w d)')
                                ca_a = contact_head(policy.latent(cat((feat, act_f), dim = -1)), a_cb[:, t0_c], targets = tg, mask = mk)
                                ca_critic = contact_head(critic.latent(s_cb[:, t0_c]), targets = tg, mask = mk, critic = True)
                            actor_opt.zero_grad(set_to_none = True)
                            (contact_aux_weight * ca_a).backward()
                            clip_grad_norm_(params, 1.)
                            actor_opt.step()
                    else:
                        cb = buf.sample(batch_size, horizon = seed_h + contact_head.horizon, mixture = mix, to_named_tuple = c_fields, device = device)
                        c_cb = cb.contacts[:, t0_c : win_h]
                        if exists(contact_ch_slice):
                            c_cb = c_cb[..., contact_ch_slice]
                        if exists(cam):
                            obs_f = rearrange(pack_obs(cb.state[:, :t0_c + 1], cb.sensor[:, :t0_c + 1].float() / 255., n_extra), 'b w d -> b (w d)')
                            act_f = rearrange(cb.action[:, t0_c - policy.action_window : t0_c], 'b w d -> b (w d)')
                            tg, mk = contact_head.targets(c_cb)
                            ca_a = contact_head(policy.latent(cat((obs_f, act_f), dim = -1)), cb.action[:, t0_c], targets = tg, mask = mk)
                            ca_critic = contact_head(critic.latent(cb.state[:, t0_c]), targets = tg, mask = mk, critic = True)
                        else:
                            ca_a, ca_critic, _ = contact_head.actor_critic_losses(supermimic, cb.state, cb.action, cb.contacts, t0 = t0_c)
                        actor_opt.zero_grad(set_to_none = True)
                        (contact_aux_weight * ca_a).backward()
                        clip_grad_norm_(params, 1.)
                        actor_opt.step()
                except ValueError:
                    pass

            for ci in range(task.critic_updates):
                c_loss = supermimic.critic_loss(ro.states, ro.rewards, pred_terminal = ro.terminals, lam = 0.95)
                if ci == 0 and exists(ca_critic):
                    c_loss = c_loss + contact_aux_weight * ca_critic
                critic_opt.zero_grad(set_to_none = True)
                c_loss.backward()
                clip_grad_norm_(critic.parameters(), 1.)
                critic_opt.step()
                supermimic.update_ema()

        if it % 10 == 0:
            clear_accel_cache(device)
        if it % 25 == 0 or it == iters:
            imag_r = float(ro.rewards.detach().mean())
            dt_s = time.perf_counter() - t0
            print(f'  [{task.name} SM it {it:3d}/{iters}] steps={total_steps:6d} wm={wm_loss:.4f} imag_r={imag_r:+.3f} ({dt_s:.1f}s)', flush = True)
        if (it % eval_every == 0 or it == iters) and eval_and_save(ema_policy.ema_model, it, total_steps, dict(wm = round(wm_loss, 4))):
            break

def _as_joint_vec(val: float | tuple[float, ...] | list[float], dim: int, device: torch.device) -> Tensor:
    if isinstance(val, (tuple, list)):
        return as_tensor(val, dtype = torch.float32, device = device)
    return torch.full((dim,), float(val), device = device)

def _ar_normal(mu: Tensor, std: Tensor, eps0: Tensor, reset: Tensor, rho: Tensor, innov: Tensor) -> Normal:
    cond_std = torch.where(reset[..., None], std, std * innov)
    return Normal(mu + rho * eps0, cond_std)

def train_ppo_cotrain(
    policy: SkillActor | SkillCommander,
    task: Task,
    envs: MicroDuckEnvs,
    critic: Critic,
    reward_fn: Module,
    *,
    world_model: WorldModel | None = None,
    supermimic: SuperMimic | None = None,
    cam: NeuralSpiderCam | None = None,
    contact_head: AnticipatoryContactHead | None = None,
    contact_aux_weight: float = 0.08,
    contact_ch_slice: slice | None = None,
    contact_censored_windows: bool = True,
    emp: EmpowermentOracle | None = None,
    cotrain: bool = True,
    cotrain_stop_frac: float = 0.65,
    bptt_updates: int = 2,
    warmstart: bool = False,
    same_resume: bool = False,
    same_sensor_warmstart: bool = False,
    adv_critic_push: float = 0.,
    adv_imag_push: float = 0.,
    iters: int = 120,
    rollout_steps: int = 96,
    eval_every: int = 30,
    eval_and_save,
    device: torch.device
):
    is_cmd = isinstance(policy, SkillCommander)
    is_rec = bool(getattr(policy, 'is_recurrent', False))
    k = policy.num_skills if (is_cmd and policy.spec.routing == 'discrete') else 0
    n_extra = (policy.dim_feedback + policy.dim_goal) if is_cmd else DIM_CMD
    dim_cont = policy.dim_action - k

    vis_warm = warmstart and (not is_cmd) and (not same_resume) and (not same_sensor_warmstart) and task.has_visual_sensor
    default_lstd = -1.10 if is_cmd else (-2.65 if same_resume else (-2.30 if vis_warm else (-1.95 if warmstart else -1.55)))

    init_lstd_t = _as_joint_vec(default(task.ppo_init_lstd, default_lstd), dim_cont, device)
    max_lstd_t = _as_joint_vec(task.ppo_max_lstd, dim_cont, device)
    ar_rho_t = _as_joint_vec(task.ppo_ar_rho, dim_cont, device)
    has_ar = (k == 0) and bool((ar_rho_t > 0.).any())
    ar_innov_t = (1. - ar_rho_t.square()).clamp(min = 1e-6).sqrt()

    ent_coef = float(task.ppo_ent_coef)
    log_std = Parameter(init_lstd_t.clone())
    params = [p for p in policy.parameters() if p.requires_grad]

    extra_a = [dict(params = [log_std], lr = 2.5e-4 if is_cmd else (1e-4 if (same_resume or vis_warm) else 2e-4))]
    if exists(contact_head):
        extra_a.append(dict(params = list(contact_head.actor_parameters()), lr = 3.5e-4))
    actor_groups = _split_actor_groups(
        policy, warmstart = warmstart and not is_cmd,
        trunk_lr = 5e-5 if same_resume else (6e-5 if vis_warm else 1.8e-4),
        port_lr = 8e-5 if same_resume else (4e-4 if vis_warm else 3.5e-4), default_lr = 3e-4, extra = extra_a
    )
    critic_groups = [dict(params = list(critic.parameters()), lr = 1.5e-3 if (same_resume or vis_warm) else 5e-4)]
    if exists(contact_head):
        critic_groups.append(dict(params = list(contact_head.critic_parameters()), lr = 4e-4))

    actor_opt = AdamW(actor_groups, weight_decay = 1e-5)
    critic_opt = AdamW(critic_groups, weight_decay = 1e-5)
    bptt_opt = AdamW(params, lr = 1.8e-4, betas = (0.9, 0.95), weight_decay = 1e-5) if cotrain else None
    cam_opt = AdamW(cam.parameters(), lr = 1.2e-3, weight_decay = 1e-4) if exists(cam) else None

    wm_fields = ('state', 'action', 'next_state') if is_cmd else ('state', 'action', 'next_state', 'contacts')
    buf = (
        _make_replay_buffer(envs, policy.dim_action, is_cmd = is_cmd, use_vision = task.use_vision, capacity = 80_000 if is_cmd else 140_000)
        if cotrain else None
    )
    wm_trainer = (
        WorldModelTrainer(world_model, lr = 5e-4, weight_decay = 1e-2, lr_end = 5e-5, total_steps = max(1, int(iters * cotrain_stop_frac) * 14 + 120))
        if cotrain else None
    )

    obs_cache = None
    act_cache = policy.action_history.init_cache(envs.num_envs, device = device)
    clip_eps = 0.15 if (same_resume or vis_warm) else 0.20
    critic_warmup = 12 if same_resume else (10 if vis_warm else (3 if (warmstart and not is_cmd) else 0))
    stop_bptt_it = int(round(iters * cotrain_stop_frac)) if cotrain else 0
    seed_h = max(policy.obs_window, policy.action_window + 1)
    mix = [(0.70, dict(max_age = 30_000)), (0.30, dict())]

    N, T = envs.num_envs, rollout_steps
    dim_feat = policy.obs_window * policy.dim_obs_step + policy.dim_act_flat
    h_cur = policy.init_hidden(N, device = device) if is_rec else None
    eps_cur = torch.zeros((N, dim_cont), device = device) if has_ar else None
    prev_dones = torch.ones(N, dtype = torch.bool)
    adv_push_cd = np.full(N, 25, dtype = np.int64)
    total_steps, t0 = 0, time.perf_counter()

    for it in range(1, iters + 1):
        use_bptt = cotrain and it <= stop_bptt_it
        feats_buf = torch.empty((T, N, dim_feat), device = device)
        states_buf = torch.empty((T, N, envs.dim_state))
        acts_buf = torch.empty((T, N, policy.dim_action))
        skills_buf = torch.empty((T, N), dtype = torch.long)
        logp_buf = torch.empty((T, N))
        vals_buf = torch.empty((T, N))
        next_vals_buf = torch.empty((T, N))
        rews_buf = torch.empty((T, N))
        dones_buf = torch.empty((T, N))
        terms_buf = torch.empty((T, N))
        conts_buf = torch.empty((T, N, envs.num_contacts))
        reset_before_buf = torch.zeros((T, N), dtype = torch.bool)
        eps0_buf = torch.zeros((T, N, dim_cont)) if has_ar else None
        h0_roll = h_cur.detach().clone() if exists(h_cur) else None

        with temp_eval(policy), temp_eval(critic), torch.no_grad():
            std = log_std.clamp(-2.8, -0.4).exp() if is_cmd else log_std.clamp(min = -3.4).minimum(max_lstd_t).exp()
            for t in range(T):
                if exists(buf):
                    for i in range(N):
                        if task.is_discontinuity(int(envs.steps[i])):
                            buf.end_episode(i)
                s_cur = envs.states.copy()
                sens_cur = envs.sensors.copy() if exists(envs.sensors) else None
                if exists(emp):
                    emp.record(s_cur, envs.datas, t)

                s_t = as_tensor(s_cur, device = device)
                step_obs = pack_obs(s_t, as_tensor(sens_cur, device = device) if exists(sens_cur) else None, n_extra)
                obs_w, obs_cache = policy.obs_history.step(step_obs, obs_cache)
                past_a = policy.action_history.read(act_cache)
                feat = cat((rearrange(obs_w, 'b w d -> b (w d)'), rearrange(past_a, 'b w d -> b (w d)')), dim = -1)

                reset_before_buf[t] = prev_dones
                if is_rec:
                    if prev_dones.any():
                        h_cur[:, prev_dones.to(device)] = 0.
                    mu, h_cur = policy.step_hidden(feat, h_cur)
                else:
                    mu = policy(feat)
                if k > 0:
                    sk_dist = Categorical(logits = mu[..., :k])
                    sk_t = sk_dist.sample()
                    c_dist = Normal(mu[..., k:], std)
                    c_t = c_dist.sample().clamp(-1., 1.)
                    lp = sk_dist.log_prob(sk_t) + reduce(c_dist.log_prob(c_t), 'b d -> b', 'sum')
                    lb = policy.spec.logit_bound
                    a_t = cat((F.one_hot(sk_t, k).float() * (2. * lb) - lb, c_t), dim = -1)
                else:
                    if has_ar:
                        pd_dev = prev_dones.to(device)
                        if prev_dones.any():
                            eps_cur[pd_dev] = 0.
                        eps0_buf[t] = eps_cur.cpu()
                        dist = _ar_normal(mu, std, eps_cur, pd_dev, ar_rho_t, ar_innov_t)
                        a_t = dist.sample().clamp(-1., 1.)
                        eps_cur = a_t - mu
                    else:
                        dist = Normal(mu, std)
                        a_t = dist.sample().clamp(-1., 1.)
                    sk_t = torch.zeros(N, dtype = torch.long, device = device)
                    lp = reduce(dist.log_prob(a_t), 'b d -> b', 'sum')

                v_t = critic(s_t).squeeze(-1)
                if adv_critic_push > 0. and not is_cmd and it > max(critic_warmup + 2, 4):
                    cur_adv_scale = adv_critic_push * (0.45 + 0.55 * min(1., it / max(1., 0.65 * iters)))
                    apply_critic_adv_push(critic, s_t, envs, cur_adv_scale, adv_push_cd)
                a_np = a_t.cpu().numpy()
                ns, _, nc, _, terms, truncs = envs.step(a_t if is_cmd else a_np, commander = policy if is_cmd else None, auto_reset = True)
                dones = terms | truncs
                ns_t = as_tensor(ns, device = device)
                r_t = reward_fn(ns_t[:, None, :], actions = a_t[:, None, :], past_actions = past_a).squeeze(-1)
                nv_t = critic(ns_t).squeeze(-1) if truncs.any() else None

                if exists(buf):
                    _store_batch(
                        buf, s_cur, a_np, ns, terms, dones, sens_cur,
                        contacts = None if is_cmd else nc,
                        skip_fn = lambda i: task.is_discontinuity(int(envs.steps[i]) - 1)
                    )

                feats_buf[t] = feat
                states_buf[t], acts_buf[t], skills_buf[t] = s_t.cpu(), a_t.cpu(), sk_t.cpu()
                logp_buf[t], vals_buf[t], rews_buf[t] = lp.cpu(), v_t.cpu(), r_t.cpu()
                next_vals_buf[t] = nv_t.cpu() if exists(nv_t) else 0.
                terms_buf[t] = as_tensor(terms, dtype = torch.float32)
                dones_buf[t] = as_tensor(dones, dtype = torch.float32)
                conts_buf[t] = as_tensor(nc, dtype = torch.float32)

                act_cache = policy.action_history.push(a_t, act_cache)
                prev_dones = as_tensor(dones, dtype = torch.bool)
                if dones.any():
                    dm = as_tensor(dones, device = device)
                    obs_cache = policy.obs_history.reset(obs_cache, dm)
                    act_cache = policy.action_history.reset(act_cache, dm)
                    if exists(h_cur):
                        h_cur[:, dm] = 0.
                    if exists(eps_cur):
                        eps_cur[dm] = 0.

            last_v = critic(as_tensor(envs.states, device = device)).squeeze(-1).cpu()
            critic.state_normalizer.update(rearrange(states_buf, 't b d -> (t b) d').to(device))

        total_steps += T * N
        task.on_progress(it / max(1, iters))
        if exists(emp):
            emp.update(it)

        adv, rets = compute_gae(rews_buf, vals_buf, next_vals_buf, terms_buf, dones_buf, last_v)

        c_tgts = c_msk = None
        if exists(contact_head):
            c_src = conts_buf[..., contact_ch_slice] if exists(contact_ch_slice) else conts_buf
            h_c = contact_head.horizon
            if contact_censored_windows:
                c_win = torch.zeros((T, N, h_c, c_src.shape[-1]), dtype = c_src.dtype)
                sm_win = torch.zeros((T, N, h_c), dtype = torch.bool)
                for t in range(T):
                    k_max = min(h_c, T - t)
                    c_win[t, :, :k_max] = rearrange(c_src[t : t + k_max], 'k b c -> b k c')
                    d_slice = rearrange(dones_buf[t : t + k_max], 'k b -> b k') > 0.5
                    prior_done = torch.zeros_like(d_slice)
                    if k_max > 1:
                        prior_done[:, 1:] = d_slice[:, :-1].cummax(dim = 1).values
                    sm_win[t, :, :k_max] = ~prior_done
                c_tgts, c_msk = contact_head.targets(
                    rearrange(c_win, 't b k c -> (t b) k c'),
                    step_mask = rearrange(sm_win, 't b k -> (t b) k')
                )
            else:
                tg_list, mk_list = [], []
                for e in range(N):
                    tg, mk = contact_head.targets(c_src[:, e])
                    for t in range(T):
                        if dones_buf[t : min(T, t + h_c), e].any():
                            mk[t] = 0 if contact_head.first_contact else False
                    tg_list.append(tg)
                    mk_list.append(mk)
                c_tgts = rearrange(torch.stack(tg_list, dim = 1), 't b ... -> (t b) ...')
                c_msk = rearrange(torch.stack(mk_list, dim = 1), 't b ... -> (t b) ...')

        if use_bptt and exists(buf) and len(buf) >= 512:
            n_wm = 50 if it == 1 else 12
            wm_trainer.fit(buf, n_wm, batch_size = 160, horizon = 6 if is_cmd else 8, fields = wm_fields, sample_kwargs = dict(mixture = mix))
            _fit_cam(cam, cam_opt, buf, n_wm // 2, 160, mix, device)

        f_flat = rearrange(feats_buf, 't b d -> (t b) d')
        s_flat = rearrange(states_buf, 't b d -> (t b) d')
        a_flat = rearrange(acts_buf, 't b a -> (t b) a')
        sk_flat = rearrange(skills_buf, 't b -> (t b)')
        lp_flat = rearrange(logp_buf, 't b -> (t b)')
        ret_flat = rearrange(rets, 't b -> (t b)')
        adv_flat = rearrange((adv - adv.mean()) / (adv.std() + 1e-6), 't b -> (t b)')
        eps0_flat = rearrange(eps0_buf, 't b a -> (t b) a') if has_ar else None
        rb_flat = rearrange(reset_before_buf, 't b -> (t b)') if has_ar else None

        before_ppo = [p.detach().clone() for p in params] if use_bptt else None
        policy.train()
        critic.train()
        if exists(contact_head):
            contact_head.train()

        update_actor = it > critic_warmup
        frac = it / max(1, iters)
        sk_ent_coef = 0.06 * (1. - frac) + 0.01 * frac
        cur_ent_coef = ent_coef * (1. - 0.65 * frac)

        def step_critic(mb_s: Tensor, mb_ret: Tensor, mb_ct: Tensor | None = None, mb_cm: Tensor | None = None):
            v_loss = F.mse_loss(critic(mb_s).squeeze(-1), mb_ret)
            if exists(contact_head) and exists(mb_cm) and mb_cm.any():
                v_loss = v_loss + contact_aux_weight * contact_head(critic.latent(mb_s), targets = mb_ct, mask = mb_cm, critic = True)

            critic_opt.zero_grad(set_to_none = True)
            v_loss.backward()
            clip_grad_norm_(critic.parameters(), 1.)
            critic_opt.step()

            if exists(supermimic):
                supermimic.update_ema()

        def step_actor(
            mu: Tensor,
            mb_a: Tensor,
            mb_lp0: Tensor,
            mb_adv: Tensor,
            *,
            mb_sk: Tensor | None = None,
            mb_f: Tensor | None = None,
            mb_ct: Tensor | None = None,
            mb_cm: Tensor | None = None,
            mb_eps0: Tensor | None = None,
            mb_rb: Tensor | None = None
        ):
            if k > 0:
                sk_dist = Categorical(logits = mu[..., :k])
                c_dist = Normal(mu[..., k:], log_std.clamp(-2.8, -0.4).exp())
                lp_now = sk_dist.log_prob(mb_sk) + reduce(c_dist.log_prob(mb_a[..., k:]), '... d -> ...', 'sum')
                ent = sk_ent_coef * sk_dist.entropy().mean() + 0.002 * reduce(c_dist.entropy(), '... d -> ...', 'sum').mean()
            else:
                std_now = log_std.clamp(min = -3.4).minimum(max_lstd_t).exp()
                dist = _ar_normal(mu, std_now, mb_eps0, mb_rb, ar_rho_t, ar_innov_t) if exists(mb_eps0) else Normal(mu, std_now)
                lp_now = reduce(dist.log_prob(mb_a), '... d -> ...', 'sum')
                ent = cur_ent_coef * reduce(dist.entropy(), '... d -> ...', 'sum').mean()

            ratio = (lp_now - mb_lp0).clamp(-10., 10.).exp()
            p_loss = -torch.minimum(ratio * mb_adv, ratio.clamp(1. - clip_eps, 1. + clip_eps) * mb_adv).mean() - ent

            if exists(contact_head) and exists(mb_cm) and mb_cm.any():
                p_loss = p_loss + contact_aux_weight * contact_head(policy.latent(mb_f), mb_a, targets = mb_ct, mask = mb_cm)

            actor_opt.zero_grad(set_to_none = True)
            p_loss.backward()
            clip_grad_norm_(params + [log_std], 1.)
            actor_opt.step()

        if is_rec:
            adv_n = (adv - adv.mean()) / (adv.std() + 1e-6)
            mb_envs = max(1, min(8, N))

            for _ in range(4):
                env_perm = torch.randperm(N)
                for start in range(0, N, mb_envs):
                    ei = env_perm[start : start + mb_envs]
                    ei_dev = ei.to(device)

                    mb_s = rearrange(states_buf[:, ei], 't b d -> (t b) d').to(device)
                    mb_ret = rearrange(rets[:, ei], 't b -> (t b)').to(device)
                    step_critic(mb_s, mb_ret)

                    if update_actor:
                        mb_f = rearrange(feats_buf[:, ei_dev], 't b d -> b t d')
                        mb_rb = rearrange(reset_before_buf[:, ei], 't b -> b t').to(device)
                        mb_a = rearrange(acts_buf[:, ei], 't b a -> b t a').to(device)
                        mb_lp0 = rearrange(logp_buf[:, ei], 't b -> b t').to(device)
                        mb_adv = rearrange(adv_n[:, ei], 't b -> b t').to(device)

                        mb_eps0 = rearrange(eps0_buf[:, ei], 't b a -> b t a').to(device) if has_ar else None

                        mu_seq, _ = policy.forward_seq(mb_f, h0_roll[:, ei_dev], mb_rb)
                        step_actor(mu_seq, mb_a, mb_lp0, mb_adv, mb_eps0 = mb_eps0, mb_rb = mb_rb)
        else:
            for _ in range(4):
                perm = torch.randperm(T * N)
                for start in range(0, T * N, 256):
                    idx = perm[start : start + 256]
                    mb_f = f_flat[idx.to(device)]
                    mb_s, mb_a = s_flat[idx].to(device), a_flat[idx].to(device)
                    mb_sk, mb_lp0 = sk_flat[idx].to(device), lp_flat[idx].to(device)
                    mb_adv, mb_ret = adv_flat[idx].to(device), ret_flat[idx].to(device)
                    mb_ct, mb_cm = (c_tgts[idx].to(device), c_msk[idx].to(device)) if exists(contact_head) else (None, None)

                    step_critic(mb_s, mb_ret, mb_ct, mb_cm)

                    if update_actor:
                        mb_eps0 = eps0_flat[idx].to(device) if has_ar else None
                        mb_rb = rb_flat[idx].to(device) if has_ar else None
                        step_actor(
                            policy(mb_f), mb_a, mb_lp0, mb_adv,
                            mb_sk = mb_sk, mb_f = mb_f, mb_ct = mb_ct, mb_cm = mb_cm,
                            mb_eps0 = mb_eps0, mb_rb = mb_rb
                        )

        if use_bptt and update_actor and exists(buf) and len(buf) >= 512:
            ppo_ref = [p.detach() - b for p, b in zip(params, before_ppo)]
            for _ in range(bptt_updates):
                try:
                    _bptt_step(
                        supermimic, cam, buf, bptt_opt, params,
                        batch_size = 128 if is_cmd else 160, seed_h = seed_h, act_w = policy.action_window,
                        n_extra = n_extra, imag_h = task.imag_horizon, mix = mix, dev = device, ppo_ref = ppo_ref,
                        adv_imag_push = adv_imag_push if (adv_imag_push > 0. and (warmstart or frac >= 0.30)) else 0.
                    )
                except ValueError:
                    break

        if it % 10 == 0:
            clear_accel_cache(device)
        if it % 10 == 0 or it == iters:
            tag = 'COTRAIN' if cotrain else 'PPO'
            dt_s = time.perf_counter() - t0
            print(f'  [{task.name} {tag} it {it:3d}/{iters}] steps={total_steps:6d} r={float(rews_buf.mean()):+.3f} ({dt_s:.1f}s)', flush = True)
        if (it % eval_every == 0 or it == iters) and eval_and_save(policy, it, total_steps, dict(mean_r = round(float(rews_buf.mean()), 4))):
            break

# high-level entrypoints & cli

def _run_training(
    task: Task,
    *,
    skill_names: list[str] | None = None,
    algo: str = 'supermimic',
    skills_root: str | Path = './skills',
    iters: int = 260,
    num_envs: int = 16,
    rollout_steps: int = 96,
    seed: int = 42,
    use_contact_aux: bool = True,
    contact_aux_weight: float = 0.08,
    contact_first_contact: bool = True,
    contact_channels: str = 'all',
    contact_censored_windows: bool = True,
    warmstart_from: str | None = None,
    cotrain_stop_frac: float = 0.65,
    bptt_updates: int = 2,
    freeze_tapped_sensor: bool = False,
    adv_critic_push: float = 0.,
    adv_imag_push: float = 0.,
    phys_dr: float = 0.,
    eval_every: int = 65,
    save_video: bool = True,
    device: str | None = None
) -> dict:
    assert algo in ('supermimic', 'ppo', 'cotrain')
    dev = select_device(device)
    torch.manual_seed(seed)
    np.random.seed(seed)

    root = Path(skills_root)
    is_cmd = exists(skill_names)
    use_wm = algo in ('supermimic', 'cotrain')
    bank = None
    base_hash = None

    if is_cmd:
        bank = SkillBank.from_folder(root, skill_names, batch_size = num_envs, device = dev, sensor_encoder_factory = make_sensor_encoder)
        hashes = {n: m['base_init_hash'] for n in skill_names if 'base_init_hash' in (m := json.loads((root / n / 'manifest.json').read_text()))}
        spec = task.commander_spec(bank, hashes)
        policy = SkillCommander(
            spec, sensor_encoder = make_sensor_encoder(spec),
            dim_sensor_embed = int(spec.sensor_cfg.get('dim_embed', 128))
        ).to(dev)
        for sa in bank.actors:
            same_sensor = (sa.spec.sensor_type == spec.sensor_type and sa.spec.dim_sensor == spec.dim_sensor)
            if same_sensor and policy.warmstart_sensor_from(sa, freeze = freeze_tapped_sensor):
                break
        out_dir = root / '_commanders' / task.name
        same_resume = False
        same_sensor_ws = False
    else:
        spec = task.skill_spec()
        out_dir = root / task.name
        base_trunk, base_hash = ensure_base_init(spec, root, seed = 0)
        policy = SkillActor(spec, sensor_encoder = make_sensor_encoder(spec), dim_sensor_embed = int(spec.sensor_cfg.get('dim_embed', 128))).to(dev)
        same_resume = exists(warmstart_from) and Path(warmstart_from).resolve() == out_dir.resolve()
        same_sensor_ws = False
        if exists(warmstart_from):
            ws_a, ws_s, _ = load_skill(warmstart_from, device = dev, sensor_encoder_factory = make_sensor_encoder)
            if ws_s.sensor_type == spec.sensor_type and ws_s.dim_sensor == spec.dim_sensor:
                policy.load_state_dict(ws_a.state_dict())
                same_sensor_ws = True
            else:
                policy.load_trunk_state_dict(ws_a.trunk_state_dict())
        else:
            policy.load_trunk_state_dict(base_trunk)
            if exists(policy.sensor_encoder):
                torch.nn.init.orthogonal_(policy.sensor_to_hid[-1].weight, gain = 0.20)
                torch.nn.init.orthogonal_(policy.sensor_to_act.weight, gain = 0.02)

    out_dir.mkdir(parents = True, exist_ok = True)
    model = task.compile_model()
    if task.use_stereo_vision:
        cam_rig = StereoEyesRig(model, num_envs, render_every = task.stereo_render_every)
    elif task.use_vision:
        cam_rig = SpiderEyesRig(model, num_envs, {'ball_geom': BALL_RGBA})
    else:
        cam_rig = None
    envs = MicroDuckEnvs(model, task, bank = bank, num_envs = num_envs, seed = seed, cam_rig = cam_rig, phys_dr = phys_dr)

    if use_wm and is_cmd:
        wm = SkillMacroWorldModel(
            dim_state = envs.dim_state, dim_action = policy.dim_action, dim_sim_context = 0,
            dim_hiddens = (512, 512, 512), activation = SiLU(), normed_mlp = True,
            pred_residual_state = True, pred_terminal = False, pred_reward = False,
            rollout_loss_decay = 0.90, state_noise_scale = 0.01, state_normalizer = True,
            num_skills = spec.num_skills, dim_cmd = DIM_CMD, routing = spec.routing, skill_temp = spec.skill_temp
        ).to(dev)
    elif use_wm:
        wm = WorldModel(
            dim_state = envs.dim_state, dim_action = policy.dim_action, dim_sim_context = 0,
            dim_hiddens = (512, 512, 512), activation = SiLU(), normed_mlp = True,
            pred_residual_state = True, pred_terminal = False, pred_reward = False,
            num_contacts = envs.num_contacts, contact_loss_weight = 0.25,
            rollout_loss_decay = 0.90, state_noise_scale = 0.01,
            jacobian_reg_weight = task.wm_jacobian_reg if algo == 'supermimic' else 0.,
            jacobian_reg_margin = 1.5, state_normalizer = True
        ).to(dev)
    else:
        wm = None

    cam = NeuralSpiderCam(envs.dim_state, wm.state_normalizer).to(dev) if (use_wm and task.use_vision) else None
    critic = Critic(
        dim_state = envs.dim_state, dim_goal = 0, dim_sim_context = 0,
        dim_hiddens = (256, 256), activation = SiLU(), normed_mlp = True,
        state_normalizer = wm.state_normalizer if exists(wm) else True,
        state_noise_scale = 0.02 if algo == 'supermimic' else 0.01
    ).to(dev)

    emp = EmpowermentOracle(dev, seed = seed) if (not is_cmd and task.use_empowerment) else None
    reward_fn = task.make_reward(num_skills = envs.num_skills, ema_emp = emp.ema if exists(emp) else None).to(dev)
    n_extra = (policy.dim_feedback + policy.dim_goal) if is_cmd else DIM_CMD

    supermimic = SuperMimic(
        actor = policy, world_model = wm, critic = critic,
        use_ema_critic = True, critic_ema_decay = 0.99,
        state_to_obs = lambda s, _ = None: pack_obs(s, cam(s) if exists(cam) else None, n_extra),
        obs_history = policy.obs_history, action_history = policy.action_history,
        obs_normalizer = False, reward_fn = reward_fn, termination_fn = task.terminate,
        discount_factor = 0.99, observation_noise_scale = 0., use_median_grad_clip = True
    ).to(dev) if use_wm else None

    assert contact_channels in ('all', 'ball', 'ball_hit')
    contact_ch_slice = None if contact_channels == 'all' else (slice(2, 4) if contact_channels == 'ball' else slice(2, 3))
    n_aux_ch = envs.num_contacts if contact_channels == 'all' else (2 if contact_channels == 'ball' else 1)
    n_aux_feet = 2 if contact_channels == 'all' else n_aux_ch

    contact_head = (
        AnticipatoryContactHead(
            dim = policy.dim_hidden, num_actions = policy.dim_action,
            num_contacts = n_aux_ch, num_feet = n_aux_feet,
            bin_width = task.contact_bin_width,
            first_contact = contact_first_contact,
            dim_critic = critic.dim_hidden
        ).to(dev)
        if (not is_cmd and use_contact_aux) else None
    )
    if exists(contact_head):
        print(
            f'[{task.name}] contact_aux: ch={contact_channels}({n_aux_ch}), fc={contact_first_contact}, '
            f'bins={contact_head.num_bins}x{contact_head.bin_width}, cens={contact_censored_windows}, '
            f'params={sum(p.numel() for p in contact_head.parameters()):,}',
            flush = True,
        )

    best_score, best_metrics, history, streak = -1e9, {}, [], 0

    def eval_and_save(eval_policy, it: int, steps: int, extra_h: dict) -> bool:
        nonlocal best_score, best_metrics, streak
        ev = evaluate_policy(model, task, eval_policy, dev, skills_root = root, cam_rig = cam_rig, seed = 91_000 + it)
        score = float(ev.get('primary_score', ev.get('mean_upright', 0.)))
        history.append(dict(iter = it, steps = steps, **extra_h, **ev))
        print(f'[{task.name} {algo.upper()} it {it:3d}] {ev}', flush = True)

        if score >= best_score:
            best_score, best_metrics = score, ev
            if is_cmd:
                save_commander(out_dir, eval_policy, world_model = wm, metrics = ev, extra = dict(iter = it, algo = algo))
            else:
                save_skill(out_dir, eval_policy, base_init_hash = base_hash, world_model = wm, metrics = ev, extra = dict(iter = it, algo = algo))

        streak = (streak + 1) if task.is_converged(ev) else 0
        clear_accel_cache(dev)
        return streak >= 2

    try:
        if same_resume:
            ev0 = evaluate_policy(model, task, policy, dev, skills_root = root, cam_rig = cam_rig, seed = 91_000)
            best_score, best_metrics = float(ev0.get('primary_score', 0.)), ev0
            print(f'[{task.name} INIT it   0] {ev0}', flush = True)

        if algo == 'supermimic':
            train_wm_bptt(
                policy, task, envs, wm, critic, reward_fn, supermimic,
                cam = cam, contact_head = contact_head, contact_aux_weight = contact_aux_weight,
                contact_ch_slice = contact_ch_slice, contact_censored_windows = contact_censored_windows,
                emp = emp, warmstart = exists(warmstart_from), same_resume = same_resume,
                adv_imag_push = adv_imag_push,
                iters = iters, eval_every = eval_every, eval_and_save = eval_and_save, device = dev
            )
        else:
            train_ppo_cotrain(
                policy, task, envs, critic, reward_fn,
                world_model = wm, supermimic = supermimic, cam = cam,
                contact_head = contact_head, contact_aux_weight = contact_aux_weight,
                contact_ch_slice = contact_ch_slice, contact_censored_windows = contact_censored_windows,
                emp = emp,
                cotrain = (algo == 'cotrain'), cotrain_stop_frac = cotrain_stop_frac, bptt_updates = bptt_updates,
                warmstart = exists(warmstart_from), same_resume = same_resume,
                same_sensor_warmstart = same_sensor_ws if not is_cmd else False,
                adv_critic_push = adv_critic_push, adv_imag_push = adv_imag_push,
                iters = iters, rollout_steps = rollout_steps, eval_every = eval_every,
                eval_and_save = eval_and_save, device = dev
            )

        ckpt_file = out_dir / ('commander.pt' if is_cmd else 'policy.pt')
        if save_video and ckpt_file.exists():
            loader = load_commander if is_cmd else load_skill
            best_pol, _, _ = loader(out_dir, device = dev, sensor_encoder_factory = make_sensor_encoder)
            evaluate_policy(model, task, best_pol, dev, skills_root = root, cam_rig = cam_rig, render_path = out_dir / 'eval.mp4', seed = 99_000)

        payload = dict(task = task.name, algo = algo, best_metrics = best_metrics, history = history)
        (out_dir / 'eval.json').write_text(json.dumps(payload, indent = 2))
        return best_metrics
    finally:
        if exists(emp):
            emp.close()

def train(
    task: str = 'gait',
    algo: str = 'supermimic',
    skills_root: str = './skills',
    iters: int = 260,
    num_envs: int = 16,
    rollout_steps: int = 96,
    seed: int = 42,
    use_contact_aux: bool = True,
    contact_aux_weight: float = 0.08,
    contact_first_contact: bool = True,
    contact_channels: str = 'all',
    contact_censored_windows: bool = True,
    warmstart_from: str | None = None,
    cotrain_stop_frac: float = 0.65,
    bptt_updates: int = 2,
    adv_critic_push: float = 0.,
    adv_imag_push: float = 0.,
    phys_dr: float = 0.,
    eval_every: int = 65,
    save_video: bool = True,
    device: str | None = None,
    **task_kwargs
):
    return _run_training(
        resolve_task(task, TASKS, **task_kwargs),
        algo = algo, skills_root = skills_root, iters = iters, num_envs = num_envs,
        rollout_steps = rollout_steps, seed = seed, use_contact_aux = use_contact_aux,
        contact_aux_weight = contact_aux_weight,
        contact_first_contact = contact_first_contact,
        contact_channels = contact_channels,
        contact_censored_windows = contact_censored_windows,
        warmstart_from = warmstart_from,
        cotrain_stop_frac = cotrain_stop_frac, bptt_updates = bptt_updates,
        adv_critic_push = adv_critic_push, adv_imag_push = adv_imag_push, phys_dr = phys_dr,
        eval_every = eval_every, save_video = save_video, device = device
    )

def train_commander(
    task: str = 'gauntlet',
    skills: str | list[str] = 'gait,standup,dodge',
    algo: str = 'cotrain',
    skills_root: str | Path = './skills',
    iters: int = 100,
    num_envs: int = 16,
    rollout_steps: int = 64,
    seed: int = 42,
    cotrain_stop_frac: float = 0.60,
    bptt_updates: int = 2,
    freeze_tapped_sensor: bool = False,
    eval_every: int = 25,
    device: str | None = None,
    **task_kwargs
):
    return _run_training(
        resolve_task(task, COMMANDERS, **task_kwargs),
        skill_names = parse_csv(skills), algo = algo, skills_root = skills_root,
        iters = iters, num_envs = num_envs, rollout_steps = rollout_steps, seed = seed,
        cotrain_stop_frac = cotrain_stop_frac, bptt_updates = bptt_updates,
        freeze_tapped_sensor = freeze_tapped_sensor, eval_every = eval_every, device = device
    )

def eval_skill(
    task: str = 'gait',
    skill_dir: str | None = None,
    skills_root: str = './skills',
    num_episodes: int = 8,
    render: bool = True,
    seed: int = 99_000,
    device: str | None = None,
    **task_kwargs
):
    dev = select_device(device)
    t = resolve_task(task, TASKS, **task_kwargs)
    sdir = Path(skill_dir) if exists(skill_dir) else (Path(skills_root) / t.name)
    actor, _, _ = load_skill(sdir, device = dev, sensor_encoder_factory = make_sensor_encoder)
    ev = evaluate_policy(
        t.compile_model(), t, actor, dev,
        num_episodes = num_episodes, render_path = (sdir / 'eval.mp4') if render else None, seed = seed
    )
    print(f'[Eval Skill:{t.name}] {ev}', flush = True)
    return ev

def eval_commander(
    task: str = 'gauntlet',
    commander_dir: str | None = None,
    skills_root: str = './skills',
    num_episodes: int = 8,
    render: bool = True,
    seed: int = 99_000,
    device: str | None = None,
    **task_kwargs
):
    dev = select_device(device)
    t = resolve_task(task, COMMANDERS, **task_kwargs)
    cdir = Path(commander_dir) if exists(commander_dir) else (Path(skills_root) / '_commanders' / t.name)
    cmdr, _, _ = load_commander(cdir, device = dev, sensor_encoder_factory = make_sensor_encoder)
    ev = evaluate_policy(
        t.compile_model(), t, cmdr, dev,
        skills_root = skills_root, num_episodes = num_episodes,
        render_path = (cdir / 'eval.mp4') if render else None, seed = seed
    )
    print(f'[Eval Commander:{t.name}] {ev}', flush = True)
    return ev

def merge(
    skills: str | list[str] = 'gait,standup',
    out_name: str = 'merged',
    skills_root: str = './skills',
    method: str = 'ties',
    weights: str | list[float] | None = None,
    density: float = 0.6,
    dare_drop: float = 0.,
    scale: float = 1.
):
    names = parse_csv(skills)
    root = Path(skills_root)
    _, out = merge_skills(
        [root / n for n in names], root / out_name,
        method = method,
        weights = parse_csv(weights, float) if exists(weights) else None,
        skills_root = root, density = density, dare_drop = dare_drop, scale = scale, merged_name = out_name
    )
    print(f'[Merged] {names} ({method}) -> {out}', flush = True)
    return str(out)

def list_all(skills_root: str = './skills'):
    root = Path(skills_root)
    names = list_skills(root)
    print(f'Skills in {root}:')
    for n in names:
        m = json.loads((root / n / 'manifest.json').read_text())
        print(f'  {n:14s} | sensor={m.get("sensor_type", "none"):11s} | contacts={len(m.get("contact_bodies", []))} | metrics={m.get("metrics", {})}')
    cmd_root = root / '_commanders'
    if cmd_root.exists():
        for p in sorted(cmd_root.iterdir()):
            if (p / 'manifest.json').exists():
                m = json.loads((p / 'manifest.json').read_text())
                print(f'  [cmd] {p.name:8s} | skills={m.get("skill_names", [])} | metrics={m.get("metrics", {})}')
    return names

if __name__ == '__main__':
    fire.Fire(dict(
        train = train,
        train_commander = train_commander,
        eval_skill = eval_skill,
        eval_commander = eval_commander,
        merge = merge,
        list_all = list_all
    ))
