#!/usr/bin/env python3
# /// script
# requires-python = ">= 3.10"
# dependencies = [
#     "supermimic-pytorch>=0.3.1",
#     "x-mlps-pytorch==0.7.0",
#     "env-ssl-wrapper>=0.7.4",
#     "mujoco_warp_lucidrains_fork[mlx]>=0.0.8",
#     "memmap-replay-buffer>=0.3.0",
#     "x-ppo>=0.1.2",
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
Visuomotor MicroDuck off-center approach + power kick via SuperMimic
(alternating PPO <-> differentiable WorldModel BPTT + saliency NeuralHeadCam + bilateral SGS).
Actor sees only 34-d proprioception + 16x16x3 RGB head-camera pixels (VisionSimba);
zero privileged ball coordinates, zero manual approach or kick shaping, zero CPG/clock.
"""

from __future__ import annotations

import os
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')

from concurrent.futures import ThreadPoolExecutor
from functools import partial
import gc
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
from torch.nn import Linear, Module, RMSNorm, Sequential, SiLU, init
from torch.nn.utils import clip_grad_norm_, clip_grad_value_
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from einops import rearrange, reduce
from ema_pytorch import EMA
from env_ssl_wrapper.sgs import SGSWrapper, difficulty_frontier, difficulty_score_fn
from memmap_replay_buffer import StreamReplayBuffer
from mujoco_warp.mps.render import SUPPORTED_GEOM_TYPES
from mujoco_warp.mps.robot import BatchedEngine
from torch_einops_utils import frozen, pad_right_at_dim, safe_cat, temp_eval
from x_mlps_pytorch import VisionSimba
from x_mlps_pytorch.normed_mlp import MLP as NormedMLP

from supermimic_pytorch import Critic, HistoryWindow, SuperMimic, WelfordNormalizer, WorldModel, WorldModelTrainer

# constants

HERE = Path(__file__).resolve().parent
CONTROL_HZ = 50
N_SUBSTEPS = 5
PHYSICS_DT = 1. / (CONTROL_HZ * N_SUBSTEPS)
STEP_DT = PHYSICS_DT * N_SUBSTEPS
ACTION_SCALE = 1.0
KP_MULT = 3.0
KV = 0.1

BALL_RADIUS = 0.035
BALL_MASS = 0.015
BALL_ROLLING_FRIC = 0.004  # condim=6 turf rolling drag

VISION_H = 16
VISION_W = 16
VISION_C = 3
VISION_DIM = VISION_C * VISION_H * VISION_W
VIS_WINDOW = 2
OBS_WINDOW = 6
ACT_WINDOW = 3
HEAD_CAM_FOVY = 90.0
HEAD_CAM_PITCH_DEG = 36.0
FLOOR_RGB1 = (0.24, 0.34, 0.44)
FLOOR_RGB2 = (0.14, 0.22, 0.32)

NUM_JOINTS = 14
NUM_FEET = 2
NUM_CONTACTS = 3  # [left_foot_floor, right_foot_floor, foot_ball]
FEET = ('left', 'right')
WORLD_UP = np.array([0., 0., 1.], dtype = np.float64)
FALL_UPRIGHT_THR = 0.62
FALL_HEIGHT_THR = 0.075

# 64-d privileged state (WM / NeuralHeadCam / Critic only; actor sees [0:34] + 16x16x3 RGB):
#   [0:34]  g(3), ang_local(3), q_rel(14), dq(14)
#   [34:46] ball_rel_h(3), ball_vel_h(3), bx_prog(1), by_drift(1), bz(1), bvel_w(3)
#   [46:64] lin_h(3), trunk_h(1), foot_min_z(2), foot_flat(2), foot_vxy_h(4), foot_ball_d(2),
#           duck_x, sin_yaw, cos_yaw, duck_y

DIM_PROPRIO = 34
DIM_STATE = 64
DIM_OBS_STEP = DIM_PROPRIO + VISION_DIM

SGS_LADDER = (
    dict(bx_range = (0.15, 0.25), by_range = ( 0.05,  0.13), max_slope = 0.75, diff = 0, name = 'Near-L'),
    dict(bx_range = (0.15, 0.25), by_range = (-0.13, -0.05), max_slope = 0.75, diff = 0, name = 'Near-R'),
    dict(bx_range = (0.21, 0.33), by_range = ( 0.08,  0.17), max_slope = 0.75, diff = 1, name = 'Mid-L'),
    dict(bx_range = (0.21, 0.33), by_range = (-0.17, -0.08), max_slope = 0.75, diff = 1, name = 'Mid-R'),
    dict(bx_range = (0.26, 0.40), by_range = ( 0.11,  0.20), max_slope = 0.75, diff = 2, name = 'Far-L'),
    dict(bx_range = (0.26, 0.40), by_range = (-0.20, -0.11), max_slope = 0.75, diff = 2, name = 'Far-R'),
)

EVAL_SHOTS = (
    dict(bx = 0.22, by =  0.11, title = '1. LEFT (+11cm, x=22cm)'),
    dict(bx = 0.22, by = -0.11, title = '2. RIGHT (-11cm, x=22cm)'),
    dict(bx = 0.32, by =  0.15, title = '3. FAR-LEFT (+15cm, x=32cm)'),
    dict(bx = 0.32, by = -0.15, title = '4. FAR-RIGHT (-15cm, x=32cm)'),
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

def ensure_microduck_mjcf_dir() -> Path:
    rel = Path('microduck_rl/src/mjlab_microduck/robot/microduck')
    for root in (HERE, HERE.parent):
        if (root / rel / 'scene.xml').exists():
            return root / rel
    subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/pollen-robotics/microduck_rl', str(HERE.parent / 'microduck_rl')], check = True)
    return HERE.parent / rel

def head_camera_quat(pitch_down_deg: float = HEAD_CAM_PITCH_DEG) -> np.ndarray:
    w1, z1 = math.cos(-math.pi / 4.), math.sin(-math.pi / 4.)
    p = math.radians(-pitch_down_deg)
    w2, x2 = math.cos(0.5 * p), math.sin(0.5 * p)
    return np.array([w1 * w2, w1 * x2, z1 * x2, z1 * w2], dtype = np.float64)

# MuJoCo model compilation

def compile_vision_kick_model(mjcf_dir: Path) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(mjcf_dir / 'scene.xml'))

    # turf soccer ball (condim=6 rolling drag; duck feet stay condim=3)
    ball = spec.worldbody.add_body()
    ball.name = 'ball'
    ball.pos[:] = [0.22, 0., BALL_RADIUS]
    ball.add_freejoint().name = 'ball_free'

    bg = ball.add_geom()
    bg.name, bg.type, bg.mass = 'ball_geom', mujoco.mjtGeom.mjGEOM_SPHERE, BALL_MASS
    bg.size[:], bg.rgba[:] = [BALL_RADIUS, 0., 0.], [1., 0.4, 0.05, 1.]
    bg.contype, bg.conaffinity, bg.condim, bg.priority = 4, 8 | 16, 6, 1
    bg.friction[:], bg.solref[:] = [0.35, 0.005, BALL_ROLLING_FRIC], [0.006, 0.55]

    for g in spec.geoms:
        if g.name == 'floor':
            g.contype, g.conaffinity = 1 | 16, 1 | 4

    q_cam = head_camera_quat()
    for cam in spec.cameras:
        if cam.name == 'head_camera':
            cam.quat[:], cam.fovy = q_cam, HEAD_CAM_FOVY

    def add_marker(name, pos, size, rgba):
        m = spec.worldbody.add_geom()
        m.name, m.type = name, mujoco.mjtGeom.mjGEOM_BOX
        m.pos[:], m.size[:], m.rgba[:] = pos, size, rgba
        m.contype = m.conaffinity = 0

    add_marker('start_line', [0., 0., 0.0008], [0.006, 0.8, 0.0008], [0.25, 0.95, 0.55, 0.85])
    add_marker('target_horizon_bar', [3.2, 0., 0.14], [0.02, 1.6, 0.14], [0.10, 0.88, 0.28, 0.90])
    for dm in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0):
        major = abs(dm - round(dm)) < 1e-6
        add_marker(
            f'yardline_{int(round(dm * 10))}', [dm, 0., 0.0008],
            [0.008 if major else 0.004, 1.4, 0.0008],
            [0.95, 0.85, 0.25, 0.85] if major else [0.80, 0.88, 0.95, 0.45],
        )

    # foot-only ball-collision boxes
    m_tmp = spec.compile()
    for i in range(m_tmp.ngeom):
        mid = m_tmp.geom_dataid[i]
        mname = mujoco.mj_id2name(m_tmp, mujoco.mjtObj.mjOBJ_MESH, mid) if mid >= 0 else ''
        if mname not in ('sole_left', 'sole_right', 'foot_left', 'foot_right'):
            continue
        bname = mujoco.mj_id2name(m_tmp, mujoco.mjtObj.mjOBJ_BODY, m_tmp.geom_bodyid[i]) or ''
        box = spec.body(bname).add_geom()
        box.name, box.type = f'{bname}_{mname}_ball_box_{i}', mujoco.mjtGeom.mjGEOM_BOX
        box.pos[:], box.quat[:], box.size[:] = m_tmp.geom_pos[i], m_tmp.geom_quat[i], m_tmp.geom_size[i]
        box.contype, box.conaffinity, box.condim, box.density = 8, 4, 3, 0.
        box.solref[:], box.rgba[:] = [0.004, 0.40], [0., 0., 0., 0.]

    model = spec.compile()
    model.opt.timestep = PHYSICS_DT
    model.actuator_gainprm[:, 0] *= KP_MULT
    model.actuator_biasprm[:, 1] = -model.actuator_gainprm[:, 0]
    model.actuator_biasprm[:, 2] = -KV

    keep = {'floor', 'ball_geom', 'left_foot_collision', 'right_foot_collision'}
    for gi in range(model.ngeom):
        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gi) or ''
        if (model.geom_contype[gi] or model.geom_conaffinity[gi]) and gname not in keep and 'ball_box' not in gname:
            model.geom_condim[gi] = 1
    return model

# batched Metal GPU 16x16 head camera (single reused instance -> zero Metal leak)

class SingleHeadCamRenderer:
    def __init__(self, model: mujoco.MjModel, max_worlds: int, width: int = VISION_W, height: int = VISION_H):
        self.max_worlds = int(max_worlds)
        self.eng = BatchedEngine(model, nworld = self.max_worlds, coop = True, tree = False)
        self.eng._mbf_dirty = False

        self_bodies = set(range(1, mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'ball')))
        colors = dict(ball_geom = [1., 0.4, 0.05, 1.], target_horizon_bar = [0.1, 0.9, 0.28, 1.], floor = [*FLOOR_RGB1, 1.])
        gids, rgbas = [], []
        for g in range(model.ngeom):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ''
            if int(model.geom_type[g]) not in SUPPORTED_GEOM_TYPES or int(model.geom_bodyid[g]) in self_bodies or 'ball_box' in name:
                continue
            gids.append(g)
            rgbas.append(colors.get(name, list(model.geom_rgba[g])))

        self.rend = self.eng.make_renderer(
            model, camera = 'head_camera', width = width, height = height,
            geom_ids = gids, geom_rgba = np.array(rgbas, dtype = np.float32),
            checker_scale = 4.0, checker_rgb1 = FLOOR_RGB1, checker_rgb2 = FLOOR_RGB2,
            light_dir = (0., 0., 1.), haze_dist = 8.0,
        )
        self.last_hwc: np.ndarray | None = None

    def render_from_datas(self, datas: list[mujoco.MjData]) -> np.ndarray:
        n = len(datas)
        pad = datas + [datas[-1]] * (self.max_worlds - n) if n < self.max_worlds else datas[:self.max_worlds]
        self.eng.xpos = mx.array(np.stack([d.xpos for d in pad], 0).astype(np.float32))
        self.eng.xmat = mx.array(np.stack([d.xmat.reshape(-1, 3, 3) for d in pad], 0).astype(np.float32))
        self.eng.geom_xpos = mx.array(np.stack([d.geom_xpos for d in pad], 0).astype(np.float32))
        self.eng.geom_xmat = mx.array(np.stack([d.geom_xmat.reshape(-1, 3, 3) for d in pad], 0).astype(np.float32))
        self.eng._kin_dirty = False

        rgb = self.rend.render(self.eng)
        mx.eval(rgb)
        self.last_hwc = np.asarray(rgb, dtype = np.float32)[:n]
        return np.ascontiguousarray(self.last_hwc.transpose(0, 3, 1, 2)).reshape(n, -1)

# parallel visuomotor environments

class VisionKickEnvs:
    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        num_envs: int = 16,
        horizon: int = 220,
        default_cfg: dict = SGS_LADDER[0],
        seed: int = 0,
        reset_noise_scale: float = 1.0,
        cam_renderer: SingleHeadCamRenderer | None = None,
    ):
        self.model = model
        self.num_envs = int(num_envs)
        self.horizon = int(horizon)
        self.reset_noise_scale = float(reset_noise_scale)
        self.autoresets = False

        mid = lambda obj, name: mujoco.mj_name2id(model, obj, name)
        self.trunk_body = mid(mujoco.mjtObj.mjOBJ_BODY, 'trunk_base')
        self.ball_body = mid(mujoco.mjtObj.mjOBJ_BODY, 'ball')
        self.ball_geom = mid(mujoco.mjtObj.mjOBJ_GEOM, 'ball_geom')
        self.floor_geom = mid(mujoco.mjtObj.mjOBJ_GEOM, 'floor')

        trunk_jnt = int(model.body_jntadr[self.trunk_body])
        ball_jnt = mid(mujoco.mjtObj.mjOBJ_JOINT, 'ball_free')
        self.p_qpos_adr, self.p_qvel_adr = int(model.jnt_qposadr[trunk_jnt]), int(model.jnt_dofadr[trunk_jnt])
        self.ball_qpos_adr, self.ball_qvel_adr = int(model.jnt_qposadr[ball_jnt]), int(model.jnt_dofadr[ball_jnt])

        stand = model.key('STAND')
        self.home_qpos = stand.qpos[self.p_qpos_adr : self.p_qpos_adr + 7 + NUM_JOINTS].copy()
        self.home_joints = self.home_qpos[7:].copy()
        self.home_ctrl = stand.ctrl[:NUM_JOINTS].copy()
        self.jnt_lo, self.jnt_hi = model.jnt_range[trunk_jnt + 1 : trunk_jnt + 1 + NUM_JOINTS].T.copy()

        self.foot_geoms = np.array([mid(mujoco.mjtObj.mjOBJ_GEOM, f'{s}_foot_collision') for s in FEET], dtype = np.int64)
        self.foot_sizes = model.geom_size[self.foot_geoms].copy()
        self.foot_bodies = np.array([model.geom_bodyid[g] for g in self.foot_geoms], dtype = np.int64)
        self.foot_ball_boxes = {g for g in range(model.ngeom) if 'ball_box' in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or '')}
        non_foot = set(range(1, model.nbody)) - set(self.foot_bodies) - {self.ball_body}
        self.non_foot_geoms = {g for g in range(model.ngeom) if model.geom_bodyid[g] in non_foot}

        self.datas = [mujoco.MjData(model) for _ in range(self.num_envs)]
        self.rngs = [np.random.default_rng(seed + i) for i in range(self.num_envs)]
        self.cfgs = [dict(default_cfg) for _ in range(self.num_envs)]
        self.steps = np.zeros(self.num_envs, dtype = np.int64)
        self.ball_x0, self.ball_y0 = np.full(self.num_envs, 0.22), np.zeros(self.num_envs)
        self.ep_max_dist, self.ep_peak_vx = np.zeros(self.num_envs), np.zeros(self.num_envs)
        self.ep_kicked = np.zeros(self.num_envs, dtype = bool)

        self.states = np.zeros((self.num_envs, DIM_STATE), dtype = np.float32)
        self.visions = np.zeros((self.num_envs, VISION_DIM), dtype = np.float32)
        self.last_next_state = None
        self.last_next_contacts = None

        self._vbufs = [np.zeros(6) for _ in range(self.num_envs)]
        self._pool = ThreadPoolExecutor(max_workers = min(8, max(1, self.num_envs))) if self.num_envs > 1 else None
        self._owns_cam = not exists(cam_renderer)
        self.cam_renderer = default(cam_renderer, SingleHeadCamRenderer(model, self.num_envs))
        self.reset()

    def close(self):
        if exists(self._pool):
            self._pool.shutdown(wait = False)
            self._pool = None
        if self._owns_cam:
            self.cam_renderer = None

    def get_state_dict(self) -> dict[str, np.ndarray]:
        return dict(phys = self.states.copy(), vision = self.visions.copy())

    def _contacts(self, d: mujoco.MjData) -> tuple[np.ndarray, bool]:
        c = np.zeros(NUM_CONTACTS, dtype = np.float32)
        non_foot_floor = False
        fg0, fg1 = int(self.foot_geoms[0]), int(self.foot_geoms[1])
        fl, bg = self.floor_geom, self.ball_geom

        for ci in range(d.ncon):
            g1, g2 = int(d.contact[ci].geom1), int(d.contact[ci].geom2)
            if g1 == fl or g2 == fl:
                other = g2 if g1 == fl else g1
                if other == fg0: c[0] = 1.
                elif other == fg1: c[1] = 1.
                elif other in self.non_foot_geoms: non_foot_floor = True
            elif (g1 == bg or g2 == bg) and (g2 if g1 == bg else g1) in self.foot_ball_boxes:
                c[2] = 1.
        return c, non_foot_floor

    def _extract_state(self, i: int, d: mujoco.MjData):
        qa, va, tb, vbuf = self.p_qpos_adr, self.p_qvel_adr, self.trunk_body, self._vbufs[i]
        trunk_pos = d.xpos[tb].copy()
        g = -(d.xmat[tb].reshape(3, 3).T @ WORLD_UP)
        upright, trunk_h = float(-g[2]), float(trunk_pos[2])

        mujoco.mj_objectVelocity(self.model, d, mujoco.mjtObj.mjOBJ_BODY, tb, vbuf, 0)
        lin_w = vbuf[3:6].copy()
        mujoco.mj_objectVelocity(self.model, d, mujoco.mjtObj.mjOBJ_BODY, tb, vbuf, 1)
        ang_l = vbuf[0:3].copy()

        qw, qx, qy, qz = d.qpos[qa + 3 : qa + 7]
        yaw = math.atan2(2. * (qw * qz + qx * qy), 1. - 2. * (qy * qy + qz * qz))
        cy, sy = math.cos(yaw), math.sin(yaw)
        rot_h = lambda v: np.array([cy * v[0] + sy * v[1], -sy * v[0] + cy * v[1], v[2]])

        ball_pos = d.qpos[self.ball_qpos_adr : self.ball_qpos_adr + 3].copy()
        ball_vel = d.qvel[self.ball_qvel_adr : self.ball_qvel_adr + 3].copy()
        f_min_z, f_flat, f_vxy, f_ball_d = np.empty(2), np.empty(2), np.empty(4), np.empty(2)

        for fi in range(NUM_FEET):
            gid = int(self.foot_geoms[fi])
            fR, fpos = d.geom_xmat[gid].reshape(3, 3), d.geom_xpos[gid]
            f_min_z[fi] = float(fpos[2]) - float(np.abs(fR[2, :]) @ self.foot_sizes[fi])
            f_flat[fi] = abs(float(fR[2, 2]))
            mujoco.mj_objectVelocity(self.model, d, mujoco.mjtObj.mjOBJ_BODY, int(self.foot_bodies[fi]), vbuf, 0)
            f_vxy[2 * fi : 2 * fi + 2] = [cy * vbuf[3] + sy * vbuf[4], -sy * vbuf[3] + cy * vbuf[4]]
            f_ball_d[fi] = float(np.linalg.norm(fpos - ball_pos))

        bx_prog = float(ball_pos[0] - self.ball_x0[i])
        by_drift = float(ball_pos[1] - self.ball_y0[i])
        st = np.concatenate([
            g, ang_l, d.qpos[qa + 7 : qa + 7 + NUM_JOINTS] - self.home_joints, d.qvel[va + 6 : va + 6 + NUM_JOINTS],
            rot_h(ball_pos - trunk_pos), rot_h(ball_vel), [bx_prog, by_drift, ball_pos[2], *ball_vel],
            rot_h(lin_w), [trunk_h], f_min_z, f_flat, f_vxy, f_ball_d, [float(trunk_pos[0]), sy, cy, float(trunk_pos[1])],
        ]).astype(np.float32)
        return st, upright, trunk_h, bx_prog, float(ball_vel[0])

    def _reset_one(self, i: int, cfg: dict | None = None, shot: dict | None = None, render: bool = True):
        cfg = dict(default(cfg, self.cfgs[i]))
        self.cfgs[i] = cfg
        d, rng, qa, ba = self.datas[i], self.rngs[i], self.p_qpos_adr, self.ball_qpos_adr

        mujoco.mj_resetData(self.model, d)
        d.qvel[:] = 0.
        d.qpos[qa : qa + 7 + NUM_JOINTS] = self.home_qpos

        s = self.reset_noise_scale
        if s > 0. and not exists(shot):
            yaw0 = float(s * rng.uniform(-0.04, 0.04))
            d.qpos[qa + 2] += float(s * rng.uniform(0., 0.004))
            d.qpos[qa + 3 : qa + 7] = [math.cos(0.5 * yaw0), 0., 0., math.sin(0.5 * yaw0)]
            d.qpos[qa + 7 : qa + 7 + NUM_JOINTS] += s * rng.uniform(-0.025, 0.025, size = NUM_JOINTS)

        if exists(shot):
            bx, by = float(shot['bx']), float(shot['by'])
        else:
            bx = float(rng.uniform(*cfg['bx_range']))
            slope = float(cfg.get('max_slope', 0.75)) * bx
            lo, hi = np.clip(cfg['by_range'], -slope, slope)
            by = float(rng.uniform(min(lo, hi), max(lo, hi)))

        d.qpos[ba : ba + 7] = [bx, by, BALL_RADIUS, 1., 0., 0., 0.]
        d.ctrl[:NUM_JOINTS] = self.home_ctrl
        mujoco.mj_forward(self.model, d)

        self.steps[i], self.ball_x0[i], self.ball_y0[i] = 0, bx, by
        self.ep_max_dist[i], self.ep_peak_vx[i], self.ep_kicked[i] = 0., 0., False
        self.states[i] = self._extract_state(i, d)[0]
        if render:
            self.visions[:] = self.cam_renderer.render_from_datas(self.datas)

    def reset_at(self, idx: int, seed = None, options = None):
        i = int(idx)
        cfg = options.get('reset_to_state') if isinstance(options, dict) else None
        self._reset_one(i, cfg = cfg, render = True)
        return dict(phys = self.states[i].copy(), vision = self.visions[i].copy()), dict()

    def reset(self, *, seed = None, options = None):
        cfgs = options.get('reset_to_state') if isinstance(options, dict) else None
        per_env = isinstance(cfgs, list) and len(cfgs) == self.num_envs
        for i in range(self.num_envs):
            self._reset_one(i, cfg = cfgs[i] if per_env else cfgs, render = False)
        self.visions[:] = self.cam_renderer.render_from_datas(self.datas)
        return self.get_state_dict(), dict()

    def _step_one(self, idx: int) -> tuple[np.ndarray, bool]:
        d = self.datas[idx]
        c_any, nf_any = np.zeros(NUM_CONTACTS, dtype = np.float32), False
        for _ in range(N_SUBSTEPS):
            mujoco.mj_step(self.model, d, nstep = 1)
            c_sub, nf_sub = self._contacts(d)
            c_any = np.maximum(c_any, c_sub)
            nf_any |= nf_sub
        return c_any, nf_any

    def step(self, actions: np.ndarray):
        a = np.clip(np.asarray(actions, dtype = np.float64), -1., 1.)
        for i in range(self.num_envs):
            self.datas[i].ctrl[:NUM_JOINTS] = np.clip(self.home_ctrl + ACTION_SCALE * a[i], self.jnt_lo, self.jnt_hi)

        sub_res = list(self._pool.map(self._step_one, range(self.num_envs))) if exists(self._pool) else [self._step_one(i) for i in range(self.num_envs)]
        next_visions = self.cam_renderer.render_from_datas(self.datas)
        next_hwc = self.cam_renderer.last_hwc.copy()
        next_states = np.empty_like(self.states)
        next_contacts = np.zeros((self.num_envs, NUM_CONTACTS), dtype = np.float32)
        terms = np.zeros(self.num_envs, dtype = bool)
        truncs = np.zeros(self.num_envs, dtype = bool)
        sgs_success = np.zeros(self.num_envs, dtype = np.float32)

        for i, d in enumerate(self.datas):
            self.steps[i] += 1
            if not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()):
                next_states[i], terms[i] = self.states[i], True
            else:
                st, upright, trunk_h, bx_prog, bvx = self._extract_state(i, d)
                c, nf_floor = sub_res[i]
                next_states[i], next_contacts[i] = st, c
                self.ep_kicked[i] |= bool(c[2] > 0.5)
                self.ep_max_dist[i] = max(self.ep_max_dist[i], bx_prog)
                self.ep_peak_vx[i] = max(self.ep_peak_vx[i], bvx)

                fell = (upright < FALL_UPRIGHT_THR) or (trunk_h < FALL_HEIGHT_THR) or nf_floor
                terms[i] = fell
                truncs[i] = (not fell) and (self.steps[i] >= self.horizon)
                if truncs[i]:
                    scale = float(self.cfgs[i].get('sgs_dist_scale', 0.85))
                    sgs_success[i] = float(np.clip(self.ep_max_dist[i] / scale, 0., 1.))
            self.states[i] = next_states[i]

        self.visions[:] = next_visions
        self.last_next_state = dict(phys = next_states.copy(), vision = next_visions.copy())
        self.last_next_contacts = next_contacts.copy()

        info = dict(contacts = next_contacts, sgs_success = sgs_success, ep_max_dist = self.ep_max_dist.copy(), ep_peak_vx = self.ep_peak_vx.copy(), ep_kicked = self.ep_kicked.copy(), hwc = next_hwc)
        return dict(phys = next_states, vision = next_visions), np.zeros(self.num_envs, dtype = np.float32), terms, truncs, info

# pure turf kick reward & termination (zero manual approach or kick shaping)

def kick_termination(next_states: Tensor | dict, references = None, *, tilt_thresh = 0.64, tilt_sharpness = 18., height_thresh = 0.078, height_sharpness = 80.) -> Tensor:
    s = next_states['phys'] if isinstance(next_states, dict) else next_states
    p_tilt = torch.sigmoid((tilt_thresh - (-s[..., 2])) * tilt_sharpness)
    p_low = torch.sigmoid((height_thresh - s[..., 49]) * height_sharpness)
    return (1. - (1. - p_tilt) * (1. - p_low)).clamp(0., 1.)

def kick_termination_gate(next_states: Tensor | dict, references = None) -> Tensor:
    return kick_termination(next_states, tilt_thresh = 0.56, tilt_sharpness = 35., height_thresh = 0.068, height_sharpness = 180.)

class PureTurfKickReward(Module):
    def forward(self, next_states: Tensor | dict, references = None, **_) -> Tensor:
        s = next_states['phys'] if isinstance(next_states, dict) else next_states
        bx, bvx, h, dq = s[..., 40], s[..., 43], s[..., 49], s[..., 20:34]
        upright = (-s[..., 2]).clamp(-1., 1.)

        stand = torch.sigmoid((upright - 0.80) * 16.) * torch.sigmoid((h - 0.092) * 65.)
        r_kick = stand * (9. * F.relu(bx).clamp(max = 6.) + 4.5 * F.relu(bvx).clamp(max = 6.) - 2. * F.relu(-bx).clamp(max = 2.))
        r_nofall = (
            - 5. * (1. - upright).square()
            - 40. * F.relu(0.102 - h).square()
            - 10. * kick_termination(s)
            - 24. * kick_termination_gate(s)
            - 0.002 * dq.square().mean(dim = -1)
        )
        return (r_kick + r_nofall) * 0.25

# networks

class VisionKickActor(Module):
    def __init__(self, obs_window = OBS_WINDOW, action_window = ACT_WINDOW, dim_hidden = 256, depth = 3, dim_vis = 128):
        super().__init__()
        self.obs_window, self.action_window, self.vis_window = obs_window, action_window, VIS_WINDOW
        self.dim_action, self.dim_obs_step = NUM_JOINTS, DIM_OBS_STEP
        self.dim_act_flat = action_window * NUM_JOINTS

        self.obs_history = HistoryWindow(obs_window, DIM_OBS_STEP, pad_mode = 'replicate')
        self.action_history = HistoryWindow(action_window, NUM_JOINTS, lag = 1, pad_mode = 'zero')

        self.proprio_norm = WelfordNormalizer(DIM_PROPRIO)
        self.net = NormedMLP(obs_window * DIM_PROPRIO + self.dim_act_flat, *([dim_hidden] * depth), NUM_JOINTS, activation = SiLU())
        init.orthogonal_(self.net.layers[-1][0].weight, gain = 0.01)
        init.zeros_(self.net.layers[-1][0].bias)

        self.cmd_embed = Sequential(Linear(3, 64), SiLU(), Linear(64, dim_hidden))
        self.cmd_to_act = Linear(64, NUM_JOINTS)
        for layer in (self.cmd_embed[-1], self.cmd_to_act):
            init.zeros_(layer.weight)
            init.zeros_(layer.bias)

        self.vision_encoder = VisionSimba(
            channels = VIS_WINDOW * VISION_C, dim = 32, dim_out = dim_vis, depth = 2,
            expansion_factor = 2.0, dim_proj = 16, image_size = (VISION_H, VISION_W), coord_conv = True,
        )
        self.vision_norm = RMSNorm(dim_vis)

        self.vis_to_cmd = Sequential(Linear(dim_vis, 64), SiLU(), Linear(64, 3))
        init.orthogonal_(self.vis_to_cmd[-1].weight, gain = 0.02)
        with torch.no_grad():
            self.vis_to_cmd[-1].bias.copy_(as_tensor([0.65, 0., 0.]))

        self.vis_to_hid = Sequential(Linear(dim_vis, dim_hidden), SiLU(), Linear(dim_hidden, dim_hidden))
        self.vis_to_act = Linear(dim_vis, NUM_JOINTS)
        for layer in (self.vis_to_hid[-1], self.vis_to_act):
            init.orthogonal_(layer.weight, gain = 0.005)
            init.zeros_(layer.bias)

    def warmstart_from_gait(self, ckpt_path: str | Path) -> str:
        ck = torch.load(ckpt_path, map_location = 'cpu', weights_only = False)
        dst, loaded_cmd = self.state_dict(), False
        for k, v in ck['actor'].items():
            if k in dst and dst[k].shape == v.shape:
                dst[k].copy_(v)
                loaded_cmd |= k.startswith('cmd_embed')
        self.load_state_dict(dst)

        if 'obs_normalizer' in ck:
            on, dev = ck['obs_normalizer'], self.proprio_norm.mean.device
            self.proprio_norm.init_stats(torch.zeros(1, DIM_PROPRIO, device = dev))
            self.proprio_norm.mean.copy_(on['mean'][:DIM_PROPRIO].to(dev))
            self.proprio_norm.m2.copy_(on['m2'][:DIM_PROPRIO].to(dev))
            self.proprio_norm.count.copy_(on['count'].to(dev))
            self.proprio_norm.freeze()
        return 'VelGait' if loaded_cmd else 'StraightGait'

    def forward(self, x: Tensor | tuple[Tensor, ...]) -> Tensor:
        x = cat(x, dim = -1) if isinstance(x, (list, tuple)) else x
        lead, x = x.shape[:-1], x.reshape(-1, x.shape[-1])
        obs_tot = self.obs_window * self.dim_obs_step
        obs_flat, act_flat = x[:, :obs_tot], x[:, obs_tot : obs_tot + self.dim_act_flat]
        if act_flat.shape[-1] < self.dim_act_flat:
            act_flat = pad_right_at_dim(act_flat, self.dim_act_flat - act_flat.shape[-1], dim = -1)

        obs_w = rearrange(obs_flat, 'b (w d) -> b w d', w = self.obs_window, d = self.dim_obs_step)
        proprio_flat = rearrange(self.proprio_norm.normalize(obs_w[:, :, :DIM_PROPRIO]), 'b w d -> b (w d)')
        vis_img = rearrange(obs_w[:, -self.vis_window:, DIM_PROPRIO:], 'b w (c h w2) -> b (w c) h w2', c = VISION_C, h = VISION_H, w2 = VISION_W)
        v_feat = self.vision_norm(self.vision_encoder(vis_img))

        c_mid = self.cmd_embed[1](self.cmd_embed[0](self.vis_to_cmd(v_feat).tanh()))
        c_hid, c_res = self.cmd_embed[2](c_mid), self.cmd_to_act(c_mid)
        v_hid, v_res = self.vis_to_hid(v_feat), self.vis_to_act(v_feat)

        h = cat((proprio_flat, (act_flat * (ACTION_SCALE / 0.5)).clamp(-1., 1.)), dim = -1)
        for li, layer in enumerate(self.net.layers):
            h = layer(h)
            if li == 0:
                h = h + c_hid + v_hid

        base_scaled = ((h + c_res).tanh() * (0.5 / ACTION_SCALE)).clamp(-0.98, 0.98)
        return (torch.atanh(base_scaled) + v_res).tanh().reshape(*lead, NUM_JOINTS)

class NeuralHeadCam(Module):
    def __init__(self, state_normalizer: WelfordNormalizer, dim_hidden: int = 384):
        super().__init__()
        self.state_normalizer = state_normalizer
        self.net = NormedMLP(DIM_STATE, dim_hidden, dim_hidden, VISION_DIM, activation = SiLU())

    def forward(self, state: Tensor) -> Tensor:
        return self.net(self.state_normalizer.normalize(state)).sigmoid()

class PhysCritic(Critic):
    def forward(self, state, *args, **kwargs):
        return super().forward(state['phys'] if isinstance(state, dict) else state, *args, **kwargs)

class DeployPolicy:
    def __init__(self, actor: VisionKickActor, batch_size: int, device: torch.device, noise: float = 0.0):
        self.actor, self.noise, self.obs_cache = actor, float(noise), None
        self.action_cache = actor.action_history.init_cache(batch_size, device = device)
        self.ar_noise = torch.zeros((batch_size, actor.dim_action), device = device)

    def __call__(self, phys: Tensor, vision: Tensor) -> Tensor:
        obs_w, self.obs_cache = self.actor.obs_history.step(cat((phys[..., :DIM_PROPRIO], vision), dim = -1), self.obs_cache)
        past_act = self.actor.action_history.read(self.action_cache)
        self.ar_noise = 0.84 * self.ar_noise + math.sqrt(1. - 0.84 ** 2) * torch.randn_like(self.ar_noise)
        feat = safe_cat((rearrange(obs_w, 'b w d -> b (w d)'), rearrange(past_act, 'b w d -> b (w d)')), dim = -1)
        action = (self.actor(feat) + self.ar_noise * self.noise).clamp(-1., 1.)
        self.action_cache = self.actor.action_history.push(action, self.action_cache)
        return action

    def reset(self, done: Tensor):
        self.obs_cache = self.actor.obs_history.reset(self.obs_cache, done)
        self.action_cache = self.actor.action_history.reset(self.action_cache, done)
        self.ar_noise[done] = 0.

# evaluation & video rendering

def compose_tile(img: np.ndarray, eye_hwc: np.ndarray, title: str, sub: str, col: tuple[int, int, int]) -> np.ndarray:
    pil = Image.fromarray(img)
    dr = ImageDraw.Draw(pil)
    dr.rectangle([0, 0, img.shape[1], 36], fill = (15, 18, 26))
    dr.text((8, 4), title, fill = col)
    dr.text((8, 19), sub, fill = (225, 232, 240))

    eye_pil = Image.fromarray(np.clip(eye_hwc * 255. + 0.5, 0, 255).astype(np.uint8)).resize((64, 64), Image.NEAREST)
    x0, y0 = img.shape[1] - 72, 42
    dr.rectangle([x0 - 2, y0 - 13, x0 + 66, y0 + 66], fill = (15, 18, 26), outline = (110, 220, 255))
    dr.text((x0 + 1, y0 - 12), '16x16 EYE', fill = (140, 230, 255))
    pil.paste(eye_pil, (x0, y0))
    return np.asarray(pil)

@torch.no_grad()
def evaluate_vision_kick(
    model: mujoco.MjModel,
    actor: VisionKickActor,
    device: torch.device,
    *,
    cam_renderer: SingleHeadCamRenderer,
    reward_fn: PureTurfKickReward,
    horizon: int = 220,
    render_path: Path | None = None,
    render_title: str = 'VKICK',
) -> dict:
    n = len(EVAL_SHOTS)
    envs = VisionKickEnvs(model, num_envs = n, horizon = horizon, seed = 99_000, reset_noise_scale = 0., cam_renderer = cam_renderer)
    for i, shot in enumerate(EVAL_SHOTS):
        envs._reset_one(i, shot = shot, render = False)
    envs.visions[:] = cam_renderer.render_from_datas(envs.datas)
    init_hwc = cam_renderer.last_hwc.copy()

    pol = DeployPolicy(actor, n, device, noise = 0.)
    alive, fell, ret_acc = np.ones(n, dtype = bool), np.zeros(n, dtype = bool), np.zeros(n)
    traces = [[(0, envs.datas[i].qpos.copy(), init_hwc[i].copy(), 0., 0., False)] for i in range(n)] if exists(render_path) else None

    with temp_eval(actor):
        for t in range(1, horizon + 1):
            if not alive.any():
                break
            act = pol(as_tensor(envs.states, device = device), as_tensor(envs.visions, device = device)).cpu().numpy()
            next_obs, _, term, trunc, info = envs.step(act)
            ns = next_obs['phys']
            r_step = reward_fn(as_tensor(ns, device = device)).cpu().numpy()
            for i in np.flatnonzero(alive):
                ret_acc[i] += float(r_step[i])
                fell[i] |= bool(term[i])
                if exists(traces) and (t % 3 == 0 or term[i] or trunc[i]):
                    traces[i].append((t, envs.datas[i].qpos.copy(), info['hwc'][i].copy(), float(ns[i, 40]), float(ns[i, 43]), bool(term[i])))
                if term[i] or trunc[i]:
                    alive[i] = False

    clean_dist = np.array([0. if fell[i] else max(0., float(envs.ep_max_dist[i])) for i in range(n)])

    if exists(render_path):
        ren, d_r, cam = mujoco.Renderer(model, height = 240, width = 360), mujoco.MjData(model), mujoco.MjvCamera()
        cam.type, cam.azimuth, cam.elevation = mujoco.mjtCamera.mjCAMERA_FREE, 112., -24.
        frames = []
        for fi in range(max(len(tr) for tr in traces)):
            tiles = []
            for i, tr in enumerate(traces):
                st_t, qp, eye_hwc, dist_m, bvx, is_fall = tr[min(fi, len(tr) - 1)]
                d_r.qpos[:] = qp
                mujoco.mj_forward(model, d_r)
                dx, bx = float(d_r.xpos[envs.trunk_body, 0]), float(d_r.qpos[envs.ball_qpos_adr])
                cam.lookat[:] = [0.5 * (dx + bx) + 0.06, 0., 0.09]
                cam.distance = float(np.clip(0.75 + 0.95 * max(0.30, abs(bx - dx)), 0.78, 3.80))
                ren.update_scene(d_r, camera = cam)

                col = (255, 110, 110) if is_fall else ((110, 250, 155) if dist_m >= 0.40 else (235, 220, 120))
                sub = f'FALL @ t={st_t * STEP_DT:.2f}s | dist {dist_m:+.2f}m' if is_fall else f't={st_t * STEP_DT:.2f}s | dist {dist_m:+.2f}m | vx {bvx:+.2f}m/s | UPRIGHT'
                tiles.append(compose_tile(ren.render().copy(), eye_hwc, f'{render_title} | {EVAL_SHOTS[i]["title"]}', sub, col))
            frames.append(np.concatenate([np.concatenate(tiles[:2], axis = 1), np.concatenate(tiles[2:], axis = 1)], axis = 0))

        if frames:
            frames.extend([frames[-1]] * 6)
            render_path.parent.mkdir(parents = True, exist_ok = True)
            imageio.mimsave(render_path, frames, fps = max(10, CONTROL_HZ // 3))
        ren.close()

    envs.close()
    gc.collect()
    if device.type == 'mps':
        torch.mps.empty_cache()

    return dict(
        ev_return = float(ret_acc.mean()), ev_upright_surv = float((~fell).mean()),
        ev_clean_dist = float(clean_dist.mean()), ev_max_clean_dist = float(clean_dist.max()),
        ev_peak_vx = float(envs.ep_peak_vx.mean()), ev_max_vx = float(envs.ep_peak_vx.max()),
        ev_kick_rate = float(envs.ep_kicked.mean()), ev_per_shot_dist = [round(float(x), 3) for x in clean_dist],
    )

# training helpers

def saliency_cam_loss(pred_flat: Tensor, tgt_u8: Tensor) -> tuple[Tensor, float, float]:
    pred = rearrange(pred_flat, 'b (c h w) -> b c h w', c = VISION_C, h = VISION_H, w = VISION_W)
    tgt = rearrange(tgt_u8.float() / 255., 'b (c h w) -> b c h w', c = VISION_C, h = VISION_H, w = VISION_W)
    bg_mean = reduce(tgt, 'b c h w -> b c 1 1', 'mean')
    sal = reduce((tgt - bg_mean).square(), 'b c h w -> b 1 h w', 'sum')
    w, diff = 1. + 45. * sal, pred - tgt
    loss = (w * diff.square()).mean() + 0.20 * (w * diff.abs()).mean()

    with torch.no_grad():
        sq = diff.square()
        mse = float(sq.mean().item())
        fg_mask = (sal > 0.12).expand_as(sq)
        fg = float(sq[fg_mask].mean().item()) if fg_mask.any() else mse
    return loss, mse, fg

def store_po_rollout(buffer: StreamReplayBuffer, rollout):
    s = rollout.states['phys'].detach().cpu().numpy()
    ns = rollout.next_states['phys'].detach().cpu().numpy()
    v_u8 = np.clip(rollout.states['vision'].detach().cpu().numpy() * 255. + 0.5, 0, 255).astype(np.uint8)
    a = rollout.env_actions.detach().cpu().numpy()
    c = rollout.contacts.detach().cpu().numpy() if exists(rollout.contacts) else np.zeros((*s.shape[:2], NUM_CONTACTS), dtype = np.float32)
    term = rollout.terminated.detach().cpu().numpy()
    done = term | (rollout.truncated.detach().cpu().numpy() if exists(rollout.truncated) else False)
    is_real = np.ones(s.shape[0], dtype = bool)
    for t in range(s.shape[1]):
        buffer.store_steps(state = s[:, t], vision = v_u8[:, t], action = a[:, t], next_state = ns[:, t], contacts = c[:, t], terminal = term[:, t].astype(np.float32), is_real = is_real, end_episodes = done[:, t])

# training

def train(
    out_dir: str = './results_microduck_vision_kick',
    warmstart_from: str | None = None,
    resume_from: str | None = None,
    sgs_dist_scale: float = 0.85,
    seed: int = 42,
    num_cycles: int = 10,
    ppo_iterations: int = 45,
    sm_iterations: int = 10,
    num_envs: int = 16,
    horizon: int = 220,
    ppo_lr: float = 7.0e-5,
    ppo_init_std: float = 0.065,
    actor_lr: float = 1.8e-5,
    sm_continue_lr: float = 1.5e-5,
    sm_kl_weight: float = 1.5,
    eval_every: int = 15,
    save_video: bool = True,
    device: str | None = None,
):
    dev = select_device(device)
    torch.manual_seed(seed)
    np.random.seed(seed)
    out_path = Path(out_dir)
    out_path.mkdir(parents = True, exist_ok = True)

    wm_horizon, imag_horizon, collect_steps = 12, 24, 16
    wm_updates, policy_updates, critic_updates, batch_size = 12, 4, 4, 192
    warmup_steps, warmup_wm_updates, ppo_rollout_steps = 160, 260, 120
    sgs_threshold, sgs_target = 0.45, 0.55

    mj_model = compile_vision_kick_model(ensure_microduck_mjcf_dir())
    sgs_configs = [dict(c, sgs_dist_scale = float(sgs_dist_scale)) for c in SGS_LADDER]
    ladder_diff = [int(c['diff']) for c in sgs_configs]
    max_diff = max(ladder_diff)

    shared_cam = SingleHeadCamRenderer(mj_model, max_worlds = num_envs)
    raw_envs = VisionKickEnvs(mj_model, num_envs = num_envs, horizon = horizon, default_cfg = sgs_configs[0], seed = seed, cam_renderer = shared_cam)
    sgs_score = partial(
        difficulty_score_fn, difficulty = ladder_diff, target = sgs_target, kappa = 2.8, threshold = sgs_threshold,
        min_count = 10, kernel = 1, probe_offset = 1.0, probe_width = 0.65, probe_gain = 0.85,
        envelope_span = 1.0, envelope_width = 0.55, retain_weight = 0.18, unvisited_weight = 0.40, fallback = 0.0,
    )
    sgs_env = SGSWrapper(raw_envs, sgs_configs, success_fn = lambda *args: args[-1]['sgs_success'], autoresets = True, score_fn = sgs_score, window = 32, eps = 1e-4, seed = seed)
    sgs_env.reset()

    actor = VisionKickActor().to(dev)
    world_model = WorldModel(
        dim_state = DIM_STATE, dim_action = NUM_JOINTS, dim_sim_context = 0, dim_hiddens = (512, 512, 512),
        activation = SiLU(), normed_mlp = True, pred_residual_state = True, pred_terminal = False, pred_reward = False,
        num_contacts = NUM_CONTACTS, contact_loss_weight = 0.25, rollout_loss_decay = 0.95, state_noise_scale = 0.01, state_normalizer = True,
    ).to(dev)
    neural_cam = NeuralHeadCam(world_model.state_normalizer, dim_hidden = 384).to(dev)
    critic = PhysCritic(dim_state = DIM_STATE, dim_goal = 0, dim_sim_context = 0, dim_hiddens = (256, 256), activation = SiLU(), normed_mlp = True, state_normalizer = world_model.state_normalizer, state_noise_scale = 0.03).to(dev)
    reward_fn = PureTurfKickReward().to(dev)

    resumed, warmstart_tag = False, 'scratch'
    if exists(resume_from) and Path(resume_from).exists():
        ck = torch.load(resume_from, map_location = 'cpu', weights_only = False)
        for name, mod in (('actor', actor), ('world_model', world_model), ('neural_cam', neural_cam), ('critic', critic)):
            if name in ck:
                mod.load_state_dict(ck[name])
        resumed, warmstart_tag = True, f'RESUME({Path(resume_from).name})'
    elif exists(warmstart_from) and Path(warmstart_from).exists():
        warmstart_tag = actor.warmstart_from_gait(warmstart_from)

    ema_actor = EMA(actor, beta = 0.98, include_online_model = False, update_after_step = 0, update_every = 1).to(dev)
    state_to_obs = lambda s, _ = None: cat((s['phys'][..., :DIM_PROPRIO], s['vision']), dim = -1) if isinstance(s, dict) else cat((s[..., :DIM_PROPRIO], neural_cam(s)), dim = -1)

    supermimic = SuperMimic(
        actor = actor, world_model = world_model, critic = critic, use_ema_critic = True, critic_ema_decay = 0.99,
        state_to_obs = state_to_obs, obs_history = actor.obs_history, action_history = actor.action_history,
        obs_normalizer = False, reward_fn = reward_fn, termination_fn = kick_termination_gate,
        discount_factor = 0.99, observation_noise_scale = 0.0, use_median_grad_clip = True, risk_aversion = 0.0,
    ).to(dev)

    buffer = StreamReplayBuffer(
        num_streams = num_envs, capacity = 50_000,
        fields = dict(state = ('float', DIM_STATE), vision = ('uint8', VISION_DIM), action = ('float', NUM_JOINTS), next_state = ('float', DIM_STATE), contacts = ('float', NUM_CONTACTS), terminal = 'float', is_real = ('bool', (), False)),
    )
    real_only = dict(is_real = True)
    recent_mix = [(0.65, dict(max_age = 20_000)), (0.35, dict())]
    wm_fit_kwargs = dict(batch_size = batch_size, horizon = wm_horizon, fields = ('state', 'action', 'next_state', 'contacts'), sample_kwargs = dict(mixture = recent_mix))

    total_wm_steps = max(1, warmup_wm_updates + num_cycles * (ppo_iterations * 6 + sm_iterations * wm_updates))
    wm_trainer = WorldModelTrainer(world_model, lr = 5e-4, weight_decay = 1e-2, lr_end = 5e-5, total_steps = total_wm_steps)
    cam_opt = AdamW(neural_cam.parameters(), lr = 1.2e-3, weight_decay = 1e-4)
    critic_opt = AdamW(critic.parameters(), lr = 3e-4, weight_decay = 1e-5)
    deploy = DeployPolicy(actor, num_envs, dev, noise = 0.08)

    total_steps, best_score, t0 = 0, -1., time.perf_counter()
    wm_loss = cam_loss = fg_loss = 0.

    def fit_cam(n: int) -> tuple[float, float]:
        neural_cam.train()
        mse = fg = 0.
        for _ in range(n):
            b = buffer.sample(batch_size, horizon = 1, filter_fields = real_only, mixture = recent_mix, to_named_tuple = ('state', 'vision'), device = dev)
            loss, mse, fg = saliency_cam_loss(neural_cam(b.state[:, 0]), b.vision[:, 0])
            cam_opt.zero_grad(set_to_none = True)
            loss.backward()
            clip_grad_norm_(neural_cam.parameters(), 1.0)
            cam_opt.step()
        return mse, fg

    def collect_sm(n_steps: int, noise: float = 0.06):
        nonlocal total_steps
        deploy.noise = noise
        with temp_eval(actor), torch.no_grad():
            for _ in range(n_steps):
                cur_s, cur_v = raw_envs.states.copy(), raw_envs.visions.copy()
                v_u8 = np.clip(cur_v * 255. + 0.5, 0, 255).astype(np.uint8)
                act = deploy(as_tensor(cur_s, device = dev), as_tensor(cur_v, device = dev)).cpu().numpy()
                _, _, term, trunc, _ = sgs_env.step(act)
                ns, nc, done = raw_envs.last_next_state['phys'], raw_envs.last_next_contacts, term | trunc
                for i in range(num_envs):
                    buffer.store_step(i, state = cur_s[i], vision = v_u8[i], action = act[i], next_state = ns[i], contacts = nc[i], terminal = float(term[i]), is_real = True)
                    if done[i]:
                        buffer.end_episode(i)
                total_steps += num_envs
                if done.any():
                    deploy.reset(as_tensor(done, device = dev))

    def step_env(actions: Tensor):
        nonlocal total_steps
        _, _, term, trunc, _ = sgs_env.step(actions.cpu().numpy())
        total_steps += num_envs
        return raw_envs.last_next_state, None, term, trunc, dict(contacts = raw_envs.last_next_contacts)

    po = supermimic.policy_optimizer(
        method = 'ppo', lr = ppo_lr, lr_end = ppo_lr * 0.2, total_steps = max(1, ppo_iterations), critic_lr = 3e-4,
        init_action_std = ppo_init_std, min_action_std = 0.04, max_action_std = 0.30, action_clip = (-1., 1.),
        per_action_dim = True, entropy_weight = 5e-4, epochs = 4, minibatch_size = 192,
        world_model_trainer = None, on_rollout = partial(store_po_rollout, buffer), sync_ema_critic = True,
    )

    def save_ckpt(path: Path, eval_actor: Module):
        torch.save(dict(actor = eval_actor.state_dict(), world_model = world_model.state_dict(), neural_cam = neural_cam.state_dict(), critic = critic.state_dict()), path)

    def record_eval(prefix: str, eval_actor: Module, *, tag: str | None = None, title: str = 'VKICK', extra: str = '', show_rates: bool = False):
        nonlocal best_score
        star = int(round(difficulty_frontier(sgs_env.success_rates, sgs_env.counts, ladder_diff, threshold = sgs_threshold, min_count = 10, kernel = 1, fallback = -1.0)))
        active_diff = max(0, min(max_diff, star + 1))
        cfg = next((c for c in sgs_configs if int(c['diff']) == active_diff), sgs_configs[-1])
        mean_r = float(np.sum(sgs_env.probs.cpu().numpy() * np.asarray(ladder_diff, dtype = np.float64)))
        rates = [round(float(r), 3) for r in sgs_env.success_rates.nan_to_num(0.).cpu().numpy()]

        vid = (out_path / f'vision_kick2x2_{tag}.mp4') if (save_video and exists(tag)) else None
        ev = evaluate_vision_kick(mj_model, eval_actor, dev, cam_renderer = shared_cam, reward_fn = reward_fn, horizon = horizon, render_path = vid, render_title = title)

        r_str = f' | rates={rates}' if show_rates else ''
        print(
            f'[{prefix}] steps {total_steps:6d} | wm {wm_loss:.4f} fg {fg_loss:.4f}{extra} | '
            f'R{active_diff}({cfg["name"]} μR={mean_r:.1f}) | '
            f'cleanDist {ev["ev_clean_dist"]:.2f}m (max {ev["ev_max_clean_dist"]:.2f}m) | '
            f'peakVx {ev["ev_peak_vx"]:.2f}m/s (max {ev["ev_max_vx"]:.2f}) | '
            f'upSurv {ev["ev_upright_surv"] * 100:3.0f}% | hit {ev["ev_kick_rate"] * 100:3.0f}% | '
            f'ret {ev["ev_return"]:6.1f} | shots={ev["ev_per_shot_dist"]}{r_str} | {time.perf_counter() - t0:5.1f}s',
            flush = True,
        )

        shots = ev['ev_per_shot_dist']
        score = -1. if ev['ev_upright_surv'] < 0.99 else float(ev['ev_clean_dist'] + 0.60 * min(shots) + 0.15 * sum(d >= 0.25 for d in shots))
        if score > best_score:
            best_score = score
            save_ckpt(out_path / 'ckpt_best.pt', eval_actor)
            if save_video:
                evaluate_vision_kick(mj_model, eval_actor, dev, cam_renderer = shared_cam, reward_fn = reward_fn, horizon = horizon, render_path = out_path / 'vision_kick2x2_best.mp4', render_title = f'BEST {title}')
            print(f'  * [NEW BEST {title}] score={score:.3f} | cleanDist {ev["ev_clean_dist"]:.2f}m | maxVx {ev["ev_max_vx"]:.2f}m/s | shots={shots}', flush = True)

    print(f'[VisionKick] params={sum(p.numel() for p in actor.parameters()):,} | dev={dev} | init={warmstart_tag}', flush = True)
    collect_sm(warmup_steps, noise = 0.05 if resumed else 0.08)
    if not resumed:
        world_model.state_normalizer.update(buffer.sample(min(2048, total_steps), filter_fields = real_only, fields = ('state',), device = dev)['state'])

    n_warm = 60 if resumed else warmup_wm_updates
    wm_loss = wm_trainer.fit(buffer, n_warm, **wm_fit_kwargs)
    cam_loss, fg_loss = fit_cam(n_warm)
    record_eval('INIT', actor, tag = 'c0_init', title = 'INIT')
    save_ckpt(out_path / 'ckpt_c0_init.pt', actor)

    seed_horizon = max(OBS_WINDOW, ACT_WINDOW + 1)

    for cycle in range(1, num_cycles + 1):
        # phase A: on-policy PPO
        if ppo_iterations > 0:
            cycle_lr = ppo_lr * (0.92 ** (cycle - 1))
            std_c = max(0.042, ppo_init_std * (0.94 ** (cycle - 1)))
            po.enter_phase(lr = cycle_lr, lr_end = cycle_lr * 0.25, total_steps = ppo_iterations, action_std = std_c, reset_actor_optimizer = True, reset_critic_optimizer = False)
            sgs_env.reset()
            po.warmup_critic(raw_envs.get_state_dict, step_env, ppo_rollout_steps, num_rollouts = 4, min_rollouts = 1, target_ev = 0.65, verbose = True)

            for po_it in range(1, ppo_iterations + 1):
                stats = po.step(raw_envs.get_state_dict, step_env, ppo_rollout_steps)
                wm_loss = wm_trainer.fit(buffer, 6, **wm_fit_kwargs)
                cam_loss, fg_loss = fit_cam(8)
                if po_it % eval_every == 0 and po_it < ppo_iterations:
                    record_eval(f'PPO c{cycle} it{po_it:2d}', actor, title = f'C{cycle} PPO it{po_it}', extra = f' std {stats.action_std:.3f} R² {stats.critic_ev:.2f}')

            po.sync_target_critic()
            ema_actor.ema_model.load_state_dict(actor.state_dict())
            record_eval(f'PPO c{cycle} END', actor, tag = f'c{cycle}_ppo', title = f'C{cycle} PPO', show_rates = True)
            save_ckpt(out_path / f'ckpt_c{cycle}_ppo.pt', actor)

        # phase B: SuperMimic world-model BPTT
        if sm_iterations > 0:
            supermimic.sync_ema_critic()
            ema_actor.ema_model.load_state_dict(actor.state_dict())
            sgs_env.reset()
            deploy.reset(torch.ones(num_envs, dtype = torch.bool, device = dev))

            cur_lr = actor_lr if cycle == 1 else sm_continue_lr * (0.92 ** max(0, cycle - 2))
            actor_opt = AdamW(actor.parameters(), lr = cur_lr, betas = (0.9, 0.95), weight_decay = 1e-5)
            actor_sched = CosineAnnealingLR(actor_opt, T_max = max(1, sm_iterations * policy_updates), eta_min = cur_lr * 0.25)

            for it in range(1, sm_iterations + 1):
                collect_sm(collect_steps, noise = 0.05)
                wm_loss = wm_trainer.fit(buffer, wm_updates, **wm_fit_kwargs)
                cam_loss, fg_loss = fit_cam(wm_updates)

                actor.train()
                critic.train()
                for _ in range(policy_updates):
                    sb = buffer.sample(batch_size, horizon = seed_horizon, filter_fields = real_only, window_filter_mode = 'all', max_age = 16_000, fallback_on_empty = True, to_named_tuple = ('state', 'vision', 'action'), device = dev)
                    s0, v_f = sb.state[:, -1], sb.vision.float() / 255.
                    past_obs = cat((sb.state[:, :-1, :DIM_PROPRIO], v_f[:, :-1]), dim = -1)
                    past_act = sb.action[:, -(ACT_WINDOW + 1):-1]

                    rollout = supermimic(s0, past_obs = past_obs, past_actions = past_act, num_rollout_timesteps = imag_horizon, update_normalizer = False)
                    with torch.no_grad(), frozen(supermimic.target_critic, eval = True):
                        v0 = supermimic.target_critic(s0)

                    actor_loss = supermimic.actor_loss(rollout.rewards, pred_terminal = rollout.terminals, final_state = rollout.states[:, -1], baseline_value = v0, risk_aversion = 0.)
                    if sm_kl_weight > 0.:
                        actor_loss = actor_loss + sm_kl_weight * po.policy_kl_loss(ema_actor.ema_model, dict(phys = s0, vision = v_f[:, -1]), past_obs = past_obs, past_actions = past_act)

                    actor_opt.zero_grad()
                    actor_loss.backward()
                    clip_grad_norm_(actor.parameters(), 1.0)
                    clip_grad_value_(actor.parameters(), 0.1)
                    actor_opt.step()
                    actor_sched.step()
                    ema_actor.update()

                    for c_i in range(critic_updates):
                        if c_i % 2 == 0:
                            c_loss = supermimic.critic_loss(rollout.states, rollout.rewards, pred_terminal = rollout.terminals, lam = 0.95)
                        else:
                            rb = buffer.sample(batch_size, horizon = 20, max_age = 16_000, fallback_on_empty = True, to_named_tuple = ('state', 'next_state', 'terminal'), device = dev)
                            with torch.no_grad():
                                r_rews = reward_fn(rb.next_state)
                            c_loss = supermimic.critic_loss(cat((rb.state, rb.next_state[:, -1:]), dim = 1), r_rews, pred_terminal = rb.terminal, lam = 0.95)

                        critic_opt.zero_grad()
                        c_loss.backward()
                        clip_grad_norm_(critic.parameters(), 1.0)
                        critic_opt.step()
                        supermimic.update_ema()

                if it % 5 == 0 and it < sm_iterations:
                    record_eval(f'WM  c{cycle} it{it:2d}', ema_actor.ema_model, title = f'C{cycle} WM it{it}')

            actor.load_state_dict(ema_actor.ema_model.state_dict())
            supermimic.sync_ema_critic()
            record_eval(f'WM  c{cycle} END', actor, tag = f'c{cycle}_wm', title = f'C{cycle} WM', show_rates = True)
            save_ckpt(out_path / f'ckpt_c{cycle}_wm.pt', actor)

    raw_envs.close()
    save_ckpt(out_path / 'ckpt_final.pt', actor)
    print(f'[FINAL] total_steps={total_steps} | total_time={time.perf_counter() - t0:.1f}s | saved to {out_path}', flush = True)

def evaluate_ckpt(ckpt: str, out: str = 'eval_vision_kick.mp4', horizon: int = 220, title: str = 'EVAL', device: str | None = None):
    dev = select_device(device)
    mj_model = compile_vision_kick_model(ensure_microduck_mjcf_dir())
    actor = VisionKickActor().to(dev)
    actor.load_state_dict(torch.load(ckpt, map_location = 'cpu', weights_only = False)['actor'])
    ev = evaluate_vision_kick(
        mj_model, actor, dev,
        cam_renderer = SingleHeadCamRenderer(mj_model, len(EVAL_SHOTS)),
        reward_fn = PureTurfKickReward().to(dev),
        horizon = horizon,
        render_path = Path(out) if out else None,
        render_title = title,
    )
    print(json.dumps(ev, indent = 2), flush = True)
    return ev

if __name__ == '__main__':
    fire.Fire(dict(train = train, eval = evaluate_ckpt))
