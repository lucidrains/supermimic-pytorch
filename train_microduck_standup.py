# /// script
# requires-python = ">= 3.10"
# dependencies = [
#     "supermimic-pytorch>=0.3.1",
#     "memmap-replay-buffer>=0.3.0",
#     "mujoco>=3.2",
#     "ema-pytorch>=0.8.3",
#     "einops>=0.8.1",
#     "x-mlps-pytorch>=0.6.14",
#     "fire",
#     "imageio",
#     "imageio-ffmpeg",
#     "matplotlib",
#     "numpy",
#     "pillow",
# ]
# ///

"""
Train Pollen Robotics' MicroDuck to stand up from sitting, prone, side, and supine
using SuperMimic (differentiable WorldModel BPTT + exact K=25 7-DOF MuJoCo empowerment
+ clipped calm stand-up reward + batched WorldModel MPPI exploration).

Pass --use_contact_aux to enable 8-body anticipatory contact prediction
(2 feet + shins, hips, trunk, head; 0.40s lookahead):
    uv run train_microduck_standup.py --use_contact_aux
"""

from __future__ import annotations

import os
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')

from concurrent.futures import ProcessPoolExecutor
import json, math, subprocess, time
from pathlib import Path

import fire, imageio, mujoco
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import torch
import torch.nn.functional as F
from torch import Tensor, as_tensor
from torch.nn import Linear, Module, Sequential, SiLU, init
from torch.nn.utils import clip_grad_norm_, clip_grad_value_
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from einops import rearrange
from ema_pytorch import EMA
from memmap_replay_buffer import StreamReplayBuffer
from torch_einops_utils import frozen, pad_right_at_dim, safe_cat, temp_eval
from torch_einops_utils.shape import size
from x_mlps_pytorch.normed_mlp import MLP as NormedMLP

from supermimic_pytorch import AnticipatoryContactHead, Critic, HistoryWindow, SuperMimic, WelfordNormalizer, WorldModel, WorldModelTrainer

# physics & state constants (matching pollen-robotics/microduck_rl)

CONTROL_HZ, N_SUBSTEPS = 50, 5
PHYSICS_DT = 1. / (CONTROL_HZ * N_SUBSTEPS)
ACTION_SCALE, KP_MULT, KV = 1.0, 3.0, 0.1
TRUNK_BODY, NUM_JOINTS, NUM_FEET = 1, 14, 2
FEET, EVAL_POSES = ('left', 'right'), ('sitting', 'prone', 'side', 'supine')
# 8 anatomical body parts for stand-up contact anticipation (2 feet + 6 push-off / pivot parts)
CONTACT_BODIES = (
    ('left_foot',  'ankle_left'),
    ('right_foot', 'ankle_right'),
    ('left_shin',  'leg'),
    ('right_shin', 'leg_2'),
    ('left_hip',   'hip_l'),
    ('right_hip',  'hip_l_2'),
    ('trunk',      'trunk_base'),
    ('head',       'jaw_soft'),
)
CONTACT_BODY_NAMES = tuple(name for name, _ in CONTACT_BODIES)
NUM_BODY_CONTACTS = len(CONTACT_BODIES)
WORLD_UP = np.array([0., 0., 1.], dtype = np.float64)

SIT_Z, STAND_Z, STAND_HEAD_Z = 0.060, 0.115, 0.230
LEG_IDX, HEAD_IDX = [0, 1, 2, 3, 4, 9, 10, 11, 12, 13], [5, 6, 7, 8]
SIT_OVERRIDES = {1: 0.0, 2: -0.4079, 3: 1.35, 4: 0.0, 10: 0.0, 11: 0.4079, 12: -1.35, 13: 0.0}

# 49-d yaw-invariant state:
#   [0:3] g | [3:6] ang_local | [6:20] q_rel | [20:34] dq   (34-d deployable proprioception)
#   [34:37] lin_heading | [37] trunk_h | [38:40] foot_min_z | [40:42] foot_flat | [42:46] foot_vxy | [46] head_z | [47:49] rel_xy_heading
DIM_PROPRIO, DIM_EMP_STATE, DIM_STATE = 34, 47, 49

# helpers

def exists(v):
    return v is not None

def gauss(x: Tensor, sigma: float) -> Tensor:
    return (-(x / sigma).square()).exp()

def select_device(device_str: str | None = None) -> torch.device:
    if exists(device_str):
        return torch.device(device_str)
    return torch.device('cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu'))

def ensure_microduck_mjcf() -> Path:
    here = Path(__file__).resolve().parent
    rel = Path('microduck_rl/src/mjlab_microduck/robot/microduck/scene.xml')
    for root in (here, here.parent, Path.home() / 'dl'):
        if (root / rel).exists():
            return root / rel
    subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/pollen-robotics/microduck_rl', str(here.parent / 'microduck_rl')], check = True)
    return here.parent / rel

def build_microduck_model(mjcf_path: Path) -> mujoco.MjModel:
    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    model.opt.timestep = PHYSICS_DT
    model.actuator_gainprm[:, 0] *= KP_MULT
    model.actuator_biasprm[:, 1] = -model.actuator_gainprm[:, 0]
    model.actuator_biasprm[:, 2] = -KV
    for gi in range(model.ngeom):
        if (model.geom_contype[gi] or model.geom_conaffinity[gi]) and model.geom(gi).name not in ('floor', 'left_foot_collision', 'right_foot_collision'):
            model.geom_condim[gi] = 1
    return model

def euler_to_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = math.cos(0.5 * roll), math.sin(0.5 * roll), math.cos(0.5 * pitch), math.sin(0.5 * pitch), math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    return np.array([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy], dtype = np.float64)

# parallel MuJoCo stand-up environments

class MicroDuckStandUpEnvs:
    def __init__(self, model: mujoco.MjModel, num_envs: int = 16, seed: int = 0):
        self.model, self.num_envs, self.stage = model, num_envs, 0.0
        stand = model.key('STAND')
        self.home_qpos, self.home_ctrl = stand.qpos.copy(), stand.ctrl.copy()
        self.jnt_lo, self.jnt_hi = model.jnt_range[1:, 0].copy(), model.jnt_range[1:, 1].copy()

        self.sit_joints = self.home_qpos[7:].copy()
        for idx, val in SIT_OVERRIDES.items():
            self.sit_joints[idx] = val

        self.foot_geoms = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f'{s}_foot_collision') for s in FEET], dtype = np.int64)
        self.foot_sizes = model.geom_size[self.foot_geoms].copy()
        self.foot_bodies = np.array([model.geom_bodyid[g] for g in self.foot_geoms], dtype = np.int64)
        self.head_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'jaw_soft')
        self.floor_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'floor')
        self._body_to_channel = {
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, mj_body): ch
            for ch, (_, mj_body) in enumerate(CONTACT_BODIES)
        }

        self.datas = [mujoco.MjData(model) for _ in range(num_envs)]
        self.rngs = [np.random.default_rng(seed + i) for i in range(num_envs)]
        self.steps = np.zeros(num_envs, dtype = np.int64)
        self.xy0 = np.zeros((num_envs, 2), dtype = np.float64)
        self.states = np.zeros((num_envs, DIM_STATE), dtype = np.float32)
        self.contacts = np.zeros((num_envs, NUM_FEET), dtype = np.float32)
        self.body_contacts = np.zeros((num_envs, NUM_BODY_CONTACTS), dtype = np.float32)
        self.env_poses = ['sitting'] * num_envs
        self._vel = np.zeros(6, dtype = np.float64)
        self._settle_data = mujoco.MjData(model)
        self._pose_bank = self._build_pose_bank(seed + 44_444)
        for i in range(num_envs):
            self.reset_train(i)

    def _settle(self, roll: float, pitch: float, yaw: float, q_joints: np.ndarray, drop_z: float, steps: int) -> np.ndarray:
        d = self._settle_data
        mujoco.mj_resetData(self.model, d)
        d.qpos[:], d.qpos[:3], d.qpos[3:7] = self.home_qpos, (0.0, 0.0, drop_z), euler_to_quat(roll, pitch, yaw)
        d.qpos[7:] = np.clip(q_joints, self.jnt_lo + 0.03, self.jnt_hi - 0.03)
        d.qvel[:], d.ctrl[:] = 0.0, d.qpos[7:].copy()
        mujoco.mj_forward(self.model, d)
        for _ in range(steps):
            mujoco.mj_step(self.model, d, nstep = N_SUBSTEPS)
            if not np.isfinite(d.qpos).all():
                break
        qpos = d.qpos.copy()
        qpos[:2] = 0.0
        return qpos

    def _build_pose_bank(self, seed: int) -> dict[str, list[np.ndarray]]:
        rng, home_j, pi = np.random.default_rng(seed), self.home_qpos[7:], math.pi
        specs = [
            ('standing', 12, (0.0, 0.0),       (-0.06, 0.06), (-0.06, 0.06),  0.118, 15, home_j,          0.05),
            ('sitting',  16, (0.0, 0.0),       (-0.14, 0.14), (-0.14, 0.14),  0.070, 35, self.sit_joints, 0.12),
            ('prone',    16, (0.0, pi / 2),    (-0.20, 0.20), (1.38, 1.78),   0.075, 60, home_j,          0.35),
            ('side',     16, (1.4835, 0.0),    (1.25, 1.70),  (-0.22, 0.22),  0.080, 60, home_j,          0.35),
            ('supine',   16, (0.15, -pi / 2),  (-0.90, 0.90), (-1.78, -1.35), 0.080, 60, home_j,          0.35),
        ]
        bank: dict[str, list[np.ndarray]] = {k: [] for k in ('standing', 'crouch', *EVAL_POSES)}

        for name, n, (cr, cp), rr, pr, dz, st, base_j, jn in specs:
            n_canon = 2 if name == 'side' else 1
            for k in range(n):
                sign = (1.0 if k % 2 == 0 else -1.0) if name == 'side' else 1.0
                r, p, y = (sign * cr, cp, 0.0) if k < n_canon else (sign * float(rng.uniform(*rr)), float(rng.uniform(*pr)), float(rng.uniform(-pi, pi)))
                qj = base_j if k < n_canon else (base_j + rng.uniform(-jn, jn, size = NUM_JOINTS))
                bank[name].append(self._settle(r, p, y, qj, dz, st))

        for _ in range(48):
            if len(bank['crouch']) >= 12:
                break
            alpha = float(rng.uniform(0.15, 0.50))
            qj = (1.0 - alpha) * home_j + alpha * self.sit_joints
            qj[4], qj[13] = home_j[4] + 0.55 * alpha, home_j[13] - 0.55 * alpha
            qpos = self._settle(float(rng.uniform(-0.04, 0.04)), float(rng.uniform(-0.04, 0.04)), float(rng.uniform(-pi, pi)), qj, (1.0 - alpha) * 0.116 + alpha * 0.080, 25)
            g = -(self._settle_data.xmat[TRUNK_BODY].reshape(3, 3).T @ WORLD_UP)
            if float(-g[2]) >= 0.88 and float(self._settle_data.xpos[TRUNK_BODY, 2]) >= 0.075:
                bank['crouch'].append(qpos)
        bank['crouch'] = bank['crouch'] or list(bank['standing'])
        return bank

    def _obj_vel(self, d: mujoco.MjData, body: int, local: int) -> np.ndarray:
        mujoco.mj_objectVelocity(self.model, d, mujoco.mjtObj.mjOBJ_BODY, body, self._vel, local)
        return self._vel.copy()

    def _body_contacts(self, d: mujoco.MjData) -> np.ndarray:
        out = np.zeros(NUM_BODY_CONTACTS, dtype = np.float32)
        fg = self.floor_geom
        for ci in range(d.ncon):
            g1, g2 = int(d.contact[ci].geom1), int(d.contact[ci].geom2)
            if fg not in (g1, g2):
                continue
            ch = self._body_to_channel.get(int(self.model.geom_bodyid[g2 if g1 == fg else g1]))
            if exists(ch):
                out[ch] = 1.0
        return out

    def _extract_state(self, d: mujoco.MjData, xy0: np.ndarray) -> np.ndarray:
        g = -(d.xmat[TRUNK_BODY].reshape(3, 3).T @ WORLD_UP)
        ang_local, lin_w = self._obj_vel(d, TRUNK_BODY, 1)[:3], self._obj_vel(d, TRUNK_BODY, 0)[3:6]
        qw, qx, qy, qz = d.qpos[3:7]
        yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        cy, sy = math.cos(yaw), math.sin(yaw)
        lin_h = np.array([cy * lin_w[0] + sy * lin_w[1], -sy * lin_w[0] + cy * lin_w[1], lin_w[2]])
        dxy = d.xpos[TRUNK_BODY, :2] - xy0
        rel_xy = np.array([cy * dxy[0] + sy * dxy[1], -sy * dxy[0] + cy * dxy[1]])

        foot_min_z, foot_flat, foot_vxy = np.empty(NUM_FEET), np.empty(NUM_FEET), np.empty(4)
        for fi in range(NUM_FEET):
            gid = int(self.foot_geoms[fi])
            rz = d.geom_xmat[gid, 6:9]
            foot_min_z[fi] = d.geom_xpos[gid, 2] - float(np.abs(rz) @ self.foot_sizes[fi])
            foot_flat[fi] = max(0.0, float(rz[0]))
            fvx, fvy = self._obj_vel(d, int(self.foot_bodies[fi]), 0)[3:5]
            foot_vxy[2 * fi], foot_vxy[2 * fi + 1] = cy * fvx + sy * fvy, -sy * fvx + cy * fvy

        return np.concatenate([g, ang_local, d.qpos[7:] - self.home_qpos[7:], d.qvel[6:], lin_h, [d.xpos[TRUNK_BODY, 2]], foot_min_z, foot_flat, foot_vxy, [d.xpos[self.head_body, 2]], rel_xy]).astype(np.float32)

    def reset_one(self, i: int, pose_name: str, *, pose_idx: int | None = None, clean: bool = False):
        d, rng, poses = self.datas[i], self.rngs[i], self._pose_bank[pose_name]
        mujoco.mj_resetData(self.model, d)
        d.qpos[:], d.qvel[:] = poses[(pose_idx % len(poses)) if exists(pose_idx) else int(rng.integers(0, len(poses)))], 0.0
        if not clean:
            d.qpos[7:] = np.clip(d.qpos[7:] + rng.uniform(-0.06, 0.06, size = NUM_JOINTS), self.jnt_lo + 0.02, self.jnt_hi - 0.02)
            d.qvel[:] = rng.uniform(-0.06, 0.06, size = self.model.nv)
        d.ctrl[:] = d.qpos[7:].copy()
        mujoco.mj_forward(self.model, d)
        self.xy0[i] = d.xpos[TRUNK_BODY, :2].copy()
        self.env_poses[i], self.steps[i] = pose_name, 0
        self.states[i] = self._extract_state(d, self.xy0[i])
        self.body_contacts[i] = self._body_contacts(d)
        self.contacts[i] = self.body_contacts[i, :NUM_FEET]

    def reset_train(self, i: int):
        if i < 4: pname = 'standing'
        elif i < 6: pname = 'crouch'
        elif i < 11: pname = 'sitting'
        else:
            u = self.rngs[i].random()
            pname = 'prone' if u < 0.55 - 0.15 * self.stage else ('side' if u < 0.80 - 0.10 * self.stage else 'supine')
        self.reset_one(i, pname)

    def reset_eval(self, task_mode: str = 'all'):
        for i in range(self.num_envs):
            pname = task_mode if task_mode in ('standing', *EVAL_POSES) else EVAL_POSES[i % len(EVAL_POSES)]
            self.reset_one(i, pname, pose_idx = i // len(EVAL_POSES), clean = True)

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        a = np.clip(np.asarray(actions, dtype = np.float64), -1.0, 1.0)
        next_s, next_c, terms = np.empty_like(self.states), np.empty_like(self.contacts), np.zeros(self.num_envs, dtype = bool)
        next_bc = np.empty_like(self.body_contacts)
        for i, d in enumerate(self.datas):
            d.ctrl[:] = np.clip(self.home_ctrl + ACTION_SCALE * a[i], self.jnt_lo, self.jnt_hi)
            mujoco.mj_step(self.model, d, nstep = N_SUBSTEPS)
            self.steps[i] += 1
            if not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()):
                next_s[i], next_bc[i], next_c[i], terms[i] = self.states[i], 0.0, 0.0, True
            else:
                next_s[i] = self._extract_state(d, self.xy0[i])
                next_bc[i] = self._body_contacts(d)
                next_c[i] = next_bc[i, :NUM_FEET]
            self.states[i], self.body_contacts[i], self.contacts[i] = next_s[i], next_bc[i], next_c[i]
        return next_s, next_c, terms

# exact K=25 7-DOF MuJoCo channel capacity empowerment

_EMP_W: dict = {}

def make_smooth_probes(num_probes: int = 20, horizon: int = 25, std: float = 0.45, rho: float = 0.85, seed: int = 0) -> np.ndarray:
    rng, probes, a, c = np.random.default_rng(seed), np.zeros((num_probes, horizon, NUM_JOINTS)), np.zeros((num_probes, NUM_JOINTS)), math.sqrt(1.0 - rho * rho)
    for t in range(horizon):
        a = rho * a + c * rng.standard_normal(a.shape) * std
        probes[:, t] = np.clip(a, -1.0, 1.0)
    return probes

def _init_emp_worker(mjcf_str: str, probes: np.ndarray):
    m = build_microduck_model(Path(mjcf_str))
    _EMP_W.update(m = m, d = mujoco.MjData(m), home = m.key('STAND').ctrl.copy(), lo = m.jnt_range[1:, 0].copy(), hi = m.jnt_range[1:, 1].copy(), head = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'jaw_soft'), probes = probes)

def _eval_emp_chunk(chunk: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    m, d, home, lo, hi, head, probes = (_EMP_W[k] for k in ('m', 'd', 'home', 'lo', 'hi', 'head', 'probes'))
    M, K, _ = probes.shape
    eye7, out = np.eye(7), np.zeros(len(chunk), dtype = np.float32)
    for idx, (qpos, qvel) in enumerate(chunk):
        Y, valid = np.empty((M, 7)), 0
        for p_i in range(M):
            mujoco.mj_resetData(m, d)
            d.qpos[:], d.qvel[:] = qpos, qvel
            mujoco.mj_forward(m, d)
            xy0 = d.xpos[TRUNK_BODY, :2].copy()
            for t in range(K):
                d.ctrl[:] = np.clip(home + probes[p_i, t], lo, hi)
                mujoco.mj_step(m, d, nstep = N_SUBSTEPS)
                if not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()):
                    break
            else:
                g = -(d.xmat[TRUNK_BODY].reshape(3, 3).T @ WORLD_UP)
                Y[valid] = np.concatenate([(d.xpos[TRUNK_BODY, :2] - xy0) / 0.02, [d.xpos[TRUNK_BODY, 2] / 0.02, d.xpos[head, 2] / 0.03], g / 0.25])
                valid += 1
        if valid >= 4:
            Yc = Y[:valid] - Y[:valid].mean(axis = 0, keepdims = True)
            sign, ld = np.linalg.slogdet(eye7 + (Yc.T @ Yc) / max(1, valid - 1))
            out[idx] = float(max(0.0, 0.5 * ld)) if sign > 0 else 0.0
    return out

class EmpowermentBuffer:
    def __init__(self, max_size: int = 16000):
        self.max_size, self.ptr, self.size = max_size, 0, 0
        self.states, self.values = np.zeros((max_size, DIM_EMP_STATE), dtype = np.float32), np.zeros(max_size, dtype = np.float32)
        self.rng = np.random.default_rng(1)

    def add(self, states: np.ndarray, values: np.ndarray):
        idx = (self.ptr + np.arange(len(states))) % self.max_size
        self.states[idx], self.values[idx] = states, values
        self.ptr, self.size = (self.ptr + len(states)) % self.max_size, min(self.size + len(states), self.max_size)

    def sample(self, batch_size: int, device: torch.device, recent_frac: float = 0.4) -> tuple[Tensor, Tensor]:
        if recent_frac > 0.0 and self.size > 600:
            n_rec = int(batch_size * recent_frac)
            rec = (self.ptr - 1 - self.rng.integers(0, min(600, self.size), size = n_rec)) % self.size
            ids = np.concatenate([rec, self.rng.integers(0, self.size, size = batch_size - n_rec)])
        else:
            ids = self.rng.integers(0, self.size, size = batch_size)
        return as_tensor(self.states[ids], device = device), as_tensor(self.values[ids], device = device)

class EmpowermentNet(Module):
    def __init__(self, dim_state: int = DIM_EMP_STATE, dim_hidden: int = 256, max_nats: float = 6.5):
        super().__init__()
        self.max_nats = float(max_nats)
        self.state_normalizer = WelfordNormalizer(data_shape = dim_state)
        self.net = Sequential(Linear(dim_state, dim_hidden), SiLU(), Linear(dim_hidden, dim_hidden), SiLU(), Linear(dim_hidden, dim_hidden), SiLU(), Linear(dim_hidden, 1))

    def forward(self, state: Tensor, *, update_normalizer: bool = False) -> Tensor:
        s = state[..., :DIM_EMP_STATE]
        self.state_normalizer.update(s) if update_normalizer else self.state_normalizer.init_stats(s)
        sn = ((s - self.state_normalizer.mean) / self.state_normalizer.std.clamp_min(0.10)).clamp(-10.0, 10.0)
        return self.max_nats * torch.sigmoid(self.net(sn).squeeze(-1))

# differentiable empowerment + height + dense stand-up reward

class StandUpReward(Module):
    def __init__(self, ema_emp: EMA, emp_scale: float = 0.55, height_weight: float = 1.2, dense_weight: float = 0.50):
        super().__init__()
        self.ema_emp, self.emp_scale, self.height_weight, self.dense_weight = ema_emp, float(emp_scale), float(height_weight), float(dense_weight)
        self.register_buffer('leg_idx', as_tensor(LEG_IDX, dtype = torch.long))
        self.register_buffer('head_idx', as_tensor(HEAD_IDX, dtype = torch.long))

    def forward(self, next_states: Tensor, references = None, *, actions = None, past_actions = None, **_) -> Tensor:
        with frozen(self.ema_emp.ema_model, eval = True):
            e_val = self.ema_emp.ema_model(next_states)

        ang, q_rel, dq = next_states[..., 3:6], next_states[..., 6:20], next_states[..., 20:34]
        vx, vy, vz, trunk_h = next_states[..., 34], next_states[..., 35], next_states[..., 36], next_states[..., 37]
        foot_flat, head_z = next_states[..., 40:42].clamp(0.0, 1.0), next_states[..., 46]
        upright = (-next_states[..., 2]).clamp(-0.9995, 0.9995)
        tilt = torch.acos(upright)

        head_gate = torch.sigmoid((head_z - 0.14) * 35.0)
        lift_gate = F.relu(upright).square() * head_gate
        leg_mse, head_mse = q_rel.index_select(-1, self.leg_idx).square().mean(dim = -1), q_rel.index_select(-1, self.head_idx).square().mean(dim = -1)

        hg = ((trunk_h - SIT_Z) / (STAND_Z - SIT_Z)).clamp(0.0, 1.0)
        dz, dh = trunk_h - STAND_Z, head_z - STAND_HEAD_Z
        stand_gate = torch.sigmoid((upright - 0.88) * 20.0) * torch.sigmoid((trunk_h - 0.095) * 80.0)
        foot_lift = F.relu(next_states[..., 38:40] - 0.005)
        fl_sq = foot_lift.square().sum(dim = -1)

        dense = (
            2.5 * upright - 4.0 * (1.0 - upright).square() + 2.5 * (hg * hg * (3.0 - 2.0 * hg)) * head_gate * gauss(tilt, 0.45)
            + 4.0 * gauss(dh, 0.055) + 2.0 * gauss(dh, 0.025) - 18.0 * (dh * dh + 1e-6).sqrt()
            + lift_gate * (1.5 * gauss(dz, 0.04) + 1.5 * gauss(dz, 0.015)) - 18.0 * (dz * dz + 1e-6).sqrt()
            + lift_gate * (1.8 * (-leg_mse / 0.25).exp() + 1.0 * (-head_mse / 0.25).exp() + 2.5 * foot_flat.square().mean(dim = -1))
            + 1.2 * F.relu(vz) * torch.sigmoid((0.105 - trunk_h) * 80.0)
            + 4.0 * gauss(dz, 0.045) * gauss(dh, 0.065) * gauss(tilt, 0.50) * (-leg_mse / 0.2025).exp()
            + stand_gate * (1.5 * (-(vx.square() + vy.square() + vz.square()) / 0.15).exp() + (-ang[..., :2].square().sum(dim = -1)).exp())
            - 0.04 * ang.square().sum(dim = -1) - 0.01 * dq.square().mean(dim = -1)
        ) * 0.10

        # clip height strictly at 1.00 (no upward push above standing) + gentle overshoot cap + stay-in-place XY anchor
        h_bonus = 0.6 * (trunk_h / STAND_Z).clamp(0.0, 1.0) + 1.4 * (head_z / STAND_HEAD_Z).clamp(0.0, 1.0)
        vxy_sq = vx.square() + vy.square()
        overshoot = (
            - 20.0 * F.relu(trunk_h - 0.120).square()
            - 10.0 * F.relu(head_z - 0.235).square()
            - stand_gate * (0.35 * vz.square() + 8.0 * fl_sq + 1.60 * vxy_sq + 0.25 * ang[..., 2].square())
            - 0.55 * vxy_sq
        )
        rel_xy = next_states[..., 47:49]
        xy_sq = rel_xy.square().sum(dim = -1)
        r_stay = (
            1.60 * (0.15 + 0.85 * stand_gate) * torch.exp(-xy_sq / 0.025)
            + 0.70 * (0.15 + 0.85 * stand_gate) * torch.exp(-xy_sq / 0.20)
            - 0.65 * torch.tanh(xy_sq / 0.35)
        )
        r = self.emp_scale * e_val + self.height_weight * h_bonus + self.dense_weight * dense + overshoot + r_stay

        if exists(actions):
            pad_prev = past_actions[:, -2:] if (exists(past_actions) and past_actions.shape[1] >= 2) else actions[:, :1].expand(-1, 2, -1)
            a_seq = torch.cat((pad_prev, actions), dim = 1)
            da, d2a = a_seq[:, 2:] - a_seq[:, 1:-1], a_seq[:, 2:] - 2.0 * a_seq[:, 1:-1] + a_seq[:, :-2]
            r = r - (0.18 + 0.06 * self.dense_weight) * da.square().mean(dim = -1) - (0.08 + 0.04 * self.dense_weight) * d2a.square().mean(dim = -1) - 0.001 * self.dense_weight * actions.square().mean(dim = -1)
        return r

# deployable proprioceptive actor (matches train_microduck.py)

class MicroDuckActor(Module):
    def __init__(self, obs_window: int = 6, action_window: int = 3, dim_explorative_latent: int = 8, dim_hidden: int = 256, depth: int = 3):
        super().__init__()
        self.dim_action = NUM_JOINTS
        self.dim_hidden = dim_hidden
        self.obs_history = HistoryWindow(obs_window, DIM_PROPRIO, pad_mode = 'replicate')
        self.action_history = HistoryWindow(action_window, NUM_JOINTS, lag = 1, pad_mode = 'zero')
        self.dim_in = obs_window * DIM_PROPRIO + action_window * NUM_JOINTS + dim_explorative_latent
        self.net = NormedMLP(self.dim_in, *([dim_hidden] * depth), NUM_JOINTS, activation = SiLU())
        init.orthogonal_(self.net.layers[-1][0].weight, gain = 0.01)
        init.zeros_(self.net.layers[-1][0].bias)

    def latent(self, x: Tensor | tuple[Tensor, ...]) -> Tensor:
        x = torch.cat(x, dim = -1) if isinstance(x, (list, tuple)) else x
        pad = self.dim_in - size(x, '... [d]')
        h = pad_right_at_dim(x, pad, dim = -1) if pad > 0 else x
        for layer in self.net.layers[:-1]:
            h = layer(h)
        return h

    def forward(self, x: Tensor | tuple[Tensor, ...]) -> Tensor:
        return self.net.layers[-1](self.latent(x)).tanh()

class MicroDuckDeployPolicy:
    def __init__(self, actor: MicroDuckActor, obs_normalizer, batch_size: int, device: torch.device, noise: float = 0.0):
        self.actor, self.obs_normalizer, self.noise, self.obs_cache = actor, obs_normalizer, noise, None
        self.action_cache = actor.action_history.init_cache(batch_size, device = device)
        self.ar_noise = torch.zeros((batch_size, actor.dim_action), device = device)
        self.env_scale = torch.linspace(0.20, 1.00, batch_size, device = device).unsqueeze(-1) if batch_size > 1 else torch.ones((1, 1), device = device)

    def __call__(self, state: Tensor, *, random: bool = False) -> Tensor:
        obs = self.obs_normalizer.normalize(state[..., :DIM_PROPRIO]) if exists(self.obs_normalizer) else state[..., :DIM_PROPRIO]
        obs_w, self.obs_cache = self.actor.obs_history.step(obs, self.obs_cache)
        past_act = self.actor.action_history.read(self.action_cache)
        if random or self.noise > 0.0:
            rho = 0.88 if random else 0.70
            self.ar_noise = rho * self.ar_noise + math.sqrt(1.0 - rho * rho) * torch.randn_like(self.ar_noise)
        if random:
            action = (self.ar_noise * (0.35 * self.env_scale)).clamp(-1.0, 1.0)
        else:
            feat = safe_cat((rearrange(obs_w, 'b w d -> b (w d)'), rearrange(past_act, 'b w d -> b (w d)')), dim = -1)
            action = self.actor(feat)
            if self.noise > 0.0:
                action = (action + self.ar_noise * (self.noise * self.env_scale)).clamp(-1.0, 1.0)
        self.action_cache = self.actor.action_history.push(action, self.action_cache)
        return action

    def reset(self, done: Tensor):
        self.obs_cache = self.actor.obs_history.reset(self.obs_cache, done)
        self.action_cache = self.actor.action_history.reset(self.action_cache, done)
        self.ar_noise[done] = 0.0

# batched WorldModel MPPI explorer

@torch.no_grad()
def wm_mppi(world_model: WorldModel, reward_fn: StandUpReward, critic: Critic, states: Tensor, base_action: Tensor, *, num_samples: int = 48, horizon: int = 16, noise_std: float = 0.28, temp: float = 0.45, gamma: float = 0.99) -> Tensor:
    N, A, K, H, dev = *base_action.shape, num_samples, horizon, states.device
    eps = torch.randn((N, K, H, A), device = dev) * noise_std
    smooth = torch.empty_like(eps)
    smooth[:, :, 0] = eps[:, :, 0]
    for t in range(1, H):
        smooth[:, :, t] = 0.80 * smooth[:, :, t - 1] + 0.60 * eps[:, :, t]
    smooth[:, 0] = 0.0
    cand_a = (base_action[:, None, None, :] + smooth).clamp(-1.0, 1.0)

    s, total_ret, disc = states[:, None, :].expand(N, K, -1).reshape(N * K, -1), torch.zeros(N * K, device = dev), 1.0
    with temp_eval(world_model), temp_eval(reward_fn), temp_eval(critic):
        for t in range(H):
            s = world_model(s, cand_a[:, :, t, :].reshape(N * K, A)).state
            total_ret = total_ret + disc * reward_fn(s)
            disc *= gamma
        total_ret = total_ret + disc * critic(s).squeeze(-1)

    ret = total_ret.view(N, K)
    weights = torch.softmax((ret - ret.max(dim = -1, keepdim = True).values) / max(temp, 1e-4), dim = -1)
    return (weights[:, :, None] * cand_a[:, :, 0, :]).sum(dim = 1).clamp(-1.0, 1.0)

# evaluation & 2x2 video / convergence plotting

@torch.no_grad()
def evaluate_standup(model: mujoco.MjModel, actor: MicroDuckActor, obs_normalizer, device: torch.device, *, task_mode: str = 'all', num_episodes: int = 8, horizon: int = 250, render_path: Path | None = None) -> dict:
    envs = MicroDuckStandUpEnvs(model, num_envs = num_episodes, seed = 99_000)
    envs.reset_eval(task_mode)
    policy = MicroDuckDeployPolicy(actor, obs_normalizer, num_episodes, device)

    up_h, h_h, hd_h, fl_h, vz_h, dq_h, xy_h = (np.zeros((num_episodes, horizon), dtype = np.float32) for _ in range(7))
    frames = []
    renderer = mujoco.Renderer(model, height = 360, width = 480) if exists(render_path) else None
    cam = mujoco.MjvCamera() if exists(render_path) else None
    if exists(cam):
        cam.type, cam.distance, cam.azimuth, cam.elevation = mujoco.mjtCamera.mjCAMERA_FREE, 0.50, 135, -18

    with temp_eval(actor):
        for t in range(horizon):
            st, _, _ = envs.step(policy(as_tensor(envs.states, device = device)).cpu().numpy())
            up_h[:, t], h_h[:, t], hd_h[:, t], fl_h[:, t] = -st[:, 2], st[:, 37], st[:, 46], st[:, 40:42].mean(axis = -1)
            vz_h[:, t] = np.abs(st[:, 36])
            dq_h[:, t] = np.sqrt(np.mean(st[:, 20:34] ** 2, axis = -1))
            xy_h[:, t] = np.linalg.norm(st[:, 47:49], axis = -1)
            if exists(renderer):
                tiles = []
                for idx in range(min(4, num_episodes)):
                    cam.lookat[:] = (float(envs.datas[idx].qpos[0]), float(envs.datas[idx].qpos[1]), 0.11)
                    renderer.update_scene(envs.datas[idx], camera = cam)
                    tiles.append(renderer.render().copy())
                frames.append(np.concatenate([np.concatenate(tiles[:2], axis = 1), np.concatenate(tiles[2:4], axis = 1)], axis = 0) if len(tiles) == 4 else tiles[0])

    if exists(renderer):
        renderer.close()
        render_path.parent.mkdir(parents = True, exist_ok = True)
        imageio.mimsave(render_path, frames, fps = CONTROL_HZ)
        imageio.mimsave(render_path.with_suffix('.webp'), frames[::2], fps = CONTROL_HZ // 2, loop = 0)
        idx = np.linspace(0, len(frames) - 1, min(6, len(frames)), dtype = int)
        imageio.imwrite(render_path.with_name('filmstrip.png'), np.concatenate([frames[j] for j in idx], axis = 1))

    end_stood = ((up_h >= 0.90) & (h_h >= 0.098) & (hd_h >= 0.195))[:, -50:].mean(axis = 1) >= 0.90
    per_pose = {
        k: v
        for p in EVAL_POSES if (idxs := [i for i, ep in enumerate(envs.env_poses) if ep == p])
        for k, v in (
            (f'stand_{p}', float(end_stood[idxs].mean())),
            (f'h_{p}_cm', float(h_h[idxs, -50:].mean() * 100.0)),
            (f'drift_{p}_cm', float(xy_h[idxs, -1].mean() * 100.0))
        )
    }
    ss = slice(max(0, horizon - 100), horizon)
    return dict(
        ev_stand_rate = float(end_stood.mean()),
        ev_upright_end = float(up_h[:, -50:].mean()),
        ev_height_cm = float(h_h[:, -50:].mean() * 100.0),
        ev_max_h_cm = float(h_h[:, ss].max() * 100.0),
        ev_head_cm = float(hd_h[:, -50:].mean() * 100.0),
        ev_flat_end = float(fl_h[:, -50:].mean()),
        ev_xy_drift_cm = float(xy_h[:, -1].mean() * 100.0),
        ev_max_xy_drift_cm = float(xy_h.max(axis = 1).mean() * 100.0),
        ev_steady_vz = float(vz_h[:, ss].mean()),
        ev_steady_dq = float(dq_h[:, ss].mean()),
        **per_pose,
    )

def save_convergence_plot(history: list[dict], out_path: Path):
    if len(history) < 2:
        return
    steps = [h['env_steps'] / 1000.0 for h in history]
    fig, axes = plt.subplots(1, 3, figsize = (12.8, 3.6), dpi = 150)

    axes[0].plot(steps, [h['ev_stand_rate'] * 100 for h in history], '-o', ms = 3.5, lw = 2.0, color = '#0f766e', label = 'Overall')
    for p, col, ls in (('sitting', '#2563eb', '--'), ('prone', '#e11d48', '--'), ('side', '#f59e0b', ':'), ('supine', '#7c3aed', ':')):
        axes[0].plot(steps, [h[f'stand_{p}'] * 100 for h in history], ls = ls, lw = 1.3, color = col, label = p)
    axes[1].plot(steps, [h['ev_height_cm'] for h in history], '-o', ms = 3.5, color = '#e76f51', label = 'Trunk (cm)')
    axes[1].plot(steps, [h['ev_head_cm'] for h in history], '--s', ms = 3.0, color = '#2563eb', label = 'Head (cm)')
    axes[1].axhline(STAND_Z * 100, color = '#e76f51', ls = ':', alpha = 0.6); axes[1].axhline(STAND_HEAD_Z * 100, color = '#2563eb', ls = ':', alpha = 0.6)
    axes[2].plot(steps, [h['ev_upright_end'] for h in history], '-o', ms = 3.5, color = '#264653', label = 'Upright')
    axes[2].plot(steps, [h['ev_flat_end'] for h in history], '--s', ms = 3.0, color = '#7c3aed', label = 'Feet flat')

    for ax, title, ylabel, ylim in zip(axes, ('Stand-Up Success Rate', 'Trunk & Head Height', 'Uprightness & Foot Contact'), ('%', 'cm', 'Score'), ((-5, 105), None, (-0.1, 1.05))):
        ax.set(title = title, xlabel = 'Env steps (k)', ylabel = ylabel, **({} if ylim is None else dict(ylim = ylim)))
        ax.legend(fontsize = 8); ax.grid(alpha = 0.3)
    fig.suptitle('MicroDuck Stand-Up (SuperMimic + Exact K=25 Empowerment)', fontsize = 11)
    fig.tight_layout(); fig.savefig(out_path, bbox_inches = 'tight'); plt.close(fig)

# training loop

def train(
    out_dir: str = './results_microduck_standup',
    seed: int = 42,
    num_iterations: int = 1000,
    num_envs: int = 16,
    batch_size: int = 256,
    warmup_steps: int = 640,
    warmup_wm_updates: int = 450,
    collect_steps: int = 32,
    wm_updates: int = 32,
    emp_workers: int = 8,
    eval_every: int = 25,
    eval_horizon: int = 250,
    early_stop_stand_rate: float = 1.0,
    early_stop_patience: int = 2,
    use_contact_aux: bool = False,
    contact_aux_weight: float = 0.25,
    contact_num_bins: int = 4,
    contact_bin_width: int = 5,
    contact_bin_mode: str = 'any',
    contact_first_contact: bool = True,
    contact_competitive: bool = False,
    contact_onset_only: bool = False,
    contact_body_loss_share: float = 0.5,
    contact_aux_lr: float = 1e-3,
    save_video: bool = True,
    device: str | None = None,
):
    dev = select_device(device)
    torch.manual_seed(seed); np.random.seed(seed)
    out_path = Path(out_dir); out_path.mkdir(parents = True, exist_ok = True)

    obs_window, action_window, dim_latent, horizon, wm_horizon, imag_horizon, policy_updates, critic_updates = 6, 3, 8, 160, 8, 20, 3, 6
    mjcf_path = ensure_microduck_mjcf()
    mj_model = build_microduck_model(mjcf_path)
    train_envs = MicroDuckStandUpEnvs(mj_model, num_envs = num_envs, seed = seed)

    make_ema = lambda m: EMA(m, beta = 0.98, include_online_model = False, update_after_step = 0, update_every = 1).to(dev)
    actor = MicroDuckActor(obs_window, action_window, dim_latent).to(dev)
    ema_actor = make_ema(actor)
    world_model = WorldModel(
        dim_state = DIM_STATE, dim_action = NUM_JOINTS, dim_sim_context = 0, dim_hiddens = (512, 512, 512),
        activation = SiLU(), normed_mlp = True, pred_residual_state = True, pred_terminal = False, pred_reward = False,
        num_contacts = NUM_FEET, contact_loss_weight = 0.1, rollout_loss_decay = 0.90, state_noise_scale = 0.01,
        jacobian_reg_weight = 0.1, jacobian_reg_margin = 1.5, state_normalizer = True,
    ).to(dev)
    emp_net = EmpowermentNet().to(dev)
    ema_emp = make_ema(emp_net)
    ema_emp.ema_model.state_normalizer = emp_net.state_normalizer
    critic = Critic(dim_state = DIM_STATE, dim_goal = 0, dim_sim_context = 0, dim_hiddens = (256, 256), activation = SiLU(), normed_mlp = True, state_normalizer = world_model.state_normalizer).to(dev)
    reward_fn = StandUpReward(ema_emp).to(dev)

    supermimic = SuperMimic(
        actor = actor, world_model = world_model, critic = critic, use_ema_critic = True, critic_ema_decay = 0.99,
        state_to_obs = lambda s, _: s[..., :DIM_PROPRIO], obs_history = actor.obs_history, action_history = actor.action_history,
        obs_normalizer = True, reward_fn = reward_fn, termination_fn = None, discount_factor = 0.99, observation_noise_scale = 0.01,
        num_explorative_rollouts = 4, dim_explorative_latent = dim_latent, explorative_latent_scale = 0.35, use_median_grad_clip = True,
    ).to(dev)

    contact_head = contact_stats = None
    if use_contact_aux:
        contact_head = AnticipatoryContactHead.from_supermimic(
            supermimic,
            NUM_BODY_CONTACTS,
            num_bins = contact_num_bins,
            bin_width = contact_bin_width,
            bin_mode = contact_bin_mode,
            first_contact = contact_first_contact,
            competitive = contact_competitive,
            onset_only = contact_onset_only,
            num_feet = NUM_FEET,
            body_loss_share = contact_body_loss_share,
        ).to(dev)
        print(
            f'[MicroDuck-StandUp] anticipatory contact aux: {NUM_BODY_CONTACTS} bodies {CONTACT_BODY_NAMES}, '
            f'{contact_num_bins} bins x {contact_bin_width} steps ({contact_head.horizon / CONTROL_HZ:.2f}s), weight {contact_aux_weight}',
            flush = True,
        )

    wm_trainer = WorldModelTrainer(world_model, lr = 5e-4, weight_decay = 1e-2, lr_end = 5e-5, total_steps = warmup_wm_updates + num_iterations * wm_updates)
    emp_opt = AdamW(emp_net.parameters(), lr = 4e-4, weight_decay = 5e-3)
    actor_groups = [dict(params = actor.parameters())]
    critic_groups = [dict(params = critic.parameters())]
    if exists(contact_head):
        actor_groups.append(dict(params = list(contact_head.actor_parameters()), lr = contact_aux_lr, weight_decay = 0.))
        critic_groups.append(dict(params = list(contact_head.critic_parameters()), lr = contact_aux_lr, weight_decay = 0.))
    actor_opt = AdamW(actor_groups, lr = 1.2e-4, betas = (0.9, 0.95), weight_decay = 1e-5)
    actor_sched = CosineAnnealingLR(actor_opt, T_max = max(1, num_iterations * policy_updates), eta_min = 2e-5)
    critic_opt = AdamW(critic_groups, lr = 3e-4, weight_decay = 1e-5)

    buffer = StreamReplayBuffer(num_streams = num_envs, capacity = 300_000, fields = dict(state = ('float', DIM_STATE), action = ('float', NUM_JOINTS), next_state = ('float', DIM_STATE), contacts = ('float', NUM_FEET), body_contacts = ('float', NUM_BODY_CONTACTS)))
    recent_mix, wm_fields = [(0.5, dict(max_age = 45_000)), (0.5, dict())], ('state', 'action', 'next_state', 'contacts')
    emp_buf, pending_s, pending_qq = EmpowermentBuffer(16000), [], []

    deploy = MicroDuckDeployPolicy(actor, supermimic.obs_normalizer, num_envs, dev, noise = 0.12)
    policy_config = dict(obs_window = obs_window, action_window = action_window, dim_explorative_latent = dim_latent, dim_proprio = DIM_PROPRIO, dim_action = NUM_JOINTS)
    total_steps, t0 = 0, time.perf_counter()

    with ProcessPoolExecutor(max_workers = emp_workers, initializer = _init_emp_worker, initargs = (str(mjcf_path), make_smooth_probes(seed = seed + 7))) as executor:

        def collect(n_steps: int, *, random: bool = False, noise: float = 0.12, mppi: bool = False, emp_every: int = 8):
            nonlocal total_steps
            deploy.noise = noise
            with temp_eval(actor), torch.no_grad():
                for step_k in range(n_steps):
                    cur_s = train_envs.states.copy()
                    cur_s_t = as_tensor(cur_s, device = dev)
                    if random:
                        supermimic.obs_normalizer.update(cur_s_t[:, :DIM_PROPRIO]); world_model.state_normalizer.update(cur_s_t)
                    else:
                        supermimic.obs_normalizer.init_stats(cur_s_t[:, :DIM_PROPRIO])
                    if step_k % emp_every == 0:
                        for i in range(num_envs):
                            pending_s.append(cur_s[i, :DIM_EMP_STATE].copy()); pending_qq.append((train_envs.datas[i].qpos.copy(), train_envs.datas[i].qvel.copy()))

                    act_t = deploy(cur_s_t, random = random)
                    if mppi and (not random) and (step_k % 2 == 0) and (num_envs > 8):
                        mppi_a = wm_mppi(world_model, reward_fn, critic, cur_s_t[8:], act_t[8:])
                        act_t[8:], deploy.action_cache.frames[8:, -1] = mppi_a, mppi_a

                    act_np = act_t.cpu().numpy()
                    next_s, next_c, term = train_envs.step(act_np)
                    done_mask = []
                    for i in range(num_envs):
                        buffer.store_step(i, state = cur_s[i], action = act_np[i], next_state = next_s[i], contacts = next_c[i], body_contacts = train_envs.body_contacts[i])
                        done_i = bool(term[i]) or (train_envs.steps[i] >= horizon) or ((i < 4) and ((-next_s[i, 2] < 0.70) or (next_s[i, 37] < 0.082)))
                        done_mask.append(done_i)
                        if done_i:
                            buffer.end_episode(i); train_envs.reset_train(i)
                    if any(done_mask):
                        deploy.reset(as_tensor(done_mask, device = dev))
                    total_steps += num_envs

        def label_emp(max_n: int):
            if not pending_qq:
                return
            sel = np.random.default_rng(total_steps).choice(len(pending_qq), size = min(len(pending_qq), max_n), replace = False)
            s_sel, qq_sel = np.stack([pending_s[j] for j in sel]), [pending_qq[j] for j in sel]
            pending_s.clear(); pending_qq.clear()
            step = max(1, math.ceil(len(qq_sel) / emp_workers))
            emp_buf.add(s_sel, np.concatenate(list(executor.map(_eval_emp_chunk, [qq_sel[i:i + step] for i in range(0, len(qq_sel), step)]))))

        def fit_emp(n_steps: int, recent_frac: float = 0.4):
            emp_net.train()
            for _ in range(n_steps):
                sb, vb = emp_buf.sample(batch_size, dev, recent_frac = recent_frac)
                loss = F.smooth_l1_loss(emp_net(sb, update_normalizer = True), vb)
                emp_opt.zero_grad(); loss.backward(); clip_grad_norm_(emp_net.parameters(), 2.0); emp_opt.step(); ema_emp.update()

        collect(warmup_steps, random = True, emp_every = 10)
        label_emp(min(512, len(pending_qq)))
        wm_loss = wm_trainer.fit(buffer, warmup_wm_updates, batch_size = batch_size, horizon = wm_horizon, fields = wm_fields)
        fit_emp(min(250, warmup_wm_updates), recent_frac = 0.0)
        ema_emp.copy_params_from_model_to_ema()

        seed_horizon = max(obs_window, action_window + 1)
        history, best_score, converged_streak = [], -float('inf'), 0
        ckpt_path = out_path / 'supermimic_microduck_standup.pt'

        def log_eval(it: int) -> bool:
            nonlocal best_score, converged_streak
            ev = evaluate_standup(mj_model, ema_actor.ema_model, supermimic.obs_normalizer, dev, horizon = eval_horizon)
            ev['stand_hold'] = evaluate_standup(mj_model, ema_actor.ema_model, supermimic.obs_normalizer, dev, task_mode = 'standing', num_episodes = 2, horizon = 150)['ev_stand_rate']
            elapsed = time.perf_counter() - t0
            c_extra = dict(contact_foot_acc = round(contact_stats.foot_acc, 4), contact_body_acc = round(contact_stats.body_acc, 4), contact_loss = round(contact_stats.loss, 4)) if exists(contact_stats) else {}
            history.append(dict(iteration = it, env_steps = total_steps, elapsed_s = round(elapsed, 1), wm_loss = round(wm_loss, 4), **c_extra, **ev))
            p_str = ' '.join(f'{p[:3]}:{ev.get(f"stand_{p}", 0)*100:.0f}%({ev.get(f"h_{p}_cm", 0):.1f})' for p in EVAL_POSES if f'stand_{p}' in ev)
            c_str = f' | c_f/b {contact_stats.foot_acc*100:4.1f}/{contact_stats.body_acc*100:4.1f}%' if exists(contact_stats) else ''
            print(f'[MicroDuck-StandUp] it {it:4d} | steps {total_steps:7d} | wm {wm_loss:.4f}{c_str} | hold {ev["stand_hold"]*100:3.0f}% | stand {ev["ev_stand_rate"]*100:5.1f}% [{p_str}] | h {ev["ev_height_cm"]:4.1f} hd {ev["ev_head_cm"]:4.1f} up {ev["ev_upright_end"]:+.2f} drift {ev["ev_xy_drift_cm"]:4.1f}cm (max {ev["ev_max_xy_drift_cm"]:4.1f}) | {elapsed:5.1f}s', flush = True)

            score = 3.0 * ev['ev_stand_rate'] + 0.5 * ev['ev_upright_end'] + 0.4 * min(1.0, ev['ev_height_cm'] / 11.5) + 0.6 * min(1.0, ev['ev_head_cm'] / 23.0) + 0.2 * ev['ev_flat_end'] + 0.2 * ev['stand_hold'] - 1.8 * (ev['ev_xy_drift_cm'] / 100.0) - 0.5 * (ev['ev_max_xy_drift_cm'] / 100.0)
            if score > best_score:
                best_score = score
                torch.save(dict(iteration = it, actor = ema_actor.ema_model.state_dict(), obs_normalizer = supermimic.obs_normalizer.state_dict(), config = policy_config), ckpt_path)

            ok = ev['ev_stand_rate'] >= early_stop_stand_rate and ev['stand_hold'] >= 1.0 and ev['ev_upright_end'] >= 0.95 and ev['ev_height_cm'] >= 11.2 and ev['ev_head_cm'] >= 21.5 and ev['ev_xy_drift_cm'] <= 25.0
            converged_streak = (converged_streak + 1) if ok else 0
            return (it > 0) and (early_stop_patience > 0) and (converged_streak >= early_stop_patience)

        t0_idx = seed_horizon - 1
        sample_horizon = (t0_idx + contact_head.horizon) if exists(contact_head) else seed_horizon
        sample_fields = ('state', 'action', 'body_contacts') if exists(contact_head) else ('state', 'action')

        log_eval(0)

        for it in range(1, num_iterations + 1):
            frac = min(1.0, (it - 1) / max(1, num_iterations - 1))
            train_envs.stage = min(1.0, frac / 0.4)
            collect(collect_steps, noise = 0.11 + (0.03 - 0.11) * frac, mppi = (it >= 5))
            label_emp(32)
            wm_loss = wm_trainer.fit(buffer, wm_updates, batch_size = batch_size, horizon = wm_horizon, fields = wm_fields, sample_kwargs = dict(mixture = recent_mix))
            fit_emp(24, recent_frac = 0.4)

            actor.train()
            critic.train()
            if exists(contact_head):
                contact_head.train()

            for _ in range(policy_updates):
                sb = buffer.sample(batch_size, horizon = sample_horizon, mixture = recent_mix, to_named_tuple = sample_fields, device = dev)
                past_a = sb.action[:, t0_idx - action_window : t0_idx]
                rollout = supermimic(sb.state[:, t0_idx], past_obs = sb.state[:, :t0_idx, :DIM_PROPRIO], past_actions = past_a, num_rollout_timesteps = imag_horizon)
                actor_loss = supermimic.actor_loss(rollout.rewards, final_state = rollout.states[:, -1])

                c_aux = None
                if exists(contact_head):
                    a_aux, c_aux, contact_stats = contact_head.actor_critic_losses(supermimic, sb.state, sb.action, sb.body_contacts, t0 = t0_idx)
                    actor_loss = actor_loss + contact_aux_weight * a_aux

                actor_opt.zero_grad(set_to_none = True)
                actor_loss.backward()
                clip_grad_norm_(actor.parameters(), 1.0)
                clip_grad_value_(actor.parameters(), 0.1)
                if exists(contact_head):
                    clip_grad_norm_(contact_head.actor_parameters(), 1.0)
                actor_opt.step()
                actor_sched.step()
                ema_actor.update()

                for c_i in range(critic_updates):
                    if c_i % 2 == 0:
                        c_loss = supermimic.critic_loss(rollout.states, rollout.rewards, lam = 0.95)
                    else:
                        rb = buffer.sample(batch_size, horizon = 16, max_age = 45_000, fallback_on_empty = True, to_named_tuple = ('state', 'action', 'next_state'), device = dev)
                        with torch.no_grad():
                            r_rews = reward_fn(rb.next_state, actions = rb.action)
                        c_loss = supermimic.critic_loss(torch.cat((rb.state, rb.next_state[:, -1:]), dim = 1), r_rews, lam = 0.95)

                    if exists(c_aux) and c_i == 0:
                        c_loss = c_loss + contact_aux_weight * c_aux

                    critic_opt.zero_grad(set_to_none = True)
                    c_loss.backward()
                    clip_grad_norm_(critic.parameters(), 1.0)
                    if exists(c_aux) and c_i == 0:
                        clip_grad_norm_(contact_head.critic_parameters(), 1.0)
                    critic_opt.step()
                    supermimic.update_ema()

            if (it % eval_every == 0 or it == num_iterations) and log_eval(it):
                print(f'[EARLY STOP] Converged at it {it} ({converged_streak} consecutive evals >= {early_stop_stand_rate*100:.0f}% stand).', flush = True)
                break

        if ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location = dev, weights_only = False)
            ema_actor.ema_model.load_state_dict(ckpt['actor'])
            supermimic.obs_normalizer.load_state_dict(ckpt['obs_normalizer'])

        final = evaluate_standup(mj_model, ema_actor.ema_model, supermimic.obs_normalizer, dev, horizon = eval_horizon, render_path = (out_path / 'microduck_standup.mp4') if save_video else None)
        torch.save(dict(actor = ema_actor.ema_model.state_dict(), obs_normalizer = supermimic.obs_normalizer.state_dict(), config = policy_config, final = final), ckpt_path)
        save_convergence_plot(history, out_path / 'convergence.png')
        (out_path / 'metrics.json').write_text(json.dumps(dict(history = history, final = final, total_s = round(time.perf_counter() - t0, 1)), indent = 2))
        print(f'[FINAL] {final} | policy={ckpt_path} | total_time={time.perf_counter()-t0:.1f}s', flush = True)
        return dict(history = history, final = final)

if __name__ == '__main__':
    fire.Fire(train)
