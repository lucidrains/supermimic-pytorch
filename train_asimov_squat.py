# /// script
# requires-python = ">= 3.10"
# dependencies = [
#     "supermimic-pytorch>=0.4.4",
#     "memmap-replay-buffer>=0.3.0",
#     "mujoco>=3.2",
#     "ema-pytorch>=0.8.3",
#     "einops>=0.8.1",
#     "x-mlps-pytorch>=0.7.2",
#     "fire",
#     "imageio",
#     "imageio-ffmpeg",
#     "matplotlib",
#     "numpy",
#     "pillow",
# ]
# ///

from __future__ import annotations

import os
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')

import json
import math
import subprocess
import time
from pathlib import Path

import fire
import imageio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw

import torch
import torch.nn.functional as F
from torch import Tensor, as_tensor, cat, stack
from torch.nn import Module, SiLU, init
from torch.nn.utils import clip_grad_norm_, clip_grad_value_
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from einops import rearrange, reduce, repeat
from ema_pytorch import EMA
from memmap_replay_buffer import StreamReplayBuffer
from torch_einops_utils import frozen, pad_right_at_dim, safe_cat, temp_eval
from torch_einops_utils.shape import size
from x_mlps_pytorch.normed_mlp import MLP as NormedMLP

from supermimic_pytorch import (
    AnticipatoryContactHead,
    Critic,
    HistoryWindow,
    SuperMimic,
    WorldModel,
    WorldModelTrainer,
)

# constants

ASIMOV_REPO = 'https://github.com/asimovinc/asimov-1.git'
ASIMOV_SUBDIR = 'sim-model/asimov_1_25dof'
ASIMOV_XML_REL = Path(f'asimov-1/{ASIMOV_SUBDIR}/xml/asimov_1_25dof.xml')

CONTROL_HZ = 50
N_SUBSTEPS = 4
PHYSICS_DT = 1. / (CONTROL_HZ * N_SUBSTEPS)
STEP_DT = PHYSICS_DT * N_SUBSTEPS

NUM_JOINTS = 25
NUM_FEET = 2
NUM_CONTACTS = 4  # [L_heel, L_toe, R_heel, R_toe]
PELVIS_BODY = 1
FEET = ('left', 'right')
WORLD_UP = np.array([0., 0., 1.], dtype = np.float64)

# [g(3), ang(3), q_rel(25), dq(25) | v_heading(3), pelvis_h(1), foot_corner_z(4), foot_flat(2), foot_vxy(4), com_rel_xy(2)] + [phase, dwell]

DIM_PROPRIO = 56
DIM_ACTOR_OBS = DIM_PROPRIO + 2
DIM_STATE = 72
DIM_AUG_STATE = DIM_STATE + 2

# complete full-ROM squat gates (hardware limits: knee [0, 1.50], hip [-1.57, 1.57], ankle [-0.35, 0.35])

H_DOWN, KNEE_DOWN_MIN, HIP_DOWN_MIN, HOLD_BOTTOM = 0.448, 1.44, 1.44, 8
H_UP,   KNEE_UP_MAX,   HIP_UP_MAX,   HOLD_TOP    = 0.622, 0.16, 0.16, 6

TARGET_DOWN, KNEE_DOWN, HIP_DOWN = 0.434, 1.49, 1.54
TARGET_UP,   KNEE_UP,   HIP_UP   = 0.628, 0.06, 0.05

PD_GAINS = (
    ('hip_pitch',      (150., 5., 45.)),
    ('hip_roll',       (150., 5., 45.)),
    ('hip_yaw',        (150., 5., 28.)),
    ('knee',           (150., 5., 45.)),
    ('ankle_pitch',    (110., 5., 40.)),
    ('ankle_roll',     ( 40., 2., 17.)),
    ('waist_yaw',      ( 65., 5., 40.)),
    ('neck_yaw',       ( 20., 2., 12.)),
    ('neck_pitch',     ( 20., 2., 12.)),
    ('shoulder_pitch', ( 57., 5., 30.)),
    ('shoulder_roll',  ( 86., 5., 25.)),
    ('shoulder_yaw',   ( 96., 5., 20.)),
    ('elbow',          ( 40., 2., 12.)),
    ('wrist_yaw',      ( 40., 2., 12.)),
)

STAND_POSE = dict(
    left_hip_pitch_joint = -0.04,      right_hip_pitch_joint = 0.04,
    left_hip_roll_joint = 0.10,        right_hip_roll_joint = -0.10,
    left_knee_joint = 0.08,            right_knee_joint = -0.08,
    left_ankle_pitch_joint = -0.04,    right_ankle_pitch_joint = 0.04,
    left_ankle_roll_joint = 0.10,      right_ankle_roll_joint = -0.10,
    left_shoulder_pitch_joint = -0.15, right_shoulder_pitch_joint = 0.15,
    left_shoulder_roll_joint = -0.08,  right_shoulder_roll_joint = 0.08,
    left_elbow_joint = 0.30,           right_elbow_joint = -0.30,
)

LEG_SCALE = (1.60, 0.45, 0.35, 1.50, 0.35, 0.12)
ARM_SCALE = (1.50, 0.35, 0.25, 0.60, 0.20)
ACTION_SCALE = np.array((*LEG_SCALE, *LEG_SCALE, 0.20, 0.15, 0.25, *ARM_SCALE, *ARM_SCALE), dtype = np.float64)

LEFT_LEG_IDX, RIGHT_LEG_IDX = (0, 1, 2, 3, 4, 5), (6, 7, 8, 9, 10, 11)
RIGHT_ARM_IDX, LEFT_ARM_IDX = (15, 16, 17, 18, 19), (20, 21, 22, 23, 24)
REG_IDX = (1, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24)
REG_STDS = np.array([
    0.45, 0.35, 0.12, 0.45, 0.35, 0.12, 0.10, 0.12, 0.35,
    1.70, 0.28, 0.25, 0.80, 0.30, 1.70, 0.28, 0.25, 0.80, 0.30,
], dtype = np.float32)

# helpers

def exists(v):
    return v is not None

def divisible_by(num, den):
    return (num % den) == 0

def select_device(device_str: str | None = None) -> torch.device:
    if exists(device_str):
        return torch.device(device_str)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')

def ramp(x: Tensor, lo: float, hi: float) -> Tensor:
    return ((x - lo) / (hi - lo)).clamp(0., 1.)

def qpos_knee_hip(qpos: np.ndarray) -> tuple[float, float]:
    q = qpos[7:]
    return 0.5 * (float(q[3]) - float(q[9])), 0.5 * (-float(q[0]) + float(q[6]))

def proprio_angles(obs: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    q_rel = obs[..., 6:31]
    kn = STAND_POSE['left_knee_joint'] + 0.5 * (q_rel[..., 3] - q_rel[..., 9])
    hp = -STAND_POSE['left_hip_pitch_joint'] + 0.5 * (-q_rel[..., 0] + q_rel[..., 6])
    ap = -STAND_POSE['left_ankle_pitch_joint'] + 0.5 * (-q_rel[..., 4] + q_rel[..., 10])
    hr = STAND_POSE['left_hip_roll_joint'] + 0.5 * (q_rel[..., 1] - q_rel[..., 7])
    return kn, hp, ap, hr

def proprio_leg_fk_height(obs: Tensor) -> Tensor:
    g0, neg_g2 = obs[..., 0], -obs[..., 2]
    kn, _, ap, hr = proprio_angles(obs)
    return 0.044 + (0.29466 * torch.cos(ap) + 0.24764 * torch.cos(kn - ap)) * torch.cos(0.5 * hr) + 0.044 * neg_g2 - 0.052 * g0

def make_ref(state: Tensor, squat: Tensor) -> Tensor:
    kn, hp, _, _ = proprio_angles(state)
    return stack((state[..., 59], squat[..., 0], squat[..., 1], kn, hp), dim = -1)

def state_to_actor_obs(aug_state: Tensor, _ = None) -> Tensor:
    stroke = 2. * aug_state[..., DIM_STATE : DIM_STATE + 1] - 1.
    dwell = aug_state[..., DIM_STATE + 1 : DIM_AUG_STATE]
    return cat((aug_state[..., :DIM_PROPRIO], stroke, dwell), dim = -1)

def ensure_asimov_mjcf() -> Path:
    here = Path(__file__).resolve().parent
    for root in (here, here.parent, Path.home() / 'dl', Path.home() / '.cache'):
        if (root / ASIMOV_XML_REL).exists():
            return root / ASIMOV_XML_REL

    parent = here.parent if os.access(here.parent, os.W_OK) else Path.home() / '.cache'
    target = parent / 'asimov-1'
    env = {**os.environ, 'GIT_LFS_SKIP_SMUDGE': '1'}
    subprocess.run(['git', 'clone', '--depth', '1', '--filter=blob:none', '--sparse', ASIMOV_REPO, str(target)], check = True, env = env)
    subprocess.run(['git', '-C', str(target), 'sparse-checkout', 'set', ASIMOV_SUBDIR], check = True, env = env)
    return parent / ASIMOV_XML_REL

def build_asimov_model(mjcf_path: Path) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(mjcf_path))
    for joint in spec.joints:
        if joint.type != mujoco.mjtJoint.mjJNT_HINGE:
            continue
        kp, kd, eff = next(v for k, v in PD_GAINS if k in joint.name)
        act = spec.add_actuator(name = joint.name.replace('_joint', '_act'))
        act.target = joint.name
        act.trntype = mujoco.mjtTrn.mjTRN_JOINT
        act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        act.gainprm[0], act.biasprm[1], act.biasprm[2] = kp, -kp, -kd
        act.forcelimited, act.forcerange = True, [-eff, eff]

    model = spec.compile()
    model.opt.timestep = PHYSICS_DT
    return model

# squat phase & dwell dynamics

def step_squat_phase(phys: Tensor, squat: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    phase, dwell = squat[..., 0], squat[..., 1]
    h = phys[..., 59]
    kn, hp, _, _ = proprio_angles(phys)
    upright = (-phys[..., 2]).clamp(-1., 1.)
    fmin = rearrange(phys[..., 60:64], '... (f c) -> ... f c', f = NUM_FEET).amin(dim = -1).amax(dim = -1)

    valid = ramp(upright, 0.78, 0.84) * ramp(h, 0.36, 0.41) * ramp(fmin, 0.020, 0.012)

    in_bot = (
        valid
        * ramp(h, H_DOWN + 0.008, H_DOWN - 0.010)
        * ramp(kn, KNEE_DOWN_MIN - 0.05, KNEE_DOWN_MIN + 0.02)
        * ramp(hp, HIP_DOWN_MIN - 0.05, HIP_DOWN_MIN + 0.02)
    )
    in_top = (
        valid
        * ramp(h, H_UP - 0.006, H_UP + 0.004)
        * ramp(kn, KNEE_UP_MAX + 0.05, KNEE_UP_MAX - 0.02)
        * ramp(hp, HIP_UP_MAX + 0.05, HIP_UP_MAX - 0.02)
        * ramp(upright, 0.975, 0.990)
    )

    in_goal = (1. - phase) * in_bot + phase * in_top
    next_dwell = ((dwell + (1. - phase) / HOLD_BOTTOM + phase / HOLD_TOP) * in_goal).clamp(0., 1.)

    hold_soft = ramp(next_dwell, 0.88, 1.0)
    hold_complete = (next_dwell >= 0.999).to(next_dwell.dtype) + (hold_soft - hold_soft.detach())

    bottom_ev, rep_ev = (1. - phase) * hold_complete, phase * hold_complete
    next_squat = stack(((phase - rep_ev + bottom_ev).clamp(0., 1.), next_dwell * (1. - hold_complete)), dim = -1)
    return next_squat, valid, in_goal, bottom_ev, rep_ev

class PhaseWorldModel(Module):
    def __init__(self, world_model: WorldModel):
        super().__init__()
        self.world_model = world_model
        self.dim_action = world_model.dim_action
        self.num_discrete_actions = world_model.num_discrete_actions
        self.state_normalizer = world_model.state_normalizer
        self.has_gru = self.structured_input = self.is_latent = self.has_privileged_state = False
        self.dim_step_context = self.dim_explorative_latent = 0

    def forward(self, aug_state: Tensor, action: Tensor, sim_context = None, **kwargs):
        pred = self.world_model(aug_state[..., :DIM_STATE], action, sim_context, **kwargs)
        next_squat, *_ = step_squat_phase(pred.state, aug_state[..., DIM_STATE:])
        return pred._replace(state = cat((pred.state, next_squat), dim = -1))

class AugCritic(Critic):
    def __init__(self, **kwargs):
        super().__init__(dim_state = DIM_STATE, dim_goal = 2, dim_sim_context = 0, **kwargs)

    def latent(self, state: Tensor, goal = None, sim_context = None, **kwargs) -> Tensor:
        if state.shape[-1] == DIM_AUG_STATE and not exists(goal):
            state, goal = state[..., :DIM_STATE], state[..., DIM_STATE:]
        return super().latent(state, goal = goal, sim_context = sim_context, **kwargs)

# environments

class AsimovSquatEnvs:
    def __init__(self, model: mujoco.MjModel, num_envs = 16, horizon = 400, seed = 0, reset_noise_scale = 1.0):
        self.model, self.num_envs, self.horizon = model, num_envs, horizon
        self.reset_noise_scale = float(reset_noise_scale)

        self.floor_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'floor')
        self.foot_geoms = np.array([[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f'{s}_foot{k}_collision') for k in (1, 2, 3, 4)] for s in FEET], dtype = np.int64)
        self.contact_geom_sets = tuple(frozenset(int(g) for g in sl) for sl in (self.foot_geoms[0, :2], self.foot_geoms[0, 2:], self.foot_geoms[1, :2], self.foot_geoms[1, 2:]))
        self.all_foot_geoms = frozenset().union(*self.contact_geom_sets)
        self.foot_rads = model.geom_size[self.foot_geoms, 0].copy()
        self.foot_bodies = np.array([model.geom_bodyid[row[0]] for row in self.foot_geoms], dtype = np.int64)
        self.joint_names = tuple(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i + 1) for i in range(NUM_JOINTS))
        self.joint_lo, self.joint_hi = model.jnt_range[1:, 0].copy(), model.jnt_range[1:, 1].copy()

        d0 = mujoco.MjData(model)
        mujoco.mj_resetData(model, d0)
        d0.qpos[2] = 0.70
        for i, name in enumerate(self.joint_names):
            d0.qpos[7 + i] = d0.ctrl[i] = STAND_POSE.get(name, 0.0)
        mujoco.mj_forward(model, d0)
        d0.qpos[2] -= float((d0.geom_xpos[self.foot_geoms, 2] - self.foot_rads).min())
        mujoco.mj_forward(model, d0)

        self.home_qpos, self.home_ctrl = d0.qpos.copy(), d0.ctrl.copy()
        self.datas = [mujoco.MjData(model) for _ in range(num_envs)]
        self.rngs = [np.random.default_rng(seed + i) for i in range(num_envs)]
        self.steps = np.zeros(num_envs, dtype = np.int64)
        self.reps = np.zeros(num_envs, dtype = np.int64)
        self.states = np.zeros((num_envs, DIM_STATE), dtype = np.float32)
        self.contacts = np.zeros((num_envs, NUM_CONTACTS), dtype = np.float32)
        self.squats = np.zeros((num_envs, 2), dtype = np.float32)  # [phase, dwell]
        self._vel_buf = np.zeros(6, dtype = np.float64)
        self.reset_all()

    def _scan_contacts(self, d: mujoco.MjData) -> tuple[np.ndarray, bool]:
        c, bad_floor = np.zeros(NUM_CONTACTS, dtype = np.float32), False
        fg, sets, all_f = self.floor_geom, self.contact_geom_sets, self.all_foot_geoms
        for ci in range(d.ncon):
            g1, g2 = int(d.contact[ci].geom1), int(d.contact[ci].geom2)
            if g1 != fg and g2 != fg:
                continue
            other = g2 if g1 == fg else g1
            if other not in all_f:
                bad_floor = True
                continue
            for ch, s in enumerate(sets):
                if other in s:
                    c[ch] = 1.0
                    break
        return c, bad_floor

    def _extract_state(self, d: mujoco.MjData) -> tuple[np.ndarray, float, float, float]:
        rot = rearrange(d.xmat[PELVIS_BODY], '(i j) -> i j', i = 3)
        g = -(rot.T @ WORLD_UP)
        upright, pelvis_h = float(-g[2]), float(d.xpos[PELVIS_BODY, 2])

        mujoco.mj_objectVelocity(self.model, d, mujoco.mjtObj.mjOBJ_BODY, PELVIS_BODY, self._vel_buf, 1)
        ang_local = self._vel_buf[:3].copy()
        mujoco.mj_objectVelocity(self.model, d, mujoco.mjtObj.mjOBJ_BODY, PELVIS_BODY, self._vel_buf, 0)
        lin_world = self._vel_buf[3:6].copy()

        qw, qx, qy, qz = d.qpos[3:7]
        yaw = math.atan2(2. * (qw * qz + qx * qy), 1. - 2. * (qy * qy + qz * qz))
        cy, sy = math.cos(yaw), math.sin(yaw)
        to_h = lambda xy: np.array([cy * xy[0] + sy * xy[1], -sy * xy[0] + cy * xy[1]])

        fz = d.geom_xpos[self.foot_geoms, 2] - self.foot_rads
        foot_corner_z = np.array([fz[0, :2].min(), fz[0, 2:].min(), fz[1, :2].min(), fz[1, 2:].min()])
        foot_flat = np.clip(d.xmat[self.foot_bodies, 8], 0., 1.)
        foot_vxy = np.empty(4)
        for fi in range(NUM_FEET):
            mujoco.mj_objectVelocity(self.model, d, mujoco.mjtObj.mjOBJ_BODY, int(self.foot_bodies[fi]), self._vel_buf, 0)
            foot_vxy[2 * fi : 2 * fi + 2] = to_h(self._vel_buf[3:5])

        com_rel_xy = to_h(d.subtree_com[PELVIS_BODY, :2] - d.geom_xpos[self.foot_geoms, :2].mean(axis = (0, 1)))
        state = np.concatenate([
            g, ang_local, d.qpos[7:] - self.home_qpos[7:], d.qvel[6:],
            [*to_h(lin_world[:2]), lin_world[2]], [pelvis_h], foot_corner_z, foot_flat, foot_vxy, com_rel_xy
        ]).astype(np.float32)

        return state, upright, pelvis_h, float(max(fz[0].min(), fz[1].min()))

    def _set_balanced_squat_pose(self, d: mujoco.MjData, knee: float, hr: float = 0.14):
        ap = -min(0.32, 0.45 * knee)
        l_hp = max(-1.57, -(max(0., min(0.41, (knee - 0.50) * 0.42)) + knee + ap))
        tp, arm_f = -(l_hp + knee + ap), 0.15 + 1.35 * (knee / 1.50)

        d.qpos[3:7], d.qpos[2] = [math.cos(0.5 * tp), 0., math.sin(0.5 * tp), 0.], 0.70
        vals = dict(
            left_hip_pitch_joint = l_hp, right_hip_pitch_joint = -l_hp,
            left_hip_roll_joint = hr, right_hip_roll_joint = -hr,
            left_ankle_roll_joint = np.clip(hr, -0.1, 0.1), right_ankle_roll_joint = np.clip(-hr, -0.1, 0.1),
            left_knee_joint = knee, right_knee_joint = -knee,
            left_ankle_pitch_joint = ap, right_ankle_pitch_joint = -ap,
            left_shoulder_pitch_joint = -arm_f, right_shoulder_pitch_joint = arm_f,
            left_shoulder_roll_joint = -0.08, right_shoulder_roll_joint = 0.08,
            left_elbow_joint = 0.25, right_elbow_joint = -0.25,
        )
        for j, name in enumerate(self.joint_names):
            d.qpos[7 + j] = np.clip(vals.get(name, 0.0), self.joint_lo[j], self.joint_hi[j])

        mujoco.mj_forward(self.model, d)
        d.qpos[2] -= float((d.geom_xpos[self.foot_geoms, 2] - self.foot_rads).min())
        d.ctrl[:] = d.qpos[7:].copy()

    def reset_one(self, i: int, *, clean = False):
        d, rng = self.datas[i], self.rngs[i]
        mujoco.mj_resetData(self.model, d)
        d.qpos[:], d.qvel[:] = self.home_qpos, 0.
        s = 0. if clean else self.reset_noise_scale

        phase = dwell = 0.0
        if s > 0. and rng.random() < 0.45:
            knee = float(rng.uniform(0.05, 1.50))
            self._set_balanced_squat_pose(d, knee, hr = float(rng.uniform(0.08, 0.28)))
            if knee >= 1.40:
                phase = 1.0 if rng.random() < 0.6 else 0.0
                dwell = float(rng.uniform(0.0, 0.6)) if phase < 0.5 else 0.0
            elif knee > 0.20:
                phase = 1.0 if rng.random() < 0.5 else 0.0
        else:
            d.ctrl[:] = self.home_ctrl

        if s > 0.:
            d.qpos[2] += s * rng.uniform(0., 0.008)
            d.qpos[7:] = np.clip(d.qpos[7:] + s * rng.uniform(-0.03, 0.03, size = NUM_JOINTS), self.joint_lo, self.joint_hi)
            d.qvel[:] = s * rng.uniform(-0.08, 0.08, size = self.model.nv)

        mujoco.mj_forward(self.model, d)
        self.steps[i] = self.reps[i] = 0
        self.squats[i] = (phase, dwell)
        self.states[i], _, _, _ = self._extract_state(d)
        self.contacts[i], _ = self._scan_contacts(d)

    def reset_all(self, *, clean = False):
        for i in range(self.num_envs):
            self.reset_one(i, clean = clean)

    def step(self, actions: np.ndarray, *, auto_reset = True):
        a = np.clip(np.asarray(actions, dtype = np.float64), -1., 1.)
        next_states, next_contacts, next_squats = np.empty_like(self.states), np.empty_like(self.contacts), self.squats.copy()
        terms, truncs = np.zeros(self.num_envs, dtype = bool), np.zeros(self.num_envs, dtype = bool)

        for i, d in enumerate(self.datas):
            d.ctrl[:] = np.clip(self.home_ctrl + ACTION_SCALE * a[i], self.joint_lo, self.joint_hi)
            mujoco.mj_step(self.model, d, nstep = N_SUBSTEPS)
            self.steps[i] += 1

            if not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()):
                next_states[i], next_contacts[i], terms[i] = self.states[i], 0., True
            else:
                st, upright, pelvis_h, max_foot_min_z = self._extract_state(d)
                ct, bad_floor = self._scan_contacts(d)
                next_states[i], next_contacts[i] = st, ct
                terms[i] = (upright < 0.55) or (pelvis_h < 0.30) or bad_floor
                truncs[i] = (self.steps[i] >= self.horizon) and not terms[i]

                if not terms[i]:
                    kn, hp = qpos_knee_hip(d.qpos)
                    grounded = max_foot_min_z <= 0.015
                    phase, dwell = float(self.squats[i, 0]), float(self.squats[i, 1])

                    if phase < 0.5:
                        in_goal = grounded and (upright >= 0.84) and (pelvis_h <= H_DOWN) and (kn >= KNEE_DOWN_MIN) and (hp >= HIP_DOWN_MIN)
                        dwell = min(1., dwell + 1. / HOLD_BOTTOM) if in_goal else 0.
                        if dwell >= 1. - 1e-6:
                            phase, dwell = 1., 0.
                    else:
                        in_goal = grounded and (upright >= 0.985) and (pelvis_h >= H_UP) and (kn <= KNEE_UP_MAX) and (hp <= HIP_UP_MAX)
                        dwell = min(1., dwell + 1. / HOLD_TOP) if in_goal else 0.
                        if dwell >= 1. - 1e-6:
                            phase, dwell = 0., 0.
                            self.reps[i] += 1
                    next_squats[i] = (phase, dwell)

            if auto_reset and (terms[i] or truncs[i]):
                self.reset_one(i)
            else:
                self.states[i], self.contacts[i], self.squats[i] = next_states[i], next_contacts[i], next_squats[i]

        return next_states, next_contacts, next_squats, terms, truncs

# reward

def asimov_squat_termination(next_states: Tensor, references = None) -> Tensor:
    p_tilt = torch.sigmoid((0.65 - (-next_states[..., 2])) * 16.)
    p_low = torch.sigmoid((0.33 - next_states[..., 59]) * 35.)
    return (1. - (1. - p_tilt) * (1. - p_low)).clamp(0., 1.)

class AsimovSquatReward(Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('left_leg_idx',  as_tensor(LEFT_LEG_IDX,  dtype = torch.long))
        self.register_buffer('right_leg_idx', as_tensor(RIGHT_LEG_IDX, dtype = torch.long))
        self.register_buffer('left_arm_idx',  as_tensor(LEFT_ARM_IDX,  dtype = torch.long))
        self.register_buffer('right_arm_idx', as_tensor(RIGHT_ARM_IDX, dtype = torch.long))
        self.register_buffer('reg_idx',       as_tensor(REG_IDX,       dtype = torch.long))
        self.register_buffer('reg_stds',      as_tensor(REG_STDS,      dtype = torch.float32))

    def forward(self, next_states: Tensor, references: Tensor, *, actions = None, past_actions = None, **_) -> Tensor:
        g, ang, q_rel, dq = next_states[..., 0:3], next_states[..., 3:6], next_states[..., 6:31], next_states[..., 31:56]
        vx, vy, pelvis_h = next_states[..., 56], next_states[..., 57], next_states[..., 59]
        corner_z, foot_flat, foot_vxy, com_rel_xy = next_states[..., 60:64], next_states[..., 64:66].clamp(0., 1.), next_states[..., 66:70], next_states[..., 70:72]
        upright = (-g[..., 2]).clamp(-1., 1.)
        kn, hp, _, _ = proprio_angles(next_states)
        stand = torch.sigmoid((upright - 0.78) * 20.) * torch.sigmoid((pelvis_h - 0.36) * 35.)

        # complete-squat progress, bottom/top holds, and rep completion

        prev_h = cat((references[:, 0:1], pelvis_h[:, :-1]), dim = 1)
        prev_squat = cat((rearrange(references[:, 1:3].clamp(0., 1.), 'b d -> b 1 d'), next_states[:, :-1, DIM_STATE:]), dim = 1)
        prev_k = cat((references[:, 3:4], kn[:, :-1]), dim = 1)
        prev_hp = cat((references[:, 4:5], hp[:, :-1]), dim = 1)
        prev_phase = prev_squat[..., 0]

        _, valid, in_goal, bottom_evs, rep_evs = step_squat_phase(next_states[..., :DIM_STATE], prev_squat)

        dir_sign = 2. * prev_phase - 1.
        prog_dh = valid * dir_sign * (pelvis_h.clamp(0.420, 0.640) - prev_h.clamp(0.420, 0.640))
        prog_dk = valid * -dir_sign * (kn.clamp(0., 1.50) - prev_k.clamp(0., 1.50))
        prog_dhp = valid * -dir_sign * (hp.clamp(0., 1.57) - prev_hp.clamp(0., 1.57))

        r_squat = (
            120. * prog_dh + 16. * prog_dk + 14. * prog_dhp
            + 3.5 * in_goal + 50. * bottom_evs + 75. * rep_evs
            - 8.0 * (pelvis_h - ((1. - prev_phase) * TARGET_DOWN + prev_phase * TARGET_UP)).square()
            - 0.35 * (kn - ((1. - prev_phase) * KNEE_DOWN + prev_phase * KNEE_UP)).square()
            - 0.30 * (hp - ((1. - prev_phase) * HIP_DOWN + prev_phase * HIP_UP)).square()
        )

        # upright balance & depth-proportional forward torso lean

        allow_pitch = 0.14 + 0.34 * ((TARGET_UP - pelvis_h) / (TARGET_UP - TARGET_DOWN)).clamp(0., 1.)
        r_alive = 2.35 * stand - 4.5 * asimov_squat_termination(next_states)
        r_posture = (
            - 10. * g[..., 1].square()
            - 22. * F.relu(-g[..., 0] - 0.01).square()
            - 10. * F.relu(g[..., 0] - allow_pitch).square()
            - 0.25 * g[..., 0].square()
            - 3.0 * vx.square().clamp(max = 4.)
            - 3.0 * vy.square().clamp(max = 4.)
            - 0.22 * (ang[..., 0].square() + ang[..., 1].square()).clamp(max = 16.)
            - 2.0 * ang[..., 2].square().clamp(max = 16.)
            - 12. * (com_rel_xy[..., 0].square() + 2. * com_rel_xy[..., 1].square()).clamp(max = 0.5)
            - 35. * F.relu(-com_rel_xy[..., 0] - 0.015).square().clamp(max = 0.25)
        )

        # planted flat soles, symmetry, and smoothness

        lift_sum = reduce(F.relu(corner_z - 0.004), '... c -> ...', 'sum')
        r_feet = (
            - 22. * lift_sum.clamp(max = 0.25)
            - 8. * reduce(1. - foot_flat, '... f -> ...', 'sum')
            - 18. * reduce(foot_vxy.square(), '... d -> ...', 'sum').clamp(max = 4.)
        )

        leg_sym = reduce((q_rel.index_select(-1, self.left_leg_idx) + q_rel.index_select(-1, self.right_leg_idx)).square(), '... d -> ...', 'mean')
        arm_sym = reduce((q_rel.index_select(-1, self.left_arm_idx) + q_rel.index_select(-1, self.right_arm_idx)).square(), '... d -> ...', 'mean')
        reg_pen = reduce((q_rel.index_select(-1, self.reg_idx) / self.reg_stds).square(), '... d -> ...', 'mean')
        r_form = -2.5 * leg_sym - 0.8 * arm_sym - 0.28 * reg_pen

        r_smooth = -0.014 * reduce(dq.square(), '... d -> ...', 'mean').clamp(max = 100.)
        if exists(actions):
            has_prev = exists(past_actions) and past_actions.shape[1] >= 2
            pad_prev = past_actions[:, -2:] if has_prev else repeat(actions[:, :1], 'b 1 d -> b 2 d')
            a_seq = cat((pad_prev, actions), dim = 1)
            da = a_seq[:, 2:] - a_seq[:, 1:-1]
            d2a = a_seq[:, 2:] - 2. * a_seq[:, 1:-1] + a_seq[:, :-2]
            r_smooth = (
                r_smooth
                - 2.8 * reduce(da.square(), '... d -> ...', 'mean')
                - 1.8 * reduce(d2a.square(), '... d -> ...', 'mean')
                - 0.015 * reduce(actions.square(), '... d -> ...', 'mean')
            )

        return (r_squat + r_alive + r_posture + r_feet + r_form + r_smooth) * 0.25

# actor

class AsimovSquatActor(Module):
    def __init__(self, obs_window = 8, action_window = 3, dim_hidden = 256, depth = 3):
        super().__init__()
        self.dim_action, self.dim_hidden = NUM_JOINTS, dim_hidden
        self.obs_history = HistoryWindow(obs_window, DIM_ACTOR_OBS, pad_mode = 'replicate')
        self.action_history = HistoryWindow(action_window, NUM_JOINTS, lag = 1, pad_mode = 'zero')
        self.dim_in = obs_window * DIM_ACTOR_OBS + action_window * NUM_JOINTS
        self.net = NormedMLP(self.dim_in, *([dim_hidden] * depth), NUM_JOINTS, activation = SiLU())
        init.orthogonal_(self.net.layers[-1][0].weight, gain = 0.01)
        init.zeros_(self.net.layers[-1][0].bias)

    def latent(self, x: Tensor | tuple[Tensor, ...]) -> Tensor:
        x = cat(x, dim = -1) if isinstance(x, (list, tuple)) else x
        pad = self.dim_in - size(x, '... [d]')
        h = pad_right_at_dim(x, pad, dim = -1) if pad > 0 else x
        for layer in self.net.layers[:-1]:
            h = layer(h)
        return h

    def forward(self, x: Tensor | tuple[Tensor, ...]) -> Tensor:
        return self.net.layers[-1](self.latent(x)).tanh()

class AsimovSquatDeployPolicy:
    def __init__(self, actor: AsimovSquatActor, obs_normalizer, batch_size: int, device: torch.device, noise = 0.):
        self.actor, self.obs_normalizer, self.noise = actor, obs_normalizer, noise
        self.obs_cache = None
        self.action_cache = actor.action_history.init_cache(batch_size, device = device)
        self.ar_noise = torch.zeros((batch_size, actor.dim_action), device = device)
        self.squat = torch.zeros((batch_size, 2), device = device)

    def __call__(self, state: Tensor, *, squat: Tensor | None = None, random = False) -> Tensor:
        proprio = state[..., :DIM_PROPRIO]

        if exists(squat):
            self.squat = squat.to(device = proprio.device, dtype = proprio.dtype)
        else:
            h_fk = proprio_leg_fk_height(proprio)
            kn, hp, _, _ = proprio_angles(proprio)
            upright = (-proprio[..., 2]).clamp(-1., 1.)
            phase, dwell = self.squat[:, 0], self.squat[:, 1]
            is_down = phase < 0.5
            in_bot = is_down & (upright >= 0.84) & (h_fk <= H_DOWN) & (kn >= KNEE_DOWN_MIN) & (hp >= HIP_DOWN_MIN)
            in_top = (~is_down) & (upright >= 0.985) & (h_fk >= H_UP) & (kn <= KNEE_UP_MAX) & (hp <= HIP_UP_MAX)
            dwell = torch.where(in_bot | in_top, (dwell + torch.where(is_down, 1. / HOLD_BOTTOM, 1. / HOLD_TOP)).clamp(max = 1.), 0.)
            done_hold = dwell >= (1. - 1e-6)
            self.squat = stack((torch.where(done_hold, 1. - phase, phase), torch.where(done_hold, 0., dwell)), dim = -1)

        obs = cat((proprio, rearrange(2. * self.squat[:, 0] - 1., 'b -> b 1'), self.squat[:, 1:2]), dim = -1)
        obs = self.obs_normalizer.normalize(obs) if exists(self.obs_normalizer) else obs
        obs_w, self.obs_cache = self.actor.obs_history.step(obs, self.obs_cache)
        past_act = self.actor.action_history.read(self.action_cache)

        if random or self.noise > 0.:
            rho = 0.90 if random else 0.85
            self.ar_noise = rho * self.ar_noise + math.sqrt(1. - rho * rho) * torch.randn_like(self.ar_noise)

        if random:
            base_a = (proprio[..., 6:31] / as_tensor(ACTION_SCALE, device = proprio.device, dtype = proprio.dtype)).clamp(-1., 1.)
            action = (base_a + self.ar_noise * 0.28).clamp(-1., 1.)
        else:
            feat = safe_cat((rearrange(obs_w, 'b w d -> b (w d)'), rearrange(past_act, 'b w d -> b (w d)')), dim = -1)
            action = self.actor(feat)
            if self.noise > 0.:
                action = (action + self.ar_noise * self.noise).clamp(-1., 1.)

        self.action_cache = self.actor.action_history.push(action, self.action_cache)
        return action

    def reset(self, done: Tensor, *, init_squat: Tensor | None = None):
        self.obs_cache = self.actor.obs_history.reset(self.obs_cache, done)
        self.action_cache = self.actor.action_history.reset(self.action_cache, done)
        self.ar_noise[done] = 0.
        self.squat[done] = init_squat[done].to(self.squat) if exists(init_squat) else 0.

# eval & render

@torch.no_grad()
def evaluate_asimov_squat(
    model,
    actor,
    obs_normalizer,
    device,
    *,
    reward_fn: AsimovSquatReward | None = None,
    num_episodes = 8,
    horizon = 400,
    render_path: Path | None = None
) -> dict:
    envs = AsimovSquatEnvs(model, num_envs = num_episodes, horizon = horizon, seed = 99_000, reset_noise_scale = 0.)
    envs.reset_all(clean = True)
    policy = AsimovSquatDeployPolicy(actor, obs_normalizer, num_episodes, device)

    init_states = envs.states.copy()
    init_xy = np.array([d.qpos[:2].copy() for d in envs.datas])

    alive = np.ones(num_episodes, dtype = bool)
    surv = np.zeros(num_episodes, dtype = np.int64)
    h_min, h_max = np.full(num_episodes, 10.), np.zeros(num_episodes)
    min_knee, max_knee, max_hip = np.full(num_episodes, 10.), np.zeros(num_episodes), np.zeros(num_episodes)
    flats, lifts_mm, da_sq, eval_aug, eval_act, eval_alive, frames = [], [], [], [], [], [], []
    prev_act = None

    renderer = mujoco.Renderer(model, height = 480, width = 640) if exists(render_path) else None
    cam = mujoco.MjvCamera() if exists(render_path) else None
    if exists(cam):
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.distance, cam.azimuth, cam.elevation = 2.25, 128, -10
        cam.lookat[:] = [0., 0., 0.54]

    with temp_eval(actor):
        for _ in range(horizon):
            if not alive.any():
                break

            step_alive = alive.copy()
            actions = policy(as_tensor(envs.states, device = device)).cpu().numpy()
            if exists(prev_act):
                da_sq.append(float(np.mean((actions[alive] - prev_act[alive]) ** 2)))
            prev_act = actions.copy()

            next_st, _, next_sq, term, trunc = envs.step(actions, auto_reset = False)
            eval_aug.append(np.concatenate([next_st, next_sq], axis = -1))
            eval_act.append(actions.copy())
            eval_alive.append(step_alive)

            if exists(renderer) and alive[0]:
                cam.lookat[:2] = envs.datas[0].qpos[:2]
                renderer.update_scene(envs.datas[0], camera = cam)
                img = Image.fromarray(renderer.render().copy())
                draw = ImageDraw.Draw(img)
                k0, hp0 = map(math.degrees, qpos_knee_hip(envs.datas[0].qpos))
                ph0, dw0 = float(envs.squats[0, 0]), float(envs.squats[0, 1])
                stage = ('HOLD BOT' if dw0 > 0. else 'DOWN') if ph0 < 0.5 else ('LOCKOUT' if dw0 > 0. else 'UP')
                draw.rectangle([12, 12, 505, 38], fill = (15, 20, 28))
                hud = f'REPS: {int(envs.reps[0]):2d}  |  h: {next_st[0, 59]:.3f}m  |  knee: {k0:4.1f} deg  |  hip: {hp0:4.1f} deg  |  {stage}'
                draw.text((22, 19), hud, fill = (120, 245, 175) if dw0 > 0. else (240, 245, 250))
                frames.append(np.asarray(img))

            for i in np.flatnonzero(alive):
                h, upright_i = float(next_st[i, 59]), float(-next_st[i, 2])
                if not term[i] and upright_i >= 0.80 and h >= 0.36:
                    h_min[i], h_max[i] = min(h_min[i], h), max(h_max[i], h)
                    kn, hp = qpos_knee_hip(envs.datas[i].qpos)
                    min_knee[i], max_knee[i], max_hip[i] = min(min_knee[i], kn), max(max_knee[i], kn), max(max_hip[i], hp)
                flats.append(float(next_st[i, 64:66].mean()))
                lifts_mm.append(float(np.maximum(0., next_st[i, 60:64]).max()) * 1000.)
                surv[i] += 1
                if term[i] or trunc[i]:
                    alive[i] = False

    h_min = np.where(h_min > 5., init_states[:, 59], h_min)
    h_max = np.where(h_max <= 0., init_states[:, 59], h_max)
    min_knee = np.where(min_knee > 5., STAND_POSE['left_knee_joint'], min_knee)
    drift_cm = np.array([float(np.linalg.norm(envs.datas[i].qpos[:2] - init_xy[i])) * 100. for i in range(num_episodes)])

    ev_return = 0.
    if exists(reward_fn) and eval_aug:
        aug_t = as_tensor(np.stack(eval_aug, axis = 1), dtype = torch.float32, device = device)
        act_t = as_tensor(np.stack(eval_act, axis = 1), dtype = torch.float32, device = device)
        alive_t = as_tensor(np.stack(eval_alive, axis = 1), dtype = torch.float32, device = device)
        ref_t = make_ref(as_tensor(init_states, dtype = torch.float32, device = device), torch.zeros((num_episodes, 2), device = device))
        ev_return = reduce(reward_fn(aug_t, ref_t, actions = act_t) * alive_t, 'b t -> b', 'sum').mean().item()

    if exists(renderer):
        renderer.close()
        if frames:
            render_path.parent.mkdir(parents = True, exist_ok = True)
            imageio.mimsave(render_path, frames, fps = CONTROL_HZ)
            webp_imgs = [Image.fromarray(f).resize((512, 384), Image.LANCZOS) for f in frames[::2]]
            webp_imgs[0].save(render_path.with_suffix('.webp'), save_all = True, append_images = webp_imgs[1:], duration = int(2000 / CONTROL_HZ), loop = 0, quality = 72, method = 4)

    dur_s = max(1e-6, float(surv.mean()) * STEP_DT)
    mean_reps = float(envs.reps.mean())

    return dict(
        ev_return = ev_return,
        ev_reps = mean_reps,
        ev_reps_per_min = float(mean_reps * 60. / dur_s),
        ev_h_min = float(h_min.mean()),
        ev_h_max = float(h_max.mean()),
        ev_rom_m = float(np.maximum(0., h_max - h_min).mean()),
        ev_min_knee = float(min_knee.mean()),
        ev_max_knee = float(max_knee.mean()),
        ev_max_hip = float(max_hip.mean()),
        ev_survival = float(surv.mean() / horizon),
        ev_flat = float(np.mean(flats)) if flats else 0.,
        ev_lift_mm = float(np.mean(lifts_mm)) if lifts_mm else 0.,
        ev_drift_cm = float(drift_cm.mean()),
        ev_da_rms = float(math.sqrt(np.mean(da_sq))) if da_sq else 0.,
    )

def save_convergence_plot(history: list[dict], out_path: Path):
    if len(history) < 2:
        return

    xs = [h['env_steps'] / 1000. for h in history]
    fig, axes = plt.subplots(2, 3, figsize = (13.5, 7.2), dpi = 150)

    panels = (
        ('Episode Return', 'Return', None, (('ev_return', 1., '-o', '#1f77b4', 'Return'),)),
        ('Complete Full-ROM Reps (8s)', 'Reps', None, (('ev_reps', 1., '-o', '#e76f51', 'Complete Reps (8s)'),)),
        ('Pelvis Height Envelope', 'Meters', (H_DOWN, f'Bottom <= {H_DOWN:.3f}m'), (('ev_h_min', 1., '-o', '#2a9d8f', 'Min h (bottom)'), ('ev_h_max', 1., '--s', '#264653', 'Max h (lockout)'))),
        ('Survival & Sole Flatness', '%', None, (('ev_survival', 100., '-o', '#2a9d8f', 'Survival %'), ('ev_flat', 100., '--s', '#264653', 'Sole Flat %'))),
        ('Knee ROM (deg) & Foot Lift', 'deg / mm', None, (('ev_max_knee', 180. / math.pi, '-o', '#e76f51', 'Max Knee (deg)'), ('ev_min_knee', 180. / math.pi, '--s', '#457b9d', 'Min Knee (deg)'), ('ev_lift_mm', 1., ':^', '#8d99ae', 'Lift (mm)'))),
        ('World Model & Contact', 'Value', None, (('wm_loss', 1., '-o', '#1f77b4', 'WM loss'), ('contact_foot_acc', 1., '--s', '#2a9d8f', 'Lift-Off Acc'))),
    )

    for ax, (title, ylabel, hline, series) in zip(axes.flat, panels):
        for key, scale, style, color, label in series:
            if key in history[-1]:
                ax.plot(xs, [h.get(key, 0.) * scale for h in history], style, ms = 3, color = color, label = label)
        if exists(hline):
            ax.axhline(hline[0], color = '#e76f51', ls = ':', lw = 1.1, label = hline[1])
            ax.axhline(H_UP, color = '#457b9d', ls = ':', lw = 1.1, label = f'Lockout >= {H_UP:.3f}m')
        ax.set(title = title, xlabel = 'Env steps (k)', ylabel = ylabel)
        ax.legend(fontsize = 7.5, loc = 'best')
        ax.grid(alpha = 0.3)

    axes[1, 0].set_ylim(-5, 105)
    fig.suptitle('SuperMimic Asimov-1 (25-DOF) — Complete Full-ROM Squats', fontsize = 12, fontweight = 'bold')
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches = 'tight')
    plt.close(fig)

# train

def train(
    out_dir = './results_asimov_squat',
    ckpt_path = './asimov-squat.pt',
    seed = 42,
    num_iterations = 240,
    num_envs = 16,
    horizon = 400,
    wm_horizon = 16,
    imag_horizon = 48,
    batch_size = 256,
    warmup_steps = 300,
    warmup_wm_updates = 300,
    collect_steps = 32,
    wm_updates = 16,
    policy_updates = 4,
    critic_updates = 4,
    obs_window = 8,
    action_window = 3,
    actor_lr = 3e-4,
    risk_aversion = 0.25,
    risk_floor = 0.10,
    use_contact_aux = True,
    contact_aux_weight = 0.5,
    eval_every = 10,
    save_video = True,
    eval_only = False,
    device: str | None = None
):
    dev = select_device(device)
    torch.manual_seed(seed)
    np.random.seed(seed)

    out_path, ckpt_file = Path(out_dir), Path(ckpt_path)
    out_path.mkdir(parents = True, exist_ok = True)
    ckpt_file.parent.mkdir(parents = True, exist_ok = True)

    mj_model = build_asimov_model(ensure_asimov_mjcf())
    train_envs = AsimovSquatEnvs(mj_model, num_envs = num_envs, horizon = horizon, seed = seed)

    actor = AsimovSquatActor(obs_window = obs_window, action_window = action_window).to(dev)
    ema_actor = EMA(actor, beta = 0.98, include_online_model = False, update_after_step = 0, update_every = 1).to(dev)
    world_model = WorldModel(
        dim_state = DIM_STATE, dim_action = NUM_JOINTS, dim_sim_context = 0,
        dim_hiddens = (512, 512, 512), activation = SiLU(), normed_mlp = True,
        pred_residual_state = True, pred_terminal = False, pred_reward = False,
        num_contacts = NUM_CONTACTS, contact_loss_weight = 0.1,
        rollout_loss_decay = 0.95, state_noise_scale = 0.01, state_normalizer = True
    ).to(dev)
    critic = AugCritic(dim_hiddens = (256, 256), activation = SiLU(), normed_mlp = True, state_normalizer = world_model.state_normalizer).to(dev)
    reward_fn = AsimovSquatReward().to(dev)

    supermimic = SuperMimic(
        actor = actor, world_model = PhaseWorldModel(world_model), critic = critic,
        use_ema_critic = True, critic_ema_decay = 0.99,
        state_to_obs = state_to_actor_obs,
        obs_history = actor.obs_history, action_history = actor.action_history,
        obs_normalizer = True, reward_fn = reward_fn,
        termination_fn = asimov_squat_termination,
        discount_factor = 0.985,
        observation_noise_scale = torch.tensor([0.01] * DIM_PROPRIO + [0., 0.]),
        use_median_grad_clip = True, risk_aversion = risk_aversion
    ).to(dev)

    if eval_only:
        ckpt = torch.load(ckpt_file, map_location = dev, weights_only = False)
        actor.load_state_dict(ckpt['actor'])
        supermimic.obs_normalizer.load_state_dict(ckpt['obs_normalizer'])
        ev = evaluate_asimov_squat(mj_model, actor, supermimic.obs_normalizer, dev, reward_fn = reward_fn, horizon = horizon, render_path = (out_path / 'asimov_squat.mp4') if save_video else None)
        print(
            f'[EVAL] ret={ev["ev_return"]:.1f} | reps={ev["ev_reps"]:.1f} ({ev["ev_reps_per_min"]:.0f}/min) | '
            f'h=[{ev["ev_h_min"]:.3f},{ev["ev_h_max"]:.3f}]m (rom={ev["ev_rom_m"]*100:.1f}cm) | '
            f'knee=[{math.degrees(ev["ev_min_knee"]):.1f},{math.degrees(ev["ev_max_knee"]):.1f}]deg | hip={math.degrees(ev["ev_max_hip"]):.1f}deg | '
            f'surv={ev["ev_survival"]*100:.0f}% | flat={ev["ev_flat"]*100:.1f}% | lift={ev["ev_lift_mm"]:.1f}mm',
            flush = True
        )
        return ev

    policy_config = dict(
        obs_window = obs_window, action_window = action_window,
        dim_proprio = DIM_PROPRIO, dim_actor_obs = DIM_ACTOR_OBS, dim_action = NUM_JOINTS, control_hz = CONTROL_HZ,
        h_down = H_DOWN, h_up = H_UP, knee_down_min = KNEE_DOWN_MIN, hip_down_min = HIP_DOWN_MIN,
        knee_up_max = KNEE_UP_MAX, hip_up_max = HIP_UP_MAX, hold_bottom = HOLD_BOTTOM, hold_top = HOLD_TOP,
        joint_names = train_envs.joint_names, home_qpos = train_envs.home_qpos.tolist(),
        home_ctrl = train_envs.home_ctrl.tolist(), action_scale = ACTION_SCALE.tolist()
    )

    buffer = StreamReplayBuffer(
        num_streams = num_envs, capacity = 160_000,
        fields = dict(
            state = ('float', DIM_STATE), action = ('float', NUM_JOINTS),
            next_state = ('float', DIM_STATE), contacts = ('float', NUM_CONTACTS),
            squat = ('float', 2), next_squat = ('float', 2),
            terminal = 'float', is_real = ('bool', (), False)
        )
    )
    real_only = dict(is_real = True)
    recent_mix = [(0.5, dict(max_age = 40_000)), (0.5, dict())]
    wm_fit_kwargs = dict(batch_size = batch_size, horizon = wm_horizon, fields = ('state', 'action', 'next_state', 'contacts'), sample_kwargs = dict(mixture = recent_mix))

    wm_trainer = WorldModelTrainer(world_model, lr = 5e-4, weight_decay = 1e-2, lr_end = 5e-5, total_steps = warmup_wm_updates + num_iterations * wm_updates)
    actor_opt = AdamW(actor.parameters(), lr = actor_lr, betas = (0.9, 0.95), weight_decay = 1e-5)
    actor_sched = CosineAnnealingLR(actor_opt, T_max = max(1, num_iterations * policy_updates), eta_min = actor_lr * 0.05)
    critic_opt = AdamW(critic.parameters(), lr = 3e-4, weight_decay = 1e-5)
    deploy = AsimovSquatDeployPolicy(actor, supermimic.obs_normalizer, num_envs, dev, noise = 0.18)

    contact_head = contact_opt = contact_stats = None
    if use_contact_aux:
        contact_head = AnticipatoryContactHead.from_supermimic(supermimic, NUM_CONTACTS, num_bins = 4, bin_width = 5, bin_mode = 'any', first_contact = True, num_feet = NUM_CONTACTS).to(dev)
        contact_opt = AdamW(contact_head.parameters(), lr = 3e-4, weight_decay = 0.)

    seed_horizon = max(obs_window, action_window + 1)
    history, total_steps, best_score, t0 = [], 0, -float('inf'), time.perf_counter()

    def collect(n_steps: int, *, random = False, noise = 0.18):
        nonlocal total_steps
        deploy.noise = noise

        with temp_eval(actor), torch.no_grad():
            for _ in range(n_steps):
                cur_s, cur_sq = train_envs.states.copy(), train_envs.squats.copy()
                cur_s_t, cur_sq_t = as_tensor(cur_s, device = dev), as_tensor(cur_sq, device = dev)
                if not random:
                    supermimic.obs_normalizer.init_stats(state_to_actor_obs(cat((cur_s_t, cur_sq_t), dim = -1)))

                act_np = deploy(cur_s_t, squat = cur_sq_t, random = random).cpu().numpy()
                next_s, next_c, next_sq, term, trunc = train_envs.step(act_np, auto_reset = True)
                done = term | trunc

                for i in range(num_envs):
                    buffer.store_step(i, state = cur_s[i], action = act_np[i], next_state = next_s[i], contacts = next_c[i], squat = cur_sq[i], next_squat = next_sq[i], terminal = float(term[i]), is_real = True)
                    if term[i]:
                        for _ in range(wm_horizon - 1):
                            buffer.store_step(i, state = next_s[i], action = np.zeros(NUM_JOINTS, dtype = np.float32), next_state = next_s[i], contacts = next_c[i], squat = next_sq[i], next_squat = next_sq[i], terminal = 1., is_real = False)
                    if done[i]:
                        buffer.end_episode(i)

                total_steps += num_envs
                if done.any():
                    deploy.reset(as_tensor(done, device = dev), init_squat = as_tensor(train_envs.squats, device = dev))

    def step_contact_aux():
        if not exists(contact_head):
            return None

        t0_idx, seq_len, last_stats = seed_horizon - 1, seed_horizon - 1 + contact_head.horizon, None
        for mod in (actor, critic, contact_head):
            mod.train()

        for _ in range(4):
            try:
                sb = buffer.sample(batch_size, horizon = seq_len, filter_fields = real_only, window_filter_mode = 'all', to_named_tuple = ('state', 'action', 'contacts', 'squat'), mixture = recent_mix, device = dev)
            except ValueError:
                return last_stats

            a_loss, c_loss, last_stats = contact_head.actor_critic_losses(supermimic, cat((sb.state, sb.squat), dim = -1), sb.action, 1. - sb.contacts, t0 = t0_idx)
            for opt in (actor_opt, critic_opt, contact_opt):
                opt.zero_grad(set_to_none = True)
            (contact_aux_weight * (a_loss + c_loss)).backward()
            for mod in (actor, critic, contact_head):
                clip_grad_norm_(mod.parameters(), 0.5)
            for opt in (actor_opt, critic_opt, contact_opt):
                opt.step()
                opt.zero_grad(set_to_none = True)

        return last_stats

    def squat_score(ev: dict) -> float:
        planted = max(0., 1. - ev['ev_lift_mm'] / 35.)
        return (500. if ev['ev_survival'] >= 0.99 else 0.) + 120. * ev['ev_reps'] + 150. * ev['ev_rom_m'] * planted + 40. * ev['ev_flat'] - 0.5 * ev['ev_drift_cm'] + 0.25 * ev['ev_return']

    def save_ckpt(eval_actor: Module, extra: dict = dict()):
        torch.save(dict(
            actor = eval_actor.state_dict(), obs_normalizer = supermimic.obs_normalizer.state_dict(),
            critic = critic.state_dict(), world_model = world_model.state_dict(),
            state_normalizer = world_model.state_normalizer.state_dict(), config = policy_config, history = history, **extra
        ), ckpt_file)

    def log_eval(it: int, wm_loss: float):
        nonlocal best_score
        ev = evaluate_asimov_squat(mj_model, ema_actor.ema_model, supermimic.obs_normalizer, dev, reward_fn = reward_fn)
        elapsed = time.perf_counter() - t0
        c_extra = dict(contact_foot_acc = round(contact_stats.foot_acc, 4), contact_loss = round(contact_stats.loss, 4)) if exists(contact_stats) else {}
        c_str = f'c_acc {contact_stats.foot_acc*100:4.1f}% | ' if exists(contact_stats) else ''
        history.append(dict(iteration = it, env_steps = total_steps, elapsed_s = round(elapsed, 1), wm_loss = round(wm_loss, 5), **c_extra, **ev))
        print(
            f'[Asimov-Squat] it {it:3d} | steps {total_steps:6d} | wm {wm_loss:.4f} | {c_str}'
            f'ret {ev["ev_return"]:6.1f} | reps {ev["ev_reps"]:4.1f} ({ev["ev_reps_per_min"]:3.0f}/m) | '
            f'h [{ev["ev_h_min"]:.3f},{ev["ev_h_max"]:.3f}] | k [{math.degrees(ev["ev_min_knee"]):4.1f},{math.degrees(ev["ev_max_knee"]):4.1f}] | '
            f'hp {math.degrees(ev["ev_max_hip"]):4.1f} | surv {ev["ev_survival"]*100:4.0f}% | flat {ev["ev_flat"]:.2f} | lift {ev["ev_lift_mm"]:4.1f}mm | da {ev["ev_da_rms"]:.2f} | {elapsed:5.1f}s',
            flush = True
        )
        score = squat_score(ev)
        if score > best_score:
            best_score = score
            save_ckpt(ema_actor.ema_model, extra = dict(best_eval = ev))

    # warmup

    collect(warmup_steps, random = True)
    warm_b = buffer.sample(min(2048, total_steps), filter_fields = real_only, fields = ('state', 'squat'), device = dev)
    supermimic.obs_normalizer.update(state_to_actor_obs(cat((warm_b['state'], warm_b['squat']), dim = -1)))
    wm_loss = wm_trainer.fit(buffer, warmup_wm_updates, **wm_fit_kwargs)
    log_eval(0, wm_loss)

    # training loop

    for it in range(1, num_iterations + 1):
        frac = (it - 1) / max(1, num_iterations - 1)
        collect(collect_steps, noise = 0.20 + (0.03 - 0.20) * frac)
        wm_loss = wm_trainer.fit(buffer, wm_updates, **wm_fit_kwargs)

        actor.train()
        critic.train()
        cur_risk = risk_floor + (risk_aversion - risk_floor) * 0.5 * (1. + math.cos(math.pi * frac)) if risk_aversion > 0. else 0.

        for _ in range(policy_updates):
            sb = buffer.sample(batch_size, horizon = seed_horizon, filter_fields = real_only, window_filter_mode = 'all', mixture = recent_mix, to_named_tuple = ('state', 'action', 'squat'), device = dev)
            sb_aug = cat((sb.state, sb.squat), dim = -1)
            s0 = sb_aug[:, -1]

            rollout = supermimic(s0, references = make_ref(s0, sb.squat[:, -1]), past_obs = state_to_actor_obs(sb_aug[:, :-1]), past_actions = sb.action[:, -(action_window + 1):-1], num_rollout_timesteps = imag_horizon)

            with torch.no_grad(), frozen(supermimic.target_critic, eval = True):
                v0 = supermimic.target_critic(s0)

            actor_loss = supermimic.actor_loss(rollout.rewards, pred_terminal = rollout.terminals, final_state = rollout.states[:, -1], baseline_value = v0, risk_aversion = cur_risk)

            actor_opt.zero_grad()
            actor_loss.backward()
            clip_grad_norm_(actor.parameters(), 1.)
            clip_grad_value_(actor.parameters(), 0.1)
            actor_opt.step()
            actor_sched.step()
            ema_actor.update()

            for c_i in range(critic_updates):
                c_loss = None
                if c_i == critic_updates - 1:
                    try:
                        rb = buffer.sample(batch_size, horizon = 24, max_age = 12_000, fallback_on_empty = True, filter_fields = real_only, window_filter_mode = 'all', to_named_tuple = ('state', 'action', 'next_state', 'terminal', 'squat', 'next_squat'), device = dev)
                    except ValueError:
                        rb = None
                    if exists(rb):
                        with torch.no_grad():
                            r_rews = reward_fn(cat((rb.next_state, rb.next_squat), dim = -1), make_ref(rb.state[:, 0], rb.squat[:, 0]), actions = rb.action)
                        r_states = cat((rb.state, rb.next_state[:, -1:]), dim = 1)
                        r_squats = cat((rb.squat, rb.next_squat[:, -1:]), dim = 1)
                        c_loss = supermimic.critic_loss(cat((r_states, r_squats), dim = -1), r_rews, pred_terminal = rb.terminal, lam = 0.95)

                if not exists(c_loss):
                    c_loss = supermimic.critic_loss(rollout.states, rollout.rewards, pred_terminal = rollout.terminals, lam = 0.95)

                critic_opt.zero_grad()
                c_loss.backward()
                clip_grad_norm_(critic.parameters(), 1.)
                critic_opt.step()
                supermimic.update_ema()

        if use_contact_aux:
            contact_stats = step_contact_aux()
            ema_actor.update()
            supermimic.update_ema()

        if divisible_by(it, eval_every) or it == num_iterations:
            log_eval(it, wm_loss)

    # final eval & export

    best_ckpt = torch.load(ckpt_file, map_location = dev, weights_only = False)
    actor.load_state_dict(best_ckpt['actor'])
    supermimic.obs_normalizer.load_state_dict(best_ckpt['obs_normalizer'])

    final_ev = evaluate_asimov_squat(mj_model, actor, supermimic.obs_normalizer, dev, reward_fn = reward_fn, horizon = horizon, render_path = (out_path / 'asimov_squat.mp4') if save_video else None)
    save_ckpt(actor, extra = dict(final = final_ev))
    save_convergence_plot(history, out_path / 'convergence.png')

    elapsed = round(time.perf_counter() - t0, 1)
    (out_path / 'metrics.json').write_text(json.dumps(dict(history = history, final = final_ev, total_s = elapsed, ckpt_path = str(ckpt_file)), indent = 2))
    print(
        f'[FINAL] ckpt={ckpt_file} | ret={final_ev["ev_return"]:.1f} | reps={final_ev["ev_reps"]:.1f} ({final_ev["ev_reps_per_min"]:.0f}/min) | '
        f'h=[{final_ev["ev_h_min"]:.3f},{final_ev["ev_h_max"]:.3f}]m (rom={final_ev["ev_rom_m"]*100:.1f}cm) | '
        f'knee=[{math.degrees(final_ev["ev_min_knee"]):.1f},{math.degrees(final_ev["ev_max_knee"]):.1f}]deg | hip={math.degrees(final_ev["ev_max_hip"]):.1f}deg | '
        f'surv={final_ev["ev_survival"]*100:.0f}% | flat={final_ev["ev_flat"]*100:.1f}% | lift={final_ev["ev_lift_mm"]:.1f}mm | drift={final_ev["ev_drift_cm"]:.1f}cm | time={elapsed:.1f}s',
        flush = True
    )

if __name__ == '__main__':
    fire.Fire(train)
