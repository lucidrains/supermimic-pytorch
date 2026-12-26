# /// script
# requires-python = ">= 3.10"
# dependencies = [
#     "supermimic-pytorch>=0.5.0",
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

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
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
from torch import Tensor, as_tensor, cat
from torch.distributions import Normal, kl_divergence
from torch.nn import Module, SiLU, init
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW

from einops import einsum, rearrange, reduce, repeat
from ema_pytorch import EMA
from memmap_replay_buffer import StreamReplayBuffer
from torch_einops_utils import pad_right_at_dim, safe_cat, temp_eval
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
PELVIS_BODY = 1
FEET = ('left', 'right')

BALL_RADIUS = 0.40
BALL_MASS = 15.0

PROJ_SPECS = (
    # (name, shape, size, mass, base_rgb, accent_rgb)
    ('proj_sphere_0', 'sphere', (0.110, 0.0, 0.0),     1.6, (238, 96, 28),  (252, 240, 210)),
    ('proj_cube_0',   'box',    (0.095, 0.095, 0.095), 1.8, (242, 192, 34), (72, 54, 24)),
    ('proj_sphere_1', 'sphere', (0.125, 0.0, 0.0),     2.3, (24, 192, 158), (242, 248, 246)),
    ('proj_cube_1',   'box',    (0.105, 0.105, 0.105), 2.5, (212, 54, 148), (248, 224, 240)),
)
NUM_PROJ = len(PROJ_SPECS)
PROJ_PARK_XY = 80.0

# heading-frame, translation- & yaw-invariant state layout:
# proprio [0:56]:  g(3), ang_local(3), q_rel(25), dq(25)
# ball    [56:83]: com_v(3), pelvis_h(1), com_rel_xy(2), pelvis_rel(3),
#                  foot_dist(2), foot_xy(4), foot_align(2), foot_slip(4), ball_v(3), ball_w(3)
# cmd     [83]:    cmd_vx(1)

DIM_STATE = 83
DIM_CMD = 1
DIM_AUG_STATE = DIM_STATE + DIM_CMD

CMD_MAX = 0.45
EVAL_SPEED = 0.40
CLEAR_HEIGHT = 0.055

CIRCUS_SCHEDULE = (
    (2.0,  0.00, 'BALANCE'),
    (4.0,  0.40, 'ROLL FORWARD'),
    (2.0,  0.00, 'BRAKE & HOLD'),
    (4.0, -0.40, 'ROLL BACKWARD'),
    (2.0,  0.00, 'STOP & BALANCE'),
)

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
    left_hip_pitch_joint = -0.16,      right_hip_pitch_joint = 0.16,
    left_hip_roll_joint = -0.04,       right_hip_roll_joint = 0.04,
    left_knee_joint = 0.28,            right_knee_joint = -0.28,
    left_ankle_pitch_joint = -0.12,    right_ankle_pitch_joint = 0.12,
    left_ankle_roll_joint = 0.06,      right_ankle_roll_joint = -0.06,
    left_shoulder_pitch_joint = -0.10, right_shoulder_pitch_joint = 0.10,
    left_shoulder_roll_joint = -0.35,  right_shoulder_roll_joint = 0.35,
    left_elbow_joint = 0.35,           right_elbow_joint = -0.35,
)

LEG_SCALE = (0.65, 0.32, 0.25, 0.65, 0.35, 0.12)
ARM_SCALE = (0.55, 0.45, 0.25, 0.35, 0.15)
ACTION_SCALE = np.array((*LEG_SCALE, *LEG_SCALE, 0.22, 0.15, 0.15, *ARM_SCALE, *ARM_SCALE), dtype = np.float64)

LEG_STD = (0.48, 0.18, 0.12, 0.52, 0.28, 0.10)
ARM_STD = (0.55, 0.45, 0.25, 0.35, 0.20)
POSE_STDS = np.array((*LEG_STD, *LEG_STD, 0.12, 0.12, 0.12, *ARM_STD, *ARM_STD), dtype = np.float32)

LEG_IDX = tuple(range(0, 12))
TORSO_IDX = (12, 13, 14)
ARM_IDX = tuple(range(15, 25))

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

def sync_device(dev: torch.device):
    if dev.type == 'mps':
        torch.mps.synchronize()
    elif dev.type == 'cuda':
        torch.cuda.synchronize()

def yaw_from_quat(q) -> float:
    qw, qx, qy, qz = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return math.atan2(2. * (qw * qz + qx * qy), 1. - 2. * (qy * qy + qz * qz))

def unit_vec(az: float) -> np.ndarray:
    return np.array([math.cos(az), math.sin(az)], dtype = np.float64)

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

def make_circus_ball_texture(w = 256, h = 128) -> np.ndarray:
    u = np.linspace(0., 1., w, endpoint = False)[None, :]
    v = np.linspace(0., 1., h, endpoint = False)[:, None]
    rgb = lambda r, g, b: np.array([r, g, b], dtype = np.uint8)

    img = np.where(((np.floor(u * 12.) % 2) == 0)[:, :, None], rgb(205, 42, 46), rgb(244, 236, 218))
    dv = np.abs(v - 0.5)
    img = np.where((dv < 0.06)[:, :, None], rgb(32, 58, 94), img)
    img = np.where((((dv >= 0.06) & (dv < 0.085)) | (v < 0.12) | (v > 0.88))[:, :, None], rgb(235, 185, 55), img)

    dots = (4. * ((u * 12.) % 1. - 0.5) ** 2 + ((v - 0.5) / 0.06) ** 2) < 0.35
    return np.ascontiguousarray(np.where(dots[:, :, None], rgb(245, 240, 225), img), dtype = np.uint8)

def make_proj_sphere_texture(base_rgb, accent_rgb, w = 128, h = 64) -> np.ndarray:
    u = np.linspace(0., 1., w, endpoint = False)[None, :]
    v = np.linspace(0., 1., h, endpoint = False)[:, None]
    base = np.array(base_rgb, dtype = np.uint8)
    acc = np.array(accent_rgb, dtype = np.uint8)
    stripe = (np.abs(v - 0.5) < 0.09) | (((np.floor(u * 6.) % 2) == 0) & (np.abs(v - 0.5) < 0.24))
    return np.ascontiguousarray(np.where(stripe[:, :, None], acc, base), dtype = np.uint8)

def make_proj_cube_texture(base_rgb, accent_rgb, w = 64, h = 64) -> np.ndarray:
    u = np.linspace(0., 1., w, endpoint = False)[None, :]
    v = np.linspace(0., 1., h, endpoint = False)[:, None]
    base = np.array(base_rgb, dtype = np.uint8)
    acc = np.array(accent_rgb, dtype = np.uint8)
    border = (u < 0.12) | (u > 0.88) | (v < 0.12) | (v > 0.88)
    diag = (np.abs(u - v) < 0.06) | (np.abs(u + v - 1.) < 0.06)
    return np.ascontiguousarray(np.where((border | diag)[:, :, None], acc, base), dtype = np.uint8)

def build_asimov_ball_model(
    mjcf_path: Path,
    *,
    ball_radius: float = BALL_RADIUS,
    ball_mass: float = BALL_MASS
) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(mjcf_path))

    for joint in spec.joints:
        if joint.type != mujoco.mjtJoint.mjJNT_HINGE:
            continue
        kp, kd, eff = next(v for k, v in PD_GAINS if k in joint.name)
        act = spec.add_actuator(name = joint.name.replace('_joint', '_act'))
        act.target = joint.name
        act.trntype, act.gaintype, act.biastype = mujoco.mjtTrn.mjTRN_JOINT, mujoco.mjtGain.mjGAIN_FIXED, mujoco.mjtBias.mjBIAS_AFFINE
        act.gainprm[0], act.biasprm[1], act.biasprm[2] = kp, -kp, -kd
        act.forcelimited, act.forcerange = True, [-eff, eff]

    for geom in spec.geoms:
        if geom.name == 'floor':
            geom.friction, geom.condim = [1.2, 0.005, 0.001], 6
        elif 'foot' in geom.name and 'collision' in geom.name:
            geom.friction, geom.condim = [1.0, 0.01, 0.0005], 4

    for side in FEET:
        g = spec.body(f'{side}_ankle_roll_link').add_geom(name = f'{side}_foot_sole_collision')
        g.type, g.pos, g.size = mujoco.mjtGeom.mjGEOM_BOX, [0.0385, 0., -0.029], [0.082, 0.024, 0.005]
        g.group, g.contype, g.conaffinity, g.priority = 3, 1, 1, 1
        g.condim, g.friction, g.mass, g.density = 4, [1.0, 0.01, 0.0005], 0., 0.

    tex_img = make_circus_ball_texture()
    tex = spec.add_texture(name = 'circus_ball_tex')
    tex.type, tex.width, tex.height, tex.nchannel, tex.data = mujoco.mjtTexture.mjTEXTURE_2D, tex_img.shape[1], tex_img.shape[0], 3, tex_img.tobytes()

    mat = spec.add_material(name = 'circus_ball_mat')
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = 'circus_ball_tex'
    mat.specular, mat.shininess, mat.reflectance = 0.35, 0.45, 0.05

    ball = spec.worldbody.add_body(name = 'rolling_ball', pos = [0., 0., ball_radius])
    ball.add_freejoint(name = 'ball_freejoint')
    bg = ball.add_geom(name = 'rolling_ball_geom')
    bg.type, bg.size, bg.mass, bg.material = mujoco.mjtGeom.mjGEOM_SPHERE, [ball_radius, 0., 0.], ball_mass, 'circus_ball_mat'
    bg.group, bg.contype, bg.conaffinity, bg.condim, bg.friction = 0, 1, 1, 6, [1.1, 0.005, 0.001]

    # physical rigid-body projectile pool (spheres + cubes thrown at humanoid & circus sphere)

    for idx, (pname, shape, sz, mass, base_rgb, acc_rgb) in enumerate(PROJ_SPECS):
        ptex_img = make_proj_sphere_texture(base_rgb, acc_rgb) if shape == 'sphere' else make_proj_cube_texture(base_rgb, acc_rgb)
        ptex = spec.add_texture(name = f'{pname}_tex')
        ptex.type = mujoco.mjtTexture.mjTEXTURE_2D
        ptex.width, ptex.height, ptex.nchannel, ptex.data = ptex_img.shape[1], ptex_img.shape[0], 3, ptex_img.tobytes()

        pmat = spec.add_material(name = f'{pname}_mat')
        pmat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f'{pname}_tex'
        pmat.specular, pmat.shininess, pmat.reflectance = 0.40, 0.45, 0.04

        pb = spec.worldbody.add_body(name = pname, pos = [PROJ_PARK_XY + 4. * idx, PROJ_PARK_XY, sz[0] + 1e-3])
        pb.add_freejoint(name = f'{pname}_jnt')
        pg = pb.add_geom(name = f'{pname}_geom')
        pg.type = mujoco.mjtGeom.mjGEOM_SPHERE if shape == 'sphere' else mujoco.mjtGeom.mjGEOM_BOX
        pg.size, pg.mass, pg.material = list(sz), mass, f'{pname}_mat'
        pg.group, pg.contype, pg.conaffinity, pg.condim = 0, 2, 1, 4
        pg.friction = [0.55, 0.005, 0.001]
        pg.solref = [0.012, 0.55]

    model = spec.compile()
    model.opt.timestep = PHYSICS_DT
    return model

# adversarial throws (physical spheres & cubes hurled at humanoid torso/pelvis & circus sphere underneath,
# guided by biomechanical vulnerability + critic -dV/dv gradients, plus imagined impulses for WM-BPTT)

def _rand_quat(rng: np.random.Generator) -> np.ndarray:
    q = rng.normal(size = 4)
    n = float(np.linalg.norm(q))
    return q / n if n > 1e-8 else np.array([1., 0., 0., 0.], dtype = np.float64)

class BallAdversarialPush:
    def __init__(self, scale: float = 0., adv_prob: float = 0.65, ball_target_prob: float = 0.40):
        self.scale = float(scale)
        self.adv_prob = float(np.clip(adv_prob, 0., 1.))
        self.ball_target_prob = float(np.clip(ball_target_prob, 0., 1.))
        self._state: dict[int, dict] = {}

    def _park_slot(self, d: mujoco.MjData, slot: int, qadrs: np.ndarray, vadrs: np.ndarray, half_h: np.ndarray, st: dict | None = None):
        q, v = int(qadrs[slot]), int(vadrs[slot])
        d.qpos[q : q + 7] = [PROJ_PARK_XY + 4. * slot, PROJ_PARK_XY, float(half_h[slot]) + 1e-3, 1., 0., 0., 0.]
        d.qvel[v : v + 6] = 0.
        if exists(st):
            st['active'][slot] = False
            st['hit_step'][slot] = -1
            st['counted'][slot] = False

    def reset(
        self,
        data: mujoco.MjData,
        rng,
        *,
        env_idx: int,
        proj_qadrs: np.ndarray,
        proj_vadrs: np.ndarray,
        proj_half_h: np.ndarray,
        eval_mode: bool = False
    ):
        st = dict(
            next_throw = 55 if eval_mode else int(rng.integers(35, 85)),
            active = np.zeros(NUM_PROJ, dtype = bool),
            launch_step = np.full(NUM_PROJ, -1, dtype = np.int64),
            hit_step = np.full(NUM_PROJ, -1, dtype = np.int64),
            counted = np.zeros(NUM_PROJ, dtype = bool),
            meta = [dict(shape = 'SPHERE', target = 'torso', speed = 0., mass = 0.) for _ in range(NUM_PROJ)],
            cursor = 0,
            num_events = 0,
            last_label = '',
        )
        for k in range(NUM_PROJ):
            self._park_slot(data, k, proj_qadrs, proj_vadrs, proj_half_h, st)
        self._state[env_idx] = st

    def has_nearby_active(self, data: mujoco.MjData, env_idx: int, ball_body: int, proj_qadrs: np.ndarray, radius: float = 0.95) -> bool:
        st = self._state.get(env_idx)
        if not exists(st) or not st['active'].any():
            return False
        bx, by = float(data.xpos[ball_body, 0]), float(data.xpos[ball_body, 1])
        r2 = radius * radius
        active = st['active']
        for k in range(NUM_PROJ):
            if active[k]:
                q = int(proj_qadrs[k])
                dx = float(data.qpos[q]) - bx
                dy = float(data.qpos[q + 1]) - by
                if dx * dx + dy * dy <= r2:
                    return True
        return False

    def active_count(self, env_idx: int) -> int:
        st = self._state.get(env_idx)
        return int(st['active'].sum()) if exists(st) else 0

    def _adv_azimuth(self, d: mujoco.MjData, ball_body: int, foot_sites: np.ndarray, rng) -> tuple[float, bool]:
        drift = d.subtree_com[PELVIS_BODY, :2] - d.xpos[ball_body, :2]
        if np.linalg.norm(drift) > 0.025:
            return math.atan2(drift[1], drift[0]) + float(rng.uniform(-0.30, 0.30)), True

        lean = d.xmat[PELVIS_BODY].reshape(3, 3)[:2, 2]
        if np.linalg.norm(lean) > 0.045:
            return math.atan2(lean[1], lean[0]) + float(rng.uniform(-0.30, 0.30)), True

        pl, pr = d.site_xpos[int(foot_sites[0])], d.site_xpos[int(foot_sites[1])]
        if abs(float(pl[2] - pr[2])) > 0.008:
            diff = (pl - pr) if pl[2] > pr[2] else (pr - pl)
            if np.linalg.norm(diff[:2]) > 0.01:
                return math.atan2(diff[1], diff[0]) + float(rng.uniform(-0.35, 0.35)), True

        vel = d.qvel[:2]
        if np.linalg.norm(vel) > 0.12:
            sign = 1. if rng.random() < 0.5 else -1.
            return math.atan2(vel[1], vel[0]) + sign * (0.5 * math.pi) + float(rng.uniform(-0.30, 0.30)), True

        return float(rng.uniform(-math.pi, math.pi)), False

    def launch(
        self,
        data: mujoco.MjData,
        sim_step: int,
        rng,
        *,
        env_idx: int,
        target: str,
        az: float,
        speed: float,
        torso_geom: int,
        pelvis_geom: int,
        ball_body: int,
        ball_dof_adr: int,
        ball_radius: float,
        proj_qadrs: np.ndarray,
        proj_vadrs: np.ndarray,
        proj_half_h: np.ndarray,
        eval_mode: bool = False,
        tag: str = '',
    ) -> str:
        st = self._state.get(env_idx)
        if not exists(st):
            self.reset(data, rng, env_idx = env_idx, proj_qadrs = proj_qadrs, proj_vadrs = proj_vadrs, proj_half_h = proj_half_h, eval_mode = eval_mode)
            st = self._state[env_idx]

        # choose an inactive slot in round-robin order (alternating spheres & cubes); recycle oldest if full
        slot = None
        for off in range(NUM_PROJ):
            cand = (st['cursor'] + off) % NUM_PROJ
            if not st['active'][cand]:
                slot = cand
                break
        if not exists(slot):
            slot = int(np.argmin(st['launch_step']))
        st['cursor'] = (slot + 1) % NUM_PROJ

        speed = float(np.clip(speed, 2.2, 7.5))
        dist = float(np.clip(speed * (0.38 if eval_mode else float(rng.uniform(0.32, 0.46))), 1.35, 2.25))
        ft = dist / speed
        u = unit_vec(az)

        if target == 'torso':
            p_t = data.geom_xpos[torso_geom].copy()
            if not eval_mode:
                p_t[2] += float(rng.uniform(-0.08, 0.08))
            v_t = data.subtree_linvel[PELVIS_BODY][:2]
        elif target == 'pelvis':
            p_t = data.geom_xpos[pelvis_geom].copy()
            if not eval_mode:
                p_t[2] += float(rng.uniform(-0.02, 0.06))
            v_t = data.subtree_linvel[PELVIS_BODY][:2]
        else:
            p_t = data.xpos[ball_body].copy()
            p_t[2] = ball_radius + (0.02 if eval_mode else float(rng.uniform(-0.03, 0.08)))
            v_t = data.qvel[ball_dof_adr : ball_dof_adr + 2]

        p_aim = p_t + np.array([float(v_t[0]) * ft, float(v_t[1]) * ft, 0.], dtype = np.float64)
        p0 = p_aim - np.array([dist * u[0], dist * u[1], 0.], dtype = np.float64)
        z_off = 0.16 if target == 'ball' else (0.05 if eval_mode else float(rng.uniform(-0.10, 0.16)))
        p0[2] = max(float(proj_half_h[slot]) + 0.32, float(p_aim[2]) + z_off)
        v0 = (p_aim - p0) / ft + np.array([0., 0., 0.5 * 9.81 * ft], dtype = np.float64)

        quat = np.array([1., 0., 0., 0.], dtype = np.float64) if eval_mode else _rand_quat(rng)
        spin = np.array([4.5, -3.5, 2.5], dtype = np.float64) if eval_mode else rng.uniform(-7.5, 7.5, 3)

        qadr, vadr = int(proj_qadrs[slot]), int(proj_vadrs[slot])
        data.qpos[qadr : qadr + 7] = [p0[0], p0[1], p0[2], quat[0], quat[1], quat[2], quat[3]]
        data.qvel[vadr : vadr + 6] = [v0[0], v0[1], v0[2], spin[0], spin[1], spin[2]]

        shape_lbl = 'SPHERE' if PROJ_SPECS[slot][1] == 'sphere' else 'CUBE'
        mass = float(PROJ_SPECS[slot][3])
        tgt_lbl = target.upper()
        prefix = f'{tag} ' if tag else ''
        lbl = f'{prefix}{shape_lbl} ({mass:.1f}kg) -> {tgt_lbl} {speed:.1f}m/s'

        st['active'][slot] = True
        st['launch_step'][slot] = sim_step
        st['hit_step'][slot] = -1
        st['counted'][slot] = False
        st['meta'][slot] = dict(shape = shape_lbl, target = tgt_lbl, speed = speed, mass = mass, label = lbl)
        st['num_events'] += 1
        st['last_label'] = lbl
        return lbl

    def record_hit(self, env_idx: int, slot: int, hit_target: str, sim_step: int) -> tuple[bool, str]:
        st = self._state.get(env_idx)
        if not exists(st) or not st['active'][slot]:
            return False, ''
        is_first = not bool(st['counted'][slot])
        if st['hit_step'][slot] < 0:
            st['hit_step'][slot] = sim_step
        st['counted'][slot] = True
        if not is_first:
            return False, ''
        m = st['meta'][slot]
        lbl = f'HIT {m["shape"]} -> {hit_target.upper()} ({m["speed"]:.1f}m/s)'
        st['last_label'] = lbl
        return True, lbl

    def step(
        self,
        data: mujoco.MjData,
        sim_step: int,
        rng,
        *,
        env_idx: int,
        torso_geom: int,
        pelvis_geom: int,
        ball_body: int,
        ball_dof_adr: int,
        ball_radius: float,
        foot_sites: np.ndarray,
        proj_qadrs: np.ndarray,
        proj_vadrs: np.ndarray,
        proj_half_h: np.ndarray,
        eval_mode: bool = False
    ) -> tuple[bool, str]:
        st = self._state.get(env_idx)
        if not exists(st):
            self.reset(data, rng, env_idx = env_idx, proj_qadrs = proj_qadrs, proj_vadrs = proj_vadrs, proj_half_h = proj_half_h, eval_mode = eval_mode)
            st = self._state[env_idx]

        # recycle projectiles after post-impact rebound or flight timeout (and clear slow floor chocks near ball)
        bpos = data.xpos[ball_body]
        for k in range(NUM_PROJ):
            if not st['active'][k]:
                continue
            age = sim_step - int(st['launch_step'][k])
            hs = int(st['hit_step'][k])
            expired = (hs >= 0 and (sim_step - hs) >= 45) or (age >= 75)
            if not expired and hs >= 0 and (sim_step - hs) >= 18:
                q, v = int(proj_qadrs[k]), int(proj_vadrs[k])
                dxy = math.hypot(float(data.qpos[q] - bpos[0]), float(data.qpos[q + 1] - bpos[1]))
                spd = float(np.linalg.norm(data.qvel[v : v + 3]))
                if dxy < ball_radius + 0.30 and spd < 0.45:
                    expired = True
            if expired:
                self._park_slot(data, k, proj_qadrs, proj_vadrs, proj_half_h, st)

        if self.scale <= 0.:
            return False, ''

        if sim_step >= st['next_throw']:
            ev = st['num_events']
            if eval_mode:
                # period-5 target cycle coprime to NUM_PROJ=4 so both spheres & cubes hit both humanoid & circus ball
                target = ('torso', 'ball', 'pelvis', 'ball', 'torso')[ev % 5]
                az = (env_idx * 1.15 + ev * 1.65 + 0.35) % (2. * math.pi)
                speed = (2.0 + 4.4 * self.scale) * (0.90 if target != 'ball' else 0.86)
                st['next_throw'] = sim_step + 65
            else:
                r = rng.random()
                target = 'ball' if r < self.ball_target_prob else ('torso' if r < self.ball_target_prob + 0.35 else 'pelvis')
                if rng.random() < self.adv_prob:
                    az, is_adv = self._adv_azimuth(data, ball_body, foot_sites, rng)
                else:
                    az, is_adv = float(rng.uniform(-math.pi, math.pi)), False
                mult = float(rng.uniform(0.72 if is_adv else 0.62, 1.05))
                speed = (2.0 + 4.4 * self.scale) * mult * (0.94 if target == 'ball' else 1.0)
                st['next_throw'] = sim_step + int(rng.integers(45, 100))

            lbl = self.launch(
                data, sim_step, rng, env_idx = env_idx, target = target, az = az, speed = speed,
                torso_geom = torso_geom, pelvis_geom = pelvis_geom, ball_body = ball_body,
                ball_dof_adr = ball_dof_adr, ball_radius = ball_radius,
                proj_qadrs = proj_qadrs, proj_vadrs = proj_vadrs, proj_half_h = proj_half_h,
                eval_mode = eval_mode
            )
            return True, lbl

        return False, ''

@contextmanager
def imagined_ball_push(world_model: Module, impulses: Tensor | None):
    if not exists(impulses):
        yield
        return

    step = 0

    def hook(_mod, _inp, out):
        nonlocal step
        t, step = step, step + 1
        if t >= impulses.shape[1] or not hasattr(out, 'state'):
            return out
        n = out.state.shape[0]
        delta = torch.zeros_like(out.state)
        delta[:, 3:6] = impulses[:n, t, 0:3]
        delta[:, 56:59] = impulses[:n, t, 3:6]
        delta[:, 77:80] = impulses[:n, t, 6:9]
        return out._replace(state = out.state + delta)

    handle = world_model.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()

def apply_critic_adv_push(
    critic: Critic,
    aug_states_t: Tensor,
    envs: AsimovBallEnvs,
    scale: float,
    cooldown: np.ndarray,
    *,
    push_prob: float = 0.020,
    stride: int = 4,
) -> np.ndarray:
    launched = np.zeros(envs.num_envs, dtype = bool)
    if scale <= 0.:
        return launched

    cooldown[:] = np.maximum(0, cooldown - stride)
    ready = np.flatnonzero(cooldown <= 0)
    if ready.size == 0:
        return launched

    ready_t = as_tensor(ready, dtype = torch.long, device = aug_states_t.device)
    with torch.enable_grad():
        s_var = aug_states_t.index_select(0, ready_t).detach().clone().requires_grad_(True)
        g_s, = torch.autograd.grad(critic(s_var).sum(), s_var)

    g_w, g_v, g_bv = g_s[:, 3:5].detach(), g_s[:, 56:58].detach(), g_s[:, 77:79].detach()
    v_np, w_np, bv_np = g_v.norm(dim = -1).cpu().numpy(), g_w.norm(dim = -1).cpu().numpy(), g_bv.norm(dim = -1).cpu().numpy()
    dv_dir = -F.normalize(g_v, dim = -1, eps = 1e-6).cpu().numpy()
    dbv_dir = -F.normalize(g_bv, dim = -1, eps = 1e-6).cpu().numpy()

    hum_vuln = v_np + 0.35 * w_np
    ball_vuln = 0.65 * bv_np
    vuln = hum_vuln + ball_vuln
    med_vuln = float(np.median(vuln))
    eff_prob = min(0.85, push_prob * stride)

    for loc_i, i in enumerate(ready):
        if not envs.push_env_mask[i]:
            continue
        rng = envs.rngs[i]
        if envs.pusher.active_count(i) >= 2:
            continue
        if rng.random() >= eff_prob * (1.8 if vuln[loc_i] >= med_vuln else 0.4) or (v_np[loc_i] < 1e-6 and bv_np[loc_i] < 1e-6):
            continue

        d = envs.datas[i]
        yaw = yaw_from_quat(d.qpos[3:7])
        cy, sy = math.cos(yaw), math.sin(yaw)
        rot = np.array([[cy, -sy], [sy, cy]])

        p_ball = float(ball_vuln[loc_i] / max(vuln[loc_i], 1e-6))
        if bv_np[loc_i] > 1e-6 and rng.random() < np.clip(p_ball, 0.20, 0.65):
            target = 'ball'
            wdir = rot @ dbv_dir[loc_i]
        else:
            target = 'torso' if (w_np[loc_i] > 0.6 * v_np[loc_i] or rng.random() < 0.55) else 'pelvis'
            wdir = rot @ dv_dir[loc_i]

        az = math.atan2(float(wdir[1]), float(wdir[0])) + float(rng.uniform(-0.22, 0.22))
        speed = (2.0 + 4.4 * scale) * float(rng.uniform(0.75, 1.05)) * (0.94 if target == 'ball' else 1.0)
        envs.pusher.launch(
            d, int(envs.steps[i]), rng, env_idx = i, target = target, az = az, speed = speed,
            torso_geom = envs.torso_geom, pelvis_geom = envs.pelvis_geom, ball_body = envs.ball_body,
            ball_dof_adr = envs.ball_dof_adr, ball_radius = envs.ball_radius,
            proj_qadrs = envs.proj_qpos_adrs, proj_vadrs = envs.proj_dof_adrs, proj_half_h = envs.proj_half_h,
            eval_mode = False, tag = 'ADV'
        )
        envs.proj_throws[i] += 1
        cooldown[i] = int(rng.integers(55, 110))
        launched[i] = True

    return launched

# world model & critic wrappers (pure physics world model, command-conditioned critic)

class CommandWorldModel(Module):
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
        return pred._replace(state = cat((pred.state, aug_state[..., DIM_STATE:DIM_AUG_STATE]), dim = -1))

class PhysWMTrainer:
    def __init__(self, wm: WorldModel, **kwargs):
        self.world_model = wm
        self.inner = WorldModelTrainer(wm, **kwargs)

    def __call__(self, s0: Tensor, actions: Tensor, next_states: Tensor, **kw):
        return self.inner(s0[..., :DIM_STATE], actions, next_states[..., :DIM_STATE], **kw)

class AugCritic(Critic):
    def __init__(self, **kwargs):
        super().__init__(dim_state = DIM_STATE, dim_goal = DIM_CMD, dim_sim_context = 0, **kwargs)

    def _prepare_input(self, state: Tensor, goal = None, sim_context = None, **kwargs) -> Tensor:
        if state.shape[-1] == DIM_AUG_STATE and not exists(goal):
            state, goal = state[..., :DIM_STATE], state[..., DIM_STATE:DIM_AUG_STATE]
        return super()._prepare_input(state, goal = goal, sim_context = sim_context, **kwargs)

# environment

class AsimovBallEnvs:
    def __init__(
        self,
        model: mujoco.MjModel,
        num_envs = 48,
        horizon = 400,
        seed = 0,
        reset_noise_scale = 0.65,
        cmd_max = CMD_MAX,
        cmd_resample_range = (120, 220),
        fixed_cmd: float | None = None,
        push_scale = 0.,
        eval_push = False,
        clean_env_frac = 0.25,
    ):
        self.model = model
        self.num_envs = num_envs
        self.horizon = horizon
        self.reset_noise_scale = float(reset_noise_scale)
        self.cmd_max = float(cmd_max)
        self.cmd_resample_range = cmd_resample_range
        self.fixed_cmd = fixed_cmd
        self.eval_push = bool(eval_push)
        self.pusher = BallAdversarialPush(scale = push_scale)
        num_clean = 0 if (eval_push or num_envs < 4) else int(round(num_envs * float(np.clip(clean_env_frac, 0., 0.75))))
        self.push_env_mask = np.ones(num_envs, dtype = bool)
        self.push_env_mask[:num_clean] = False

        gid = lambda t, n: mujoco.mj_name2id(model, t, n)
        self.floor_geom = gid(mujoco.mjtObj.mjOBJ_GEOM, 'floor')
        self.ball_body = gid(mujoco.mjtObj.mjOBJ_BODY, 'rolling_ball')
        self.ball_geom = gid(mujoco.mjtObj.mjOBJ_GEOM, 'rolling_ball_geom')
        self.ball_radius = float(model.geom_size[self.ball_geom, 0])
        self.torso_geom = gid(mujoco.mjtObj.mjOBJ_GEOM, 'waist_yaw_link_collision')
        self.pelvis_geom = gid(mujoco.mjtObj.mjOBJ_GEOM, 'pelvis_collision')

        ball_jnt = gid(mujoco.mjtObj.mjOBJ_JOINT, 'ball_freejoint')
        self.ball_qpos_adr = int(model.jnt_qposadr[ball_jnt])
        self.ball_dof_adr = int(model.jnt_dofadr[ball_jnt])

        self.proj_bodies = np.array([gid(mujoco.mjtObj.mjOBJ_BODY, s[0]) for s in PROJ_SPECS], dtype = np.int64)
        self.proj_geoms = np.array([gid(mujoco.mjtObj.mjOBJ_GEOM, f'{s[0]}_geom') for s in PROJ_SPECS], dtype = np.int64)
        proj_jnts = [gid(mujoco.mjtObj.mjOBJ_JOINT, f'{s[0]}_jnt') for s in PROJ_SPECS]
        self.proj_qpos_adrs = np.array([int(model.jnt_qposadr[j]) for j in proj_jnts], dtype = np.int64)
        self.proj_dof_adrs = np.array([int(model.jnt_dofadr[j]) for j in proj_jnts], dtype = np.int64)
        self.proj_half_h = np.array([float(s[2][0]) for s in PROJ_SPECS], dtype = np.float64)
        self.proj_geom_to_slot = {int(g): k for k, g in enumerate(self.proj_geoms)}
        self.humanoid_bodies = frozenset(b for b in range(1, model.nbody) if b != self.ball_body and b not in set(self.proj_bodies.tolist()))

        self.foot_sole_geoms = np.array([gid(mujoco.mjtObj.mjOBJ_GEOM, f'{s}_foot_sole_collision') for s in FEET], dtype = np.int64)
        self.foot_geom_sets = [
            frozenset((int(self.foot_sole_geoms[fi]), *(gid(mujoco.mjtObj.mjOBJ_GEOM, f'{s}_foot{k}_collision') for k in (1, 2, 3, 4))))
            for fi, s in enumerate(FEET)
        ]
        self.all_foot_geoms = self.foot_geom_sets[0] | self.foot_geom_sets[1]
        self.foot_bodies = np.array([model.geom_bodyid[g] for g in self.foot_sole_geoms], dtype = np.int64)
        self.foot_sites = np.array([gid(mujoco.mjtObj.mjOBJ_SITE, f'{s}_foot') for s in FEET], dtype = np.int64)

        self.joint_names = tuple(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i + 1) for i in range(NUM_JOINTS))
        self.joint_lo = model.jnt_range[1 : 1 + NUM_JOINTS, 0].copy()
        self.joint_hi = model.jnt_range[1 : 1 + NUM_JOINTS, 1].copy()

        # CoM-centered, zero-penetration home pose perched over sphere apex

        d0 = mujoco.MjData(model)
        mujoco.mj_resetData(model, d0)
        d0.qpos[self.ball_qpos_adr : self.ball_qpos_adr + 7] = [0., 0., self.ball_radius, 1., 0., 0., 0.]
        for k in range(NUM_PROJ):
            q = int(self.proj_qpos_adrs[k])
            d0.qpos[q : q + 7] = [PROJ_PARK_XY + 4. * k, PROJ_PARK_XY, float(self.proj_half_h[k]) + 1e-3, 1., 0., 0., 0.]
        d0.qpos[2] = 2. * self.ball_radius + 0.65
        for i, name in enumerate(self.joint_names):
            d0.qpos[7 + i] = d0.ctrl[i] = STAND_POSE.get(name, 0.)

        mujoco.mj_forward(model, d0)
        for _ in range(10):
            d0.qpos[:2] -= d0.subtree_com[PELVIS_BODY, :2]
            mujoco.mj_forward(model, d0)
            min_d = min(mujoco.mj_geomDistance(model, d0, g, self.ball_geom, 5., None) for g in self.all_foot_geoms)
            d0.qpos[2] -= (min_d - 0.0005)
            mujoco.mj_forward(model, d0)

        self.home_qpos, self.home_ctrl = d0.qpos.copy(), d0.ctrl.copy()

        self.datas = [mujoco.MjData(model) for _ in range(num_envs)]
        self.rngs = [np.random.default_rng(seed + i) for i in range(num_envs)]
        self.steps = np.zeros(num_envs, dtype = np.int64)
        self.next_cmd_step = np.full(num_envs, horizon + 1, dtype = np.int64)
        self.cmds = np.zeros((num_envs, DIM_CMD), dtype = np.float32)
        self.states = np.zeros((num_envs, DIM_STATE), dtype = np.float32)
        self.contacts = np.zeros((num_envs, NUM_FEET), dtype = np.float32)
        self.last_push_labels = [''] * num_envs
        self.last_launch_labels = [''] * num_envs
        self.proj_throws = np.zeros(num_envs, dtype = np.int64)
        self.proj_hits_humanoid = np.zeros(num_envs, dtype = np.int64)
        self.proj_hits_ball = np.zeros(num_envs, dtype = np.int64)
        self._vel_bufs = [np.zeros(6, dtype = np.float64) for _ in range(num_envs)]
        self._pool = ThreadPoolExecutor(max_workers = min(8, num_envs)) if num_envs >= 8 else None
        self.reset_all()

    def close(self):
        if exists(self._pool):
            self._pool.shutdown(wait = False)
            self._pool = None

    def _sample_cmd(self, rng: np.random.Generator) -> float:
        if exists(self.fixed_cmd):
            return float(self.fixed_cmd)
        if self.cmd_max <= 1e-4:
            return 0.
        u = rng.random()
        if u < 0.25:
            return 0.
        mag = float(rng.uniform(min(0.08, 0.35 * self.cmd_max), self.cmd_max))
        return mag if u < 0.625 else -mag

    def _scan_contacts(self, d: mujoco.MjData) -> tuple[np.ndarray, bool, list[tuple[int, str]]]:
        c, bad, proj_hits = np.zeros(NUM_FEET, dtype = np.float32), False, []
        ncon = d.ncon
        if ncon == 0:
            return c, bad, proj_hits
        fg, bg, s0, s1, all_f = self.floor_geom, self.ball_geom, self.foot_geom_sets[0], self.foot_geom_sets[1], self.all_foot_geoms
        p2s, hum_b, bodyid = self.proj_geom_to_slot, self.humanoid_bodies, self.model.geom_bodyid
        geoms = d.contact.geom[:ncon]

        for ci in range(ncon):
            g1, g2 = int(geoms[ci, 0]), int(geoms[ci, 1])
            sp1, sp2 = p2s.get(g1), p2s.get(g2)
            if exists(sp1) or exists(sp2):
                slot = sp1 if exists(sp1) else sp2
                other = g2 if exists(sp1) else g1
                if other == bg:
                    proj_hits.append((slot, 'ball'))
                elif other != fg and int(bodyid[other]) in hum_b:
                    proj_hits.append((slot, 'humanoid'))
                continue
            if g1 == fg or g2 == fg:
                if (g2 if g1 == fg else g1) != bg:
                    bad = True
            elif g1 == bg or g2 == bg:
                other = g2 if g1 == bg else g1
                if other in s0:
                    c[0] = 1.
                elif other in s1:
                    c[1] = 1.
                elif other not in all_f:
                    bad = True
        return c, bad, proj_hits

    def _extract_state(self, d: mujoco.MjData, vel_buf: np.ndarray) -> tuple[np.ndarray, float, float, float]:
        mujoco.mj_subtreeVel(self.model, d)
        g = -d.xmat[PELVIS_BODY].reshape(3, 3)[2]
        upright = float(-g[2])

        pelvis_pos, ball_pos = d.xpos[PELVIS_BODY], d.xpos[self.ball_body]
        pelvis_h = float(pelvis_pos[2] - 2. * self.ball_radius)

        mujoco.mj_objectVelocity(self.model, d, mujoco.mjtObj.mjOBJ_BODY, PELVIS_BODY, vel_buf, 1)
        ang_local = vel_buf[:3].copy()
        com_lin_w = d.subtree_linvel[PELVIS_BODY]

        mujoco.mj_objectVelocity(self.model, d, mujoco.mjtObj.mjOBJ_BODY, self.ball_body, vel_buf, 0)
        ball_ang_w, ball_lin_w = vel_buf[:3].copy(), vel_buf[3:6].copy()

        yaw = yaw_from_quat(d.qpos[3:7])
        cy, sy = math.cos(yaw), math.sin(yaw)
        rot_h = lambda x, y: (cy * x + sy * y, -sy * x + cy * y)

        st = np.empty(DIM_STATE, dtype = np.float32)
        st[0:3], st[3:6] = g, ang_local
        st[6:31] = d.qpos[7 : 7 + NUM_JOINTS] - self.home_qpos[7 : 7 + NUM_JOINTS]
        st[31:56] = d.qvel[6 : 6 + NUM_JOINTS]

        st[56], st[57] = rot_h(com_lin_w[0], com_lin_w[1])
        st[58], st[59] = com_lin_w[2], pelvis_h

        com_hx, com_hy = rot_h(d.subtree_com[PELVIS_BODY, 0] - ball_pos[0], d.subtree_com[PELVIS_BODY, 1] - ball_pos[1])
        st[60], st[61] = com_hx, com_hy
        st[62], st[63] = rot_h(pelvis_pos[0] - ball_pos[0], pelvis_pos[1] - ball_pos[1])
        st[64] = pelvis_h

        for fi in range(NUM_FEET):
            rx, ry, rz = d.site_xpos[int(self.foot_sites[fi])] - ball_pos
            r_norm = max(1e-6, math.sqrt(rx * rx + ry * ry + rz * rz))
            st[65 + fi] = max(-0.01, r_norm - self.ball_radius - 0.009)
            st[67 + 2 * fi], st[68 + 2 * fi] = rot_h(rx, ry)

            fm = d.xmat[int(self.foot_bodies[fi])]
            align = (fm[2] * rx + fm[5] * ry + fm[8] * rz) / r_norm
            st[71 + fi] = min(1., max(0., align))

            mujoco.mj_objectVelocity(self.model, d, mujoco.mjtObj.mjOBJ_SITE, int(self.foot_sites[fi]), vel_buf, 0)
            vx_s = vel_buf[3] - (ball_lin_w[0] + ball_ang_w[1] * rz - ball_ang_w[2] * ry)
            vy_s = vel_buf[4] - (ball_lin_w[1] + ball_ang_w[2] * rx - ball_ang_w[0] * rz)
            st[73 + 2 * fi], st[74 + 2 * fi] = rot_h(vx_s, vy_s)

        st[77], st[78] = rot_h(ball_lin_w[0], ball_lin_w[1])
        st[79] = ball_lin_w[2]
        st[80], st[81] = rot_h(ball_ang_w[0], ball_ang_w[1])
        st[82] = ball_ang_w[2]
        return st, upright, pelvis_h, math.hypot(com_hx, com_hy)

    def reset_one(self, i: int, *, clean = False, cmd: float | None = None, init_ball_vx: float = 0.):
        d, rng = self.datas[i], self.rngs[i]
        mujoco.mj_resetData(self.model, d)
        d.qpos[:], d.qvel[:] = self.home_qpos, 0.
        s = 0. if clean else self.reset_noise_scale
        self.cmds[i, 0] = float(cmd) if exists(cmd) else self._sample_cmd(rng)

        if s > 0.:
            d.qpos[0] += s * rng.uniform(-0.025, 0.025)
            d.qpos[1] += s * rng.uniform(-0.018, 0.018)
            d.qpos[2] += s * rng.uniform(0., 0.008)
            d.qpos[7 : 7 + NUM_JOINTS] = np.clip(d.qpos[7 : 7 + NUM_JOINTS] + s * rng.uniform(-0.04, 0.04, NUM_JOINTS), self.joint_lo, self.joint_hi)
            d.qvel[0:6] = s * rng.uniform(-0.07, 0.07, 6)
            d.qvel[6 : 6 + NUM_JOINTS] = s * rng.uniform(-0.08, 0.08, NUM_JOINTS)

            if rng.random() < 0.35:
                v0 = float(rng.uniform(-max(0.14, self.cmd_max), max(0.14, self.cmd_max)))
                d.qvel[0] += v0
                d.qvel[self.ball_dof_adr], d.qvel[self.ball_dof_adr + 4] = v0, v0 / self.ball_radius
        elif init_ball_vx != 0.:
            d.qvel[0] = d.qvel[self.ball_dof_adr] = init_ball_vx
            d.qvel[self.ball_dof_adr + 4] = init_ball_vx / self.ball_radius

        d.ctrl[:] = self.home_ctrl
        self.pusher.reset(
            d, rng, env_idx = i,
            proj_qadrs = self.proj_qpos_adrs, proj_vadrs = self.proj_dof_adrs, proj_half_h = self.proj_half_h,
            eval_mode = self.eval_push
        )
        self.last_push_labels[i] = ''
        self.last_launch_labels[i] = ''
        self.proj_throws[i] = 0
        self.proj_hits_humanoid[i] = 0
        self.proj_hits_ball[i] = 0
        mujoco.mj_forward(self.model, d)

        self.steps[i] = 0
        self.next_cmd_step[i] = (
            int(rng.integers(self.cmd_resample_range[0], self.cmd_resample_range[1] + 1))
            if (not exists(self.fixed_cmd) and not clean and exists(self.cmd_resample_range))
            else self.horizon + 1
        )
        self.states[i], _, _, _ = self._extract_state(d, self._vel_bufs[i])
        self.contacts[i], _, _ = self._scan_contacts(d)

    def reset_all(self, *, clean = False, cmd: float | None = None, init_ball_vx: float = 0.):
        for i in range(self.num_envs):
            self.reset_one(i, clean = clean, cmd = cmd, init_ball_vx = init_ball_vx)

    def set_cmds(self, cmds: np.ndarray | float):
        self.cmds[:, 0] = cmds

    def _step_one(self, i, act_i, next_states, next_contacts, next_cmds, terms, truncs, pushed, auto_reset):
        d = self.datas[i]
        if self.push_env_mask[i]:
            launched, launch_lbl = self.pusher.step(
                d, int(self.steps[i]), self.rngs[i], env_idx = i,
                torso_geom = self.torso_geom, pelvis_geom = self.pelvis_geom,
                ball_body = self.ball_body, ball_dof_adr = self.ball_dof_adr,
                ball_radius = self.ball_radius, foot_sites = self.foot_sites,
                proj_qadrs = self.proj_qpos_adrs, proj_vadrs = self.proj_dof_adrs, proj_half_h = self.proj_half_h,
                eval_mode = self.eval_push
            )
        else:
            launched, launch_lbl = False, ''
        if launched:
            self.proj_throws[i] += 1
        self.last_launch_labels[i] = launch_lbl
        self.last_push_labels[i] = ''

        d.ctrl[:] = np.clip(self.home_ctrl + ACTION_SCALE * act_i, self.joint_lo, self.joint_hi)

        ct = np.zeros(NUM_FEET, dtype = np.float32)
        bad_contact = False
        step_hits: list[tuple[int, str]] = []
        if self.pusher.has_nearby_active(d, i, self.ball_body, self.proj_qpos_adrs):
            for _ in range(N_SUBSTEPS):
                mujoco.mj_step(self.model, d, nstep = 1)
                sub_c, sub_bad, sub_hits = self._scan_contacts(d)
                ct = np.maximum(ct, sub_c)
                bad_contact = bad_contact or sub_bad
                if sub_hits:
                    step_hits.extend(sub_hits)
        else:
            mujoco.mj_step(self.model, d, nstep = N_SUBSTEPS)
            ct, bad_contact, step_hits = self._scan_contacts(d)

        self.steps[i] += 1

        if step_hits:
            pushed[i] = True
            seen_pairs = set()
            for slot, target_hit in step_hits:
                if (slot, target_hit) in seen_pairs:
                    continue
                seen_pairs.add((slot, target_hit))
                is_first, hit_lbl = self.pusher.record_hit(i, slot, target_hit, int(self.steps[i]))
                if hit_lbl:
                    self.last_push_labels[i] = hit_lbl
                if is_first:
                    if target_hit == 'ball':
                        self.proj_hits_ball[i] += 1
                    else:
                        self.proj_hits_humanoid[i] += 1

        if not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()):
            next_states[i], next_contacts[i], terms[i] = self.states[i], 0., True
        else:
            st, upright, pelvis_h, com_dist = self._extract_state(d, self._vel_bufs[i])
            next_states[i], next_contacts[i] = st, ct
            terms[i] = (upright < 0.55) or (pelvis_h < 0.34) or (com_dist > 0.32) or bad_contact
            truncs[i] = (self.steps[i] >= self.horizon) and not terms[i]

            if not (terms[i] or truncs[i]) and self.steps[i] >= self.next_cmd_step[i]:
                next_cmds[i, 0] = self._sample_cmd(self.rngs[i])
                self.next_cmd_step[i] = self.steps[i] + int(self.rngs[i].integers(self.cmd_resample_range[0], self.cmd_resample_range[1] + 1))

        if auto_reset and (terms[i] or truncs[i]):
            self.reset_one(i)
        else:
            self.states[i], self.contacts[i], self.cmds[i] = next_states[i], next_contacts[i], next_cmds[i]

    def step(self, actions: np.ndarray, *, auto_reset = True):
        a = np.clip(np.asarray(actions, dtype = np.float64), -1., 1.)
        ns, nc, ncmd = np.empty_like(self.states), np.empty_like(self.contacts), self.cmds.copy()
        terms, truncs, pushed = (np.zeros(self.num_envs, dtype = bool) for _ in range(3))

        if exists(self._pool):
            for f in [self._pool.submit(self._step_one, i, a[i], ns, nc, ncmd, terms, truncs, pushed, auto_reset) for i in range(self.num_envs)]:
                f.result()
        else:
            for i in range(self.num_envs):
                self._step_one(i, a[i], ns, nc, ncmd, terms, truncs, pushed, auto_reset)

        return ns, nc, ncmd, terms, truncs, pushed

# reward & differentiable termination

def asimov_ball_termination(next_states: Tensor, references = None) -> Tensor:
    upright = -next_states[..., 2]
    pelvis_h = next_states[..., 59]
    com_r = next_states[..., 60:62].square().sum(dim = -1).clamp_min(1e-8).sqrt()

    p_tilt = torch.sigmoid((0.66 - upright) * 16.)
    p_low = torch.sigmoid((0.40 - pelvis_h) * 28.)
    p_off = torch.sigmoid((com_r - 0.28) * 22.)
    return (1. - (1. - p_tilt) * (1. - p_low) * (1. - p_off)).clamp(0., 1.)

class AsimovBallReward(Module):
    def __init__(self, ball_radius: float = BALL_RADIUS):
        super().__init__()
        self.ball_radius = float(ball_radius)
        for name, idx in (('leg', LEG_IDX), ('torso', TORSO_IDX), ('arm', ARM_IDX)):
            self.register_buffer(f'{name}_idx', as_tensor(idx, dtype = torch.long))
            self.register_buffer(f'{name}_stds', as_tensor(POSE_STDS[list(idx)], dtype = torch.float32))

    def forward(self, next_states: Tensor, references = None, *, actions = None, past_actions = None, **_) -> Tensor:
        ang, q_rel, dq = next_states[..., 3:6], next_states[..., 6:31], next_states[..., 31:56]
        com_vx, com_vy, com_vz, pelvis_h = next_states[..., 56], next_states[..., 57], next_states[..., 58], next_states[..., 59]
        com_xy, foot_dist = next_states[..., 60:62], next_states[..., 65:67]
        foot_xy = rearrange(next_states[..., 67:71], '... (f xy) -> ... f xy', f = NUM_FEET)
        foot_align = next_states[..., 71:73].clamp(0., 1.)
        foot_slip = rearrange(next_states[..., 73:77], '... (f xy) -> ... f xy', f = NUM_FEET)
        bvx, bvy, bwy, bwz = next_states[..., 77], next_states[..., 78], next_states[..., 81], next_states[..., 82]
        cmd_vx = next_states[..., DIM_STATE]

        upright = (-next_states[..., 2]).clamp(-1., 1.)
        com_r = com_xy.square().sum(dim = -1).clamp_min(1e-8).sqrt()
        on_ball = torch.sigmoid((upright - 0.85) * 16.) * torch.sigmoid((pelvis_h - 0.48) * 28.) * torch.sigmoid((0.22 - com_r) * 22.)

        r_balance = (
            2.6 * on_ball
            + 2.0 * on_ball * torch.exp(-(com_xy[..., 0].square() + 1.5 * com_xy[..., 1].square()) / 0.015)
            + 1.0 * on_ball * torch.exp(-((com_vx - bvx).square() + (com_vy - bvy).square()) / 0.16)
            - 2.0 * (1. - upright).square()
            - 6.0 * F.relu(0.55 - pelvis_h).square()
            - 4.0 * F.relu(pelvis_h - 0.67).square()
            - 2.5 * asimov_ball_termination(next_states)
        )

        # multi-scale worst-of-(ball_vx, whole-body CoM_vx) velocity tracking (blocks kick-recoil & lean cheats)

        err_b_sq = (bvx - cmd_vx).square()
        err_worst_sq = torch.maximum(err_b_sq, (com_vx - cmd_vx).square())
        err_w_sq = (bwy * self.ball_radius - cmd_vx).square()
        r_vel = on_ball * (
            4.5 * torch.exp(-err_worst_sq / 0.05)
            + 3.0 * torch.exp(-err_worst_sq / 0.25)
            + 2.2 * torch.exp(-err_b_sq / 0.08)
            + 1.5 * torch.exp(-err_w_sq / 0.08)
            - 3.0 * err_worst_sq.clamp(max = 2.)
        )

        pose_pen = lambda idx, stds: reduce((q_rel.index_select(-1, idx) / stds).square(), '... d -> ...', 'mean').clamp(max = 16.)
        r_stab = (
            - 2.2 * bvy.square().clamp(max = 4.)
            - 1.2 * com_vy.square().clamp(max = 4.)
            - 0.4 * com_vz.square().clamp(max = 4.)
            - 4.5 * ang[..., 2].square().clamp(max = 16.)
            - 0.08 * (ang[..., 0].square() + ang[..., 1].square()).clamp(max = 16.)
            - 0.50 * bwz.square().clamp(max = 16.)
            - 0.10 * pose_pen(self.leg_idx, self.leg_stds)
            - 0.35 * pose_pen(self.torso_idx, self.torso_stds)
            - 0.08 * pose_pen(self.arm_idx, self.arm_stds)
        )

        clear = (foot_dist / CLEAR_HEIGHT).clamp(0., 1.)
        stance_slip = einsum(1. - clear, einsum(foot_slip, foot_slip, '... f xy, ... f xy -> ... f').clamp(max = 4.), '... f, ... f -> ...')
        foot_tilt = reduce((1. - foot_align) * (1. - 0.5 * clear), '... f -> ...', 'sum')
        foot_off_crest = (foot_xy[..., 0].square() + F.relu(foot_xy[..., 1].abs() - 0.095).square()).clamp(max = 0.16)
        step_need = (torch.maximum(cmd_vx.abs(), bvx.abs()) / 0.12).clamp(0., 1.)
        r_step = on_ball * step_need * 3.0 * reduce(clear * (1. - clear.flip(-1)), '... f -> ...', 'sum')

        r_feet = r_step - 3.2 * clear[..., 0] * clear[..., 1] - 1.2 * foot_tilt - 1.1 * stance_slip - 2.0 * reduce(foot_off_crest, '... f -> ...', 'sum')

        # minimal-action economy

        r_smooth = -0.018 * reduce(dq.square(), '... d -> ...', 'mean').clamp(max = 100.)
        if exists(actions):
            has_prev = exists(past_actions) and past_actions.shape[1] >= 2
            a_seq = cat((past_actions[:, -2:] if has_prev else repeat(actions[:, :1], 'b 1 d -> b 2 d'), actions), dim = 1)
            da = a_seq[:, 2:] - a_seq[:, 1:-1]
            d2a = a_seq[:, 2:] - 2. * a_seq[:, 1:-1] + a_seq[:, :-2]
            r_smooth = r_smooth - 1.80 * reduce(da.square(), '... d -> ...', 'mean') - 0.65 * reduce(d2a.square(), '... d -> ...', 'mean') - 0.20 * reduce(actions.square(), '... d -> ...', 'mean')

        return (r_balance + r_vel + r_stab + r_feet + r_smooth) * 0.25

# actor

class AsimovBallActor(Module):
    def __init__(self, action_window = 1, dim_hidden = 384, depth = 3):
        super().__init__()
        self.dim_action, self.dim_hidden = NUM_JOINTS, dim_hidden
        self.action_history = HistoryWindow(action_window, NUM_JOINTS, lag = 1, pad_mode = 'zero')
        self.dim_in = DIM_AUG_STATE + action_window * NUM_JOINTS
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
        return self.net.layers[-1](self.latent(x))

class AsimovBallDeployPolicy:
    def __init__(self, actor: AsimovBallActor, obs_normalizer, batch_size: int, device: torch.device):
        self.actor, self.obs_normalizer = actor, obs_normalizer
        self.action_cache = actor.action_history.init_cache(batch_size, device = device)

    def __call__(self, state: Tensor, cmd: Tensor) -> Tensor:
        obs = cat((state, cmd), dim = -1)
        obs = self.obs_normalizer.normalize(obs) if exists(self.obs_normalizer) else obs
        past_act = self.actor.action_history.read(self.action_cache)
        action = self.actor(safe_cat((obs, rearrange(past_act, 'b w d -> b (w d)')), dim = -1)).clamp(-1., 1.)
        self.action_cache = self.actor.action_history.push(action, self.action_cache)
        return action

    def reset(self, done: Tensor):
        self.action_cache = self.actor.action_history.reset(self.action_cache, done)

# evaluation & rendering

@torch.no_grad()
def evaluate_cmd_mode(
    model: mujoco.MjModel,
    actor: AsimovBallActor,
    obs_normalizer,
    device: torch.device,
    *,
    cmd_vx: float,
    reward_fn: AsimovBallReward | None = None,
    num_episodes = 4,
    horizon = 350,
    seed = 91_000,
    push_scale = 0.,
    init_ball_vx = 0.,
) -> dict:
    envs = AsimovBallEnvs(
        model, num_envs = num_episodes, horizon = horizon, seed = seed,
        reset_noise_scale = 0., fixed_cmd = cmd_vx, push_scale = push_scale, eval_push = push_scale > 0.
    )
    envs.reset_all(clean = True, cmd = cmd_vx, init_ball_vx = init_ball_vx)
    policy = AsimovBallDeployPolicy(actor, obs_normalizer, num_episodes, device)

    alive = np.ones(num_episodes, dtype = bool)
    surv, ball_x_end = np.zeros(num_episodes, dtype = np.int64), np.zeros(num_episodes)
    ep_throws = np.zeros(num_episodes, dtype = np.int64)
    ep_hum_hits = np.zeros(num_episodes, dtype = np.int64)
    ep_ball_hits = np.zeros(num_episodes, dtype = np.int64)
    strikes, air_run = np.zeros((num_episodes, NUM_FEET), dtype = np.int64), np.zeros((num_episodes, NUM_FEET), dtype = np.int64)
    prev_c, peak_clr = envs.contacts > 0.5, np.zeros((num_episodes, NUM_FEET))
    bvx_err, bvx_vals, com_errs, aligns, slips, clear_mm, da_sq = [], [], [], [], [], [], []
    eval_aug, eval_act, eval_alive, prev_act = [], [], [], None

    with temp_eval(actor):
        for step in range(horizon):
            if not alive.any():
                break

            step_alive = alive.copy()
            actions = policy(as_tensor(envs.states, device = device), as_tensor(envs.cmds, device = device)).cpu().numpy()
            if exists(prev_act):
                da_sq.append(float(np.mean((actions[alive] - prev_act[alive]) ** 2)))
            prev_act = actions.copy()

            next_st, next_c, next_cmd, term, trunc, _ = envs.step(actions, auto_reset = False)
            eval_aug.append(np.concatenate([next_st, next_cmd], axis = -1))
            eval_act.append(actions.copy())
            eval_alive.append(step_alive)

            for i in np.flatnonzero(alive):
                c = next_c[i] > 0.5
                for fi in range(NUM_FEET):
                    if not c[fi]:
                        air_run[i, fi] += 1
                        peak_clr[i, fi] = max(peak_clr[i, fi], float(next_st[i, 65 + fi]))
                    elif air_run[i, fi] > 0:
                        clear_mm.append(peak_clr[i, fi] * 1000.)
                        air_run[i, fi], peak_clr[i, fi] = 0, 0.
                strikes[i] += (~prev_c[i]) & c
                prev_c[i] = c

                if step >= 50:
                    bvx_vals.append(float(next_st[i, 77]))
                    bvx_err.append(abs(float(next_st[i, 77]) - cmd_vx))

                com_errs.append(float(np.linalg.norm(next_st[i, 60:62])) * 100.)
                aligns.append(float(next_st[i, 71:73].mean()))
                slips.append(float(np.linalg.norm(next_st[i, 73:77].reshape(2, 2), axis = -1).mean()))
                ep_throws[i] = envs.proj_throws[i]
                ep_hum_hits[i] = envs.proj_hits_humanoid[i]
                ep_ball_hits[i] = envs.proj_hits_ball[i]
                if not term[i]:
                    ball_x_end[i] = float(envs.datas[i].qpos[envs.ball_qpos_adr])
                surv[i] += 1
                if term[i] or trunc[i]:
                    alive[i] = False

    envs.close()
    ev_return = 0.
    if exists(reward_fn) and eval_aug:
        aug_t = as_tensor(np.stack(eval_aug, axis = 1), dtype = torch.float32, device = device)
        act_t = as_tensor(np.stack(eval_act, axis = 1), dtype = torch.float32, device = device)
        alive_t = as_tensor(np.stack(eval_alive, axis = 1), dtype = torch.float32, device = device)
        ev_return = reduce(reward_fn(aug_t, actions = act_t) * alive_t, 'b t -> b', 'sum').mean().item()

    return dict(
        ret = ev_return,
        surv = float(surv.mean() / horizon),
        ball_x = float(ball_x_end.mean()),
        bvx = float(np.mean(bvx_vals)) if bvx_vals else 0.,
        bvx_mae = float(np.mean(bvx_err)) if bvx_err else abs(cmd_vx),
        com_cm = float(np.mean(com_errs)) if com_errs else 99.,
        align = float(np.mean(aligns)) if aligns else 0.,
        slip = float(np.mean(slips)) if slips else 0.,
        steps = float(strikes.sum(axis = 1).mean()),
        clear_mm = float(np.mean(clear_mm)) if clear_mm else 0.,
        da_rms = float(math.sqrt(np.mean(da_sq))) if da_sq else 0.,
        proj_throws = float(ep_throws.mean()),
        proj_hits_humanoid = float(ep_hum_hits.mean()),
        proj_hits_ball = float(ep_ball_hits.mean()),
    )

@torch.no_grad()
def evaluate_circus_routine(
    model: mujoco.MjModel,
    actor: AsimovBallActor,
    obs_normalizer,
    device: torch.device,
    *,
    schedule = CIRCUS_SCHEDULE,
    push_scale = 0.,
    render_path: Path | None = None,
    filmstrip_path: Path | None = None,
) -> dict:
    cmd_seq, label_seq = [], []
    for dur, cval, lbl in schedule:
        n = int(round(dur * CONTROL_HZ))
        cmd_seq.extend([cval] * n)
        label_seq.extend([lbl] * n)
    total_steps = len(cmd_seq)

    envs = AsimovBallEnvs(
        model, num_envs = 1, horizon = total_steps + 10, seed = 77_000,
        reset_noise_scale = 0., fixed_cmd = 0., push_scale = push_scale, eval_push = push_scale > 0.
    )
    envs.reset_all(clean = True, cmd = cmd_seq[0])
    policy = AsimovBallDeployPolicy(actor, obs_normalizer, 1, device)

    renderer = mujoco.Renderer(model, height = 480, width = 640) if exists(render_path) else None
    cam = mujoco.MjvCamera() if exists(render_path) else None
    if exists(cam):
        cam.type, cam.distance, cam.azimuth, cam.elevation = mujoco.mjtCamera.mjCAMERA_FREE, 3.35, 118, -11
        cam.lookat[:] = [0., 0., 0.98]

    frames, vel_errs, ball_xs = [], [], []
    surv_steps = push_ttl = launch_ttl = 0
    max_x = min_x = fwd_peak_x = heading_dist = 0.
    push_banner = launch_banner = ''

    with temp_eval(actor):
        for t in range(total_steps):
            cmd_t, lbl_t = cmd_seq[t], label_seq[t]
            envs.set_cmds(cmd_t)
            actions = policy(as_tensor(envs.states, device = device), as_tensor(envs.cmds, device = device)).cpu().numpy()
            next_st, _, _, term, _, pushed = envs.step(actions, auto_reset = False)

            bx = float(envs.datas[0].qpos[envs.ball_qpos_adr])
            by = float(envs.datas[0].qpos[envs.ball_qpos_adr + 1])
            bvx = float(next_st[0, 77])
            com_cm = float(np.linalg.norm(next_st[0, 60:62])) * 100.
            heading_dist += bvx * STEP_DT

            if envs.last_launch_labels[0]:
                launch_banner, launch_ttl = envs.last_launch_labels[0], 18
            elif launch_ttl > 0:
                launch_ttl -= 1

            if pushed[0] and envs.last_push_labels[0]:
                push_banner, push_ttl = envs.last_push_labels[0], 20
                launch_ttl = 0
            elif push_ttl > 0:
                push_ttl -= 1

            ball_xs.append(bx)
            vel_errs.append(abs(bvx - cmd_t))
            max_x, min_x = max(max_x, bx), min(min_x, bx)
            if lbl_t == 'ROLL FORWARD':
                fwd_peak_x = max(fwd_peak_x, bx)

            if exists(renderer):
                cam.lookat[0] = 0.85 * cam.lookat[0] + 0.15 * bx if t > 0 else bx
                cam.lookat[1] = 0.85 * cam.lookat[1] + 0.15 * by if t > 0 else by
                renderer.update_scene(envs.datas[0], camera = cam)
                img = Image.fromarray(renderer.render().copy())
                draw = ImageDraw.Draw(img)

                arrow = '>>>' if cmd_t > 0.05 else ('<<<' if cmd_t < -0.05 else '===')
                col = (120, 245, 175) if abs(cmd_t) < 0.05 else ((255, 215, 95) if cmd_t > 0 else (130, 205, 255))
                draw.rectangle([12, 12, 628, 42], fill = (15, 20, 28))
                draw.text((20, 20), f'{arrow} {lbl_t:14s} | cmd {cmd_t:+.2f} m/s | v {bvx:+.2f} m/s | dist {heading_dist:+.2f}m | CoM {com_cm:4.1f}cm', fill = col)

                if push_ttl > 0:
                    draw.rectangle([12, 46, 305, 72], fill = (180, 32, 32))
                    draw.text((20, 52), f'! {push_banner}', fill = (255, 250, 240))
                elif launch_ttl > 0:
                    draw.rectangle([12, 46, 305, 72], fill = (165, 105, 20))
                    draw.text((20, 52), f'>> {launch_banner}', fill = (255, 250, 240))
                frames.append(np.asarray(img))

            surv_steps += 1
            if term[0]:
                break

    rt_throws = int(envs.proj_throws[0])
    rt_hum_hits = int(envs.proj_hits_humanoid[0])
    rt_ball_hits = int(envs.proj_hits_ball[0])
    envs.close()
    if exists(renderer):
        renderer.close()
        if frames:
            render_path.parent.mkdir(parents = True, exist_ok = True)
            imageio.mimsave(render_path, frames, fps = CONTROL_HZ)
            webp = [Image.fromarray(f).resize((480, 360), Image.LANCZOS) for f in frames[::2]]
            webp[0].save(render_path.with_suffix('.webp'), save_all = True, append_images = webp[1:], duration = int(2000 / CONTROL_HZ), loop = 0, quality = 70, method = 4)

            if exists(filmstrip_path) and len(frames) >= 8:
                idxs = np.linspace(0, len(frames) - 1, 8, dtype = int)
                fig, axes = plt.subplots(2, 4, figsize = (16, 7.6), dpi = 130)
                for ax, idx in zip(axes.flat, idxs):
                    ax.imshow(frames[idx])
                    ax.set_title(f't = {idx * STEP_DT:.1f}s ({label_seq[idx]})', fontsize = 9.5, pad = 5)
                    ax.axis('off')
                suf = ' + Thrown Spheres & Cubes' if push_scale > 0. else ''
                fig.suptitle(f'SuperMimic Asimov-1 — Rolling Sphere Routine{suf}', fontsize = 13, fontweight = 'bold', y = 0.98)
                fig.tight_layout(rect = (0., 0., 1., 0.94), h_pad = 1.8)
                fig.savefig(filmstrip_path, bbox_inches = 'tight')
                plt.close(fig)

    return dict(
        routine_surv = float(surv_steps / total_steps),
        routine_mae = float(np.mean(vel_errs)) if vel_errs else 1.,
        routine_fwd_peak_x = float(fwd_peak_x),
        routine_bwd_travel = float(fwd_peak_x - ball_xs[-1]) if ball_xs else 0.,
        routine_end_x = float(ball_xs[-1]) if ball_xs else 0.,
        routine_span_x = float(max_x - min_x),
        routine_heading_dist = float(heading_dist),
        routine_throws = rt_throws,
        routine_hits_humanoid = rt_hum_hits,
        routine_hits_ball = rt_ball_hits,
    )

@torch.no_grad()
def evaluate_asimov_ball(
    model: mujoco.MjModel,
    actor: AsimovBallActor,
    obs_normalizer,
    device: torch.device,
    *,
    reward_fn: AsimovBallReward | None = None,
    eval_speed = EVAL_SPEED,
    num_episodes = 4,
    horizon = 350,
    eval_push_scale = 0.85,
    render_path: Path | None = None,
    filmstrip_path: Path | None = None,
) -> dict:
    kw = dict(num_episodes = num_episodes, horizon = horizon)
    still = evaluate_cmd_mode(model, actor, obs_normalizer, device, cmd_vx = 0., reward_fn = reward_fn, seed = 91_000, **kw)
    fwd = evaluate_cmd_mode(model, actor, obs_normalizer, device, cmd_vx = eval_speed, reward_fn = reward_fn, seed = 92_000, **kw)
    bwd = evaluate_cmd_mode(model, actor, obs_normalizer, device, cmd_vx = -eval_speed, reward_fn = reward_fn, seed = 93_000, **kw)
    p_st = evaluate_cmd_mode(model, actor, obs_normalizer, device, cmd_vx = 0., seed = 96_000, push_scale = eval_push_scale, **kw)
    p_fw = evaluate_cmd_mode(model, actor, obs_normalizer, device, cmd_vx = eval_speed, seed = 97_000, push_scale = eval_push_scale, **kw)
    routine = evaluate_circus_routine(model, actor, obs_normalizer, device, render_path = render_path, filmstrip_path = filmstrip_path)

    return dict(
        ev_return = float((still['ret'] + fwd['ret'] + bwd['ret']) / 3.),
        ev_survival = float((still['surv'] + fwd['surv'] + bwd['surv']) / 3.),
        ev_push_surv = float(0.5 * (p_st['surv'] + p_fw['surv'])),
        ev_push_throws = float(0.5 * (p_st['proj_throws'] + p_fw['proj_throws'])),
        ev_push_hum_hits = float(0.5 * (p_st['proj_hits_humanoid'] + p_fw['proj_hits_humanoid'])),
        ev_push_ball_hits = float(0.5 * (p_st['proj_hits_ball'] + p_fw['proj_hits_ball'])),
        ev_still_surv = still['surv'], ev_still_x = still['ball_x'],
        ev_fwd_surv = fwd['surv'], ev_fwd_x = fwd['ball_x'], ev_fwd_bvx = fwd['bvx'], ev_fwd_steps = fwd['steps'],
        ev_bwd_surv = bwd['surv'], ev_bwd_x = bwd['ball_x'], ev_bwd_bvx = bwd['bvx'], ev_bwd_steps = bwd['steps'],
        ev_vel_mae = float((still['bvx_mae'] + fwd['bvx_mae'] + bwd['bvx_mae']) / 3.),
        ev_com_cm = float((still['com_cm'] + fwd['com_cm'] + bwd['com_cm']) / 3.),
        ev_align = float((still['align'] + fwd['align'] + bwd['align']) / 3.),
        ev_clear_mm = float(0.5 * (fwd['clear_mm'] + bwd['clear_mm'])),
        ev_da_rms = float((still['da_rms'] + fwd['da_rms'] + bwd['da_rms']) / 3.),
        **routine,
    )

def save_convergence_plot(history: list[dict], out_path: Path, target_surv = 0.92):
    if len(history) < 2:
        return

    xs = [h['env_steps'] / 1000. for h in history]
    fig, axes = plt.subplots(2, 3, figsize = (14., 7.4), dpi = 150)

    panels = (
        ('Mean Episode Return', 'Return', None, (('ev_return', 1., '-o', '#1f77b4', 'Mean Return (0 / + / -)'),)),
        ('Rolling Sphere Travel (7s)', 'Meters', None, (('ev_fwd_x', 1., '-o', '#e76f51', 'Forward (+0.4 m/s)'), ('ev_bwd_x', 1., '--s', '#2a9d8f', 'Backward (-0.4 m/s)'), ('ev_still_x', 1., ':^', '#6c757d', 'Still (0.0 m/s)'))),
        ('Survival: Clean, Routine & Pushed', '%', (target_surv * 100., f'{target_surv*100:.0f}% Target'), (('ev_survival', 100., '-o', '#2a9d8f', '3-Mode Clean %'), ('routine_surv', 100., '--s', '#e76f51', '14s Routine %'), ('ev_push_surv', 100., ':^', '#457b9d', 'Thrown Spheres/Cubes %'))),
        ('Ball Velocity Tracking', 'm/s', None, (('ev_fwd_bvx', 1., '-o', '#e76f51', 'Fwd ball vx'), ('ev_bwd_bvx', 1., '--s', '#457b9d', 'Bwd ball vx'), ('ev_vel_mae', 1., ':^', '#264653', 'Mean |v - cmd|'))),
        ('Curriculum & Balance Precision', 'Value', None, (('ev_com_cm', 1., '-o', '#264653', 'CoM Offset (cm)'), ('cmd_max', 10., '--s', '#e76f51', 'Cmd Max (×10 m/s)'), ('push_level', 10., ':^', '#457b9d', 'Push Level (×10)'))),
        ('World Model & Contact Aux', 'Value', None, (('wm_loss', 1., '-o', '#1f77b4', 'WM loss'), ('contact_foot_acc', 1., '--s', '#2a9d8f', 'Foot-Ball Contact Acc'))),
    )

    for ax, (title, ylabel, hline, series) in zip(axes.flat, panels):
        for key, scale, style, color, label in series:
            if key in history[-1]:
                ax.plot(xs, [h.get(key, 0.) * scale for h in history], style, ms = 2.8, color = color, label = label)
        if exists(hline):
            ax.axhline(hline[0], color = '#2a9d8f', ls = ':', lw = 1.2, label = hline[1])
        ax.set(title = title, xlabel = 'Env steps (k)', ylabel = ylabel)
        ax.legend(fontsize = 7.5, loc = 'best')
        ax.grid(alpha = 0.3)

    axes[0, 2].set_ylim(-5, 105)
    axes[1, 0].axhline(EVAL_SPEED, color = '#e76f51', ls = ':', lw = 1., alpha = 0.6)
    axes[1, 0].axhline(-EVAL_SPEED, color = '#457b9d', ls = ':', lw = 1., alpha = 0.6)
    fig.suptitle('SuperMimic Asimov-1 (25-DoF) — Rolling Sphere Balance + Adversarial Projectile Hardening', fontsize = 12, fontweight = 'bold')
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches = 'tight')
    plt.close(fig)

# train

def train(
    out_dir = './results_asimov_ball',
    ckpt_path = './asimov-ball.pt',
    resume = False,
    resume_from: str | None = None,
    init_push_level: float | None = None,
    seed = 42,
    num_iterations = 1000,
    num_envs = 48,
    rollout_steps = 64,
    horizon = 400,
    wm_horizon = 12,
    bptt_horizon = 12,
    bptt_updates = 2,
    desired_kl = 0.01,
    init_lr = 3e-4,
    init_action_std = 0.28,
    max_action_std = 0.55,
    polish_action_std = 0.14,
    entropy_weight = 1e-4,
    use_popart = True,
    use_contact_aux = True,
    contact_aux_weight = 0.25,
    critic_heads = 2,
    critic_smoothness = 1e-3,
    max_push_scale = 1.0,
    target_surv = 0.92,
    eval_every = 20,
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
    latest_file = out_path / 'latest.pt'

    mj_model = build_asimov_ball_model(ensure_asimov_mjcf())
    actor = AsimovBallActor(action_window = 1, dim_hidden = 384, depth = 3).to(dev)
    ema_actor = EMA(actor, beta = 0.99, include_online_model = False, update_after_step = 0, update_every = 1).to(dev)
    world_model = WorldModel(
        dim_state = DIM_STATE, dim_action = NUM_JOINTS, dim_sim_context = 0,
        dim_hiddens = (512, 512, 512), activation = SiLU(), normed_mlp = True,
        pred_residual_state = True, pred_terminal = False, pred_reward = False,
        num_contacts = NUM_FEET, contact_loss_weight = 0.1,
        rollout_loss_decay = 0.95, state_noise_scale = 0.01, state_normalizer = True
    ).to(dev)
    critic = AugCritic(
        dim_hiddens = (384, 256), activation = SiLU(), normed_mlp = True,
        state_normalizer = world_model.state_normalizer, use_popart = use_popart, popart_beta = 1e-2,
        num_heads = critic_heads, smoothness_weight = critic_smoothness
    ).to(dev)
    reward_fn = AsimovBallReward().to(dev)

    supermimic = SuperMimic(
        actor = actor, world_model = CommandWorldModel(world_model), critic = critic,
        use_ema_critic = True, critic_ema_decay = 0.99,
        state_to_obs = lambda s, _ = None: s,
        obs_history = None, action_history = actor.action_history,
        obs_normalizer = True, reward_fn = reward_fn,
        termination_fn = asimov_ball_termination,
        discount_factor = 0.99,
        observation_noise_scale = torch.tensor([0.005] * DIM_STATE + [0.]),
        use_median_grad_clip = True, risk_aversion = 0.,
        normalize_actor_loss_by_popart = use_popart
    ).to(dev)

    if eval_only:
        ck = torch.load(ckpt_file, map_location = dev, weights_only = False)
        actor.load_state_dict(ck['actor'])
        supermimic.obs_normalizer.load_state_dict(ck['obs_normalizer'])
        ev = evaluate_asimov_ball(
            mj_model, actor, supermimic.obs_normalizer, dev,
            reward_fn = reward_fn, num_episodes = 8,
            render_path = (out_path / 'asimov_ball.mp4') if save_video else None,
            filmstrip_path = (out_path / 'filmstrip_asimov_ball.png') if save_video else None,
        )
        if save_video:
            ev_p = evaluate_circus_routine(
                mj_model, actor, supermimic.obs_normalizer, dev, push_scale = 0.85,
                render_path = out_path / 'asimov_ball_pushed.mp4',
                filmstrip_path = out_path / 'filmstrip_asimov_ball_pushed.png',
            )
            ev['pushed_routine_surv'] = ev_p['routine_surv']
            ev['pushed_routine_dist'] = ev_p['routine_heading_dist']
            ev['pushed_routine_throws'] = ev_p['routine_throws']
            ev['pushed_routine_hits_humanoid'] = ev_p['routine_hits_humanoid']
            ev['pushed_routine_hits_ball'] = ev_p['routine_hits_ball']
        if ck.get('history'):
            save_convergence_plot(ck['history'], out_path / 'convergence.png', target_surv = target_surv)
        print(
            f'[EVAL] ckpt={ckpt_file} (it={ck.get("iteration", "?")}, steps={ck.get("total_steps", 0)//1000}k)\n'
            f'  survival : clean={ev["ev_survival"]*100:.1f}% (still={ev["ev_still_surv"]*100:.0f}% fwd={ev["ev_fwd_surv"]*100:.0f}% bwd={ev["ev_bwd_surv"]*100:.0f}%) | '
            f'14s routine={ev["routine_surv"]*100:.1f}% | proj={ev["ev_push_surv"]*100:.1f}% (hits/ep: hum={ev["ev_push_hum_hits"]:.1f} ball={ev["ev_push_ball_hits"]:.1f} / {ev["ev_push_throws"]:.1f} throws; '
            f'rt {ev.get("pushed_routine_surv", 0.)*100:.1f}% hits {ev.get("pushed_routine_hits_humanoid", 0)}h+{ev.get("pushed_routine_hits_ball", 0)}b/{ev.get("pushed_routine_throws", 0)})\n'
            f'  rolling  : fwd={ev["ev_fwd_x"]:+.2f}m ({ev["ev_fwd_bvx"]:+.2f} m/s, {ev["ev_fwd_steps"]:.0f} steps) | '
            f'bwd={ev["ev_bwd_x"]:+.2f}m ({ev["ev_bwd_bvx"]:+.2f} m/s) | routine dist={ev["routine_heading_dist"]:+.2f}m\n'
            f'  balance  : CoM={ev["ev_com_cm"]:.2f}cm | sole align={ev["ev_align"]*100:.1f}% | clear={ev["ev_clear_mm"]:.1f}mm | da={ev["ev_da_rms"]:.3f} | ret={ev["ev_return"]:.1f}',
            flush = True
        )
        return ev

    train_envs = AsimovBallEnvs(mj_model, num_envs = num_envs, horizon = horizon, seed = seed, cmd_max = CMD_MAX, reset_noise_scale = 0.65, push_scale = 0.)
    policy_config = dict(
        action_window = 1, dim_state = DIM_STATE, dim_cmd = DIM_CMD, dim_aug_state = DIM_AUG_STATE,
        dim_action = NUM_JOINTS, control_hz = CONTROL_HZ, ball_radius = BALL_RADIUS, ball_mass = BALL_MASS,
        cmd_max = CMD_MAX, joint_names = train_envs.joint_names,
        home_qpos = train_envs.home_qpos.tolist(), home_ctrl = train_envs.home_ctrl.tolist(),
        action_scale = ACTION_SCALE.tolist(),
    )

    buffer = StreamReplayBuffer(
        num_streams = num_envs, capacity = 160_000,
        fields = dict(state = ('float', DIM_STATE), action = ('float', NUM_JOINTS), next_state = ('float', DIM_STATE), contacts = ('float', NUM_FEET), cmd = ('float', DIM_CMD), is_clean = ('bool', (), False))
    )
    clean_only = dict(is_clean = True)
    recent_mix = [(0.5, dict(max_age = 50_000)), (0.5, dict())]
    wmt = PhysWMTrainer(world_model, lr = 5e-4, weight_decay = 1e-2, lr_end = 5e-5, total_steps = 150 + num_iterations * 6)

    resume_file = Path(resume_from) if exists(resume_from) else (latest_file if resume else None)
    do_resume = exists(resume_file) and resume_file.exists()

    wm_init = 0.
    if not do_resume:
        ar = np.zeros((num_envs, NUM_JOINTS), dtype = np.float32)
        for _ in range(80):
            cs, cc = train_envs.states.copy(), train_envs.cmds.copy()
            ar = 0.88 * ar + 0.475 * np.random.randn(*ar.shape).astype(np.float32)
            act = np.clip(ar * 0.20, -1., 1.)
            ns, nc, _, term, trunc, _ = train_envs.step(act, auto_reset = True)
            done = term | trunc
            ar[done] = 0.
            supermimic.obs_normalizer.update(as_tensor(np.concatenate([cs, cc], axis = -1), device = dev))
            for i in range(num_envs):
                buffer.store_step(i, state = cs[i], action = act[i], next_state = ns[i], contacts = nc[i], cmd = cc[i], is_clean = True)
                if done[i]:
                    buffer.end_episode(i)
        wm_init = wmt.inner.fit(buffer, 150, batch_size = 256, horizon = wm_horizon, fields = ('state', 'action', 'next_state', 'contacts'))

    def wm_replay(n, h):
        b = buffer.sample(n, horizon = h, filter_fields = clean_only, window_filter_mode = 'all', mixture = recent_mix, to_named_tuple = ('state', 'action', 'next_state', 'contacts'), device = dev)
        pad0 = torch.zeros((b.state.shape[0], 1), device = dev, dtype = b.state.dtype)
        pad1 = torch.zeros((b.next_state.shape[0], b.next_state.shape[1], 1), device = dev, dtype = b.next_state.dtype)
        return dict(state = cat((b.state[:, 0], pad0), dim = -1), actions = b.action, next_states = cat((b.next_state, pad1), dim = -1), next_contacts = b.contacts)

    cur_lr = float(init_lr)
    po = supermimic.policy_optimizer(
        method = 'ppo', lr = cur_lr, critic_lr = 8e-4,
        init_action_std = min(init_action_std, max_action_std), min_action_std = 0.03, max_action_std = max_action_std,
        action_clip = (-1., 1.), per_action_dim = False, entropy_weight = entropy_weight,
        epochs = 5, minibatch_size = 1024,
        world_model_trainer = wmt, world_model_horizon = wm_horizon, world_model_updates = 6, world_model_batch_size = 256,
        world_model_replay_fn = wm_replay, world_model_replay_ratio = 0.5,
        bptt_updates = bptt_updates, bptt_horizon = bptt_horizon, bptt_batch_size = 256, bptt_lr = 0.5 * cur_lr,
        bptt_kl_weight = 0.35, bptt_pcgrad = True, bptt_warmup_steps = 4, sync_ema_critic = True
    )

    contact_head = contact_opt = contact_stats = None
    if use_contact_aux:
        contact_head = AnticipatoryContactHead.from_supermimic(supermimic, NUM_FEET, num_bins = 4, bin_width = 5, bin_mode = 'any', first_contact = True, num_feet = NUM_FEET).to(dev)
        contact_opt = AdamW(contact_head.parameters(), lr = 3e-4, weight_decay = 0.)

    start_iter, total_steps, best_score, history = 1, 0, -float('inf'), []
    push_level, std_cap = 0., float(max_action_std)
    train_envs.cmd_max = train_envs.pusher.scale = 0.
    critic_push_cd = np.full(num_envs, 60, dtype = np.int64)

    critic_warmup_iters = 0
    if do_resume:
        ck = torch.load(resume_file, map_location = dev, weights_only = False)
        actor.load_state_dict(ck['actor'])
        ema_actor.ema_model.load_state_dict(ck.get('ema_actor', ck['actor']))
        supermimic.obs_normalizer.load_state_dict(ck['obs_normalizer'])
        try:
            critic.load_state_dict(ck['critic'])
            supermimic.sync_ema_critic()
        except RuntimeError:
            # preserve PopArt return scale stats from older single-head checkpoints & warm up twin critic before actor updates
            if exists(getattr(critic, 'popart', None)):
                for stat_name in ('mean', 'var', 'step'):
                    k = f'popart.{stat_name}'
                    if k in ck['critic']:
                        getattr(critic.popart, stat_name).copy_(ck['critic'][k].to(dev))
            critic_warmup_iters = 15
            print(f'[RESUME] critic architecture changed (copied PopArt stats + {critic_warmup_iters}-iter twin-critic warmup)', flush = True)
        world_model.load_state_dict(ck['world_model'])
        if exists(contact_head) and 'contact_head' in ck:
            contact_head.load_state_dict(ck['contact_head'])
        if 'action_log_std' in ck and exists(po.action_log_std):
            po.action_log_std.data.copy_(ck['action_log_std'].to(dev).clamp(math.log(0.03), math.log(max_action_std)))
        start_iter, total_steps = int(ck.get('iteration', 0)) + 1, int(ck.get('total_steps', 0))
        best_score = -float('inf') if exists(resume_from) else float(ck.get('best_score', -float('inf')))
        history = list(ck.get('history', []))
        train_envs.cmd_max = float(ck.get('cmd_max', 0.))
        push_level = float(init_push_level) if exists(init_push_level) else float(ck.get('push_level', 0.))
        cur_lr = float(ck.get('cur_lr', init_lr))
        for g in po.actor_optimizer.param_groups:
            g['lr'] = cur_lr
        if exists(po.bptt_optimizer):
            for g in po.bptt_optimizer.param_groups:
                g['lr'] = 0.5 * cur_lr

        # seed clean on-policy trajectories into replay buffer
        train_envs.pusher.scale = 0.
        train_envs.reset_all()
        warm_pol = AsimovBallDeployPolicy(actor, supermimic.obs_normalizer, num_envs, dev)
        with torch.no_grad(), temp_eval(actor):
            for _ in range(30):
                cs, cc = train_envs.states.copy(), train_envs.cmds.copy()
                act = warm_pol(as_tensor(cs, device = dev), as_tensor(cc, device = dev)).cpu().numpy()
                ns, nc, _, term, trunc, _ = train_envs.step(act, auto_reset = True)
                done = term | trunc
                warm_pol.reset(as_tensor(done, device = dev))
                for i in range(num_envs):
                    buffer.store_step(i, state = cs[i], action = act[i], next_state = ns[i], contacts = nc[i], cmd = cc[i], is_clean = True)
                    if done[i]:
                        buffer.end_episode(i)
        train_envs.pusher.scale = push_level * max_push_scale
        print(f'[RESUME] from={resume_file} iter={start_iter} steps={total_steps} cmd_max={train_envs.cmd_max:.2f} push={push_level:.2f}', flush = True)

    train_envs.reset_all()
    t0 = time.perf_counter()

    def get_state():
        return np.concatenate([train_envs.states, train_envs.cmds], axis = -1)

    collect_tick = 0

    def step_env(actions):
        nonlocal total_steps, collect_tick
        act_np = actions.detach().cpu().numpy() if torch.is_tensor(actions) else np.asarray(actions, dtype = np.float32)
        cs, cc = train_envs.states.copy(), train_envs.cmds.copy()

        if push_level > 0.05 and critic_warmup_iters <= 0 and divisible_by(collect_tick, 4):
            apply_critic_adv_push(critic, as_tensor(np.concatenate([cs, cc], axis = -1), device = dev), train_envs, push_level * max_push_scale, critic_push_cd, stride = 4)
        collect_tick += 1
        ns, nc, ncmd, term, trunc, impacted = train_envs.step(act_np, auto_reset = True)
        done = term | trunc
        critic_push_cd[done] = 50

        for i in range(num_envs):
            buffer.store_step(i, state = cs[i], action = act_np[i], next_state = ns[i], contacts = nc[i], cmd = cc[i], is_clean = not bool(impacted[i]))
            if done[i]:
                buffer.end_episode(i)
        total_steps += num_envs
        return np.concatenate([ns, ncmd], axis = -1), None, term, trunc, dict(contacts = nc)

    def step_contact_aux():
        if not exists(contact_head):
            return None
        last_stats = None
        for mod in (actor, critic, contact_head):
            mod.train()
        for _ in range(3):
            try:
                sb = buffer.sample(256, horizon = 2 + contact_head.horizon, filter_fields = clean_only, window_filter_mode = 'all', mixture = recent_mix, to_named_tuple = ('state', 'action', 'contacts', 'cmd'), device = dev)
            except ValueError:
                return last_stats
            a_loss, c_loss, last_stats = contact_head.actor_critic_losses(supermimic, cat((sb.state, sb.cmd), dim = -1), sb.action, sb.contacts, t0 = 2)
            for opt in (po.actor_optimizer, po.critic_optimizer, contact_opt):
                opt.zero_grad(set_to_none = True)
            (contact_aux_weight * (a_loss + c_loss)).backward()
            for mod in (actor, critic, contact_head):
                clip_grad_norm_(mod.parameters(), 0.5)
            for opt in (po.actor_optimizer, po.critic_optimizer, contact_opt):
                opt.step()
                opt.zero_grad(set_to_none = True)
        return last_stats

    def ball_score(ev: dict) -> float:
        return (
            (700. if ev['ev_survival'] >= target_surv else 300. * ev['ev_survival'])
            + (600. if ev['routine_surv'] >= target_surv else 250. * ev['routine_surv'])
            + (500. if ev['ev_push_surv'] >= target_surv else 400. * ev['ev_push_surv'])
            + 0.5 * ev['ev_return']
            + 80. * (max(0., ev['ev_fwd_x']) + max(0., -ev['ev_bwd_x']))
            + 90. * (max(0., ev['routine_fwd_peak_x']) + max(0., ev['routine_bwd_travel']))
            - 350. * ev['ev_vel_mae'] - 250. * ev['routine_mae'] - 80. * ev['ev_da_rms']
        )

    def save_ckpt(path: Path, eval_actor: Module, it: int, extra: dict = dict()):
        torch.save(dict(
            actor = eval_actor.state_dict(), ema_actor = ema_actor.ema_model.state_dict(),
            obs_normalizer = supermimic.obs_normalizer.state_dict(), critic = critic.state_dict(),
            world_model = world_model.state_dict(), state_normalizer = world_model.state_normalizer.state_dict(),
            contact_head = contact_head.state_dict() if exists(contact_head) else None,
            action_log_std = po.action_log_std.detach().cpu() if exists(po.action_log_std) else None,
            iteration = it, total_steps = total_steps, best_score = best_score,
            cmd_max = train_envs.cmd_max, push_level = push_level, cur_lr = cur_lr,
            config = policy_config, history = history, **extra
        ), path)

    print(f'=== SuperMimic Asimov-1 Rolling Sphere ({num_envs} envs, PopArt={use_popart}, ContactAux={use_contact_aux}, wm0={wm_init:.4f}) ===', flush = True)

    for it in range(start_iter, num_iterations + 1):
        roll = po.collect(get_state, step_env, rollout_steps)
        with torch.no_grad(), temp_eval(actor):
            old_dist = po.action_dist(roll.states, actions = roll.actions, episode_starts = roll.episode_starts, init_cache = roll.start_cache)
            old_loc, old_scale = old_dist.loc.detach(), old_dist.scale.detach()

        saved_actor = {k: v.detach().clone() for k, v in actor.state_dict().items()} if critic_warmup_iters > 0 else None
        saved_log_std = po.action_log_std.detach().clone() if (critic_warmup_iters > 0 and exists(po.action_log_std)) else None

        # single-step impulsive impact shock inside WM-BPTT (mirrors discrete sphere/cube collision)
        imp = None
        if push_level >= 0.25 and bptt_updates > 0:
            imp = torch.zeros((256, bptt_horizon, 9), device = dev)
            hit_t = torch.randint(1, max(2, bptt_horizon - 2), (256,), device = dev)
            hit_mask = (torch.rand(256, device = dev) < 0.65).float().unsqueeze(-1)
            shock = torch.randn((256, 9), device = dev) * (0.14 * push_level) * hit_mask
            imp[torch.arange(256, device = dev), hit_t] = shock
        with imagined_ball_push(supermimic.world_model, imp):
            stats = po.update(roll)

        if exists(saved_actor):
            actor.load_state_dict(saved_actor)
            if exists(saved_log_std):
                po.action_log_std.data.copy_(saved_log_std)
            po.actor_optimizer.state.clear()
            if exists(po.bptt_optimizer):
                po.bptt_optimizer.state.clear()
            critic_warmup_iters -= 1
            if critic_warmup_iters == 0:
                supermimic.sync_ema_critic()
        else:
            ema_actor.update()

        if use_contact_aux and not exists(saved_actor):
            contact_stats = step_contact_aux()
            ema_actor.update()
            supermimic.update_ema()

        # adaptive per-dim Gaussian KL learning rate
        if not exists(saved_actor):
            with torch.no_grad(), temp_eval(actor):
                new_dist = po.action_dist(roll.states, actions = roll.actions, episode_starts = roll.episode_starts, init_cache = roll.start_cache)
                kl = kl_divergence(Normal(old_loc, old_scale), new_dist).mean().item()

            if kl > desired_kl * 2.0:
                cur_lr = max(4e-5, cur_lr / 1.5)
            elif kl < desired_kl * 0.5:
                cur_lr = min(1.2e-3, cur_lr * 1.5)
            for g in po.actor_optimizer.param_groups:
                g['lr'] = cur_lr
            if exists(po.bptt_optimizer):
                for g in po.bptt_optimizer.param_groups:
                    g['lr'] = 0.5 * cur_lr
            if exists(po.action_log_std):
                po.action_log_std.data.clamp_(max = math.log(std_cap))
        else:
            kl = 0.

        sync_device(dev)

        if divisible_by(it, eval_every) or it == 1 or it == num_iterations:
            ev = evaluate_asimov_ball(mj_model, actor, supermimic.obs_normalizer, dev, reward_fn = reward_fn, num_episodes = 2)
            cur_spd = min(EVAL_SPEED, max(0.15, train_envs.cmd_max))
            if train_envs.cmd_max < 1e-3:
                cur_surv = ev['ev_still_surv']
            elif cur_spd < EVAL_SPEED - 1e-3:
                c_fw = evaluate_cmd_mode(mj_model, actor, supermimic.obs_normalizer, dev, cmd_vx = cur_spd, num_episodes = 2, horizon = 350, seed = 94_000)
                c_bw = evaluate_cmd_mode(mj_model, actor, supermimic.obs_normalizer, dev, cmd_vx = -cur_spd, num_episodes = 2, horizon = 350, seed = 95_000)
                cur_surv = (ev['ev_still_surv'] + c_fw['surv'] + c_bw['surv']) / 3.
            else:
                cur_surv = ev['ev_survival']

            elapsed = time.perf_counter() - t0
            c_extra = dict(contact_foot_acc = round(contact_stats.foot_acc, 4)) if exists(contact_stats) else {}
            c_str = f'c_acc {contact_stats.foot_acc*100:4.1f}% | ' if exists(contact_stats) else ''
            history.append(dict(
                iteration = it, env_steps = total_steps, elapsed_s = round(elapsed, 1),
                wm_loss = round(stats.wm_loss, 5), kl = round(kl, 5), lr = cur_lr,
                action_std = round(stats.action_std, 4), cmd_max = round(train_envs.cmd_max, 3),
                push_level = round(push_level, 3), cur_surv = round(cur_surv, 4), **c_extra, **ev
            ))
            print(
                f'[Asimov-Ball] it {it:3d} ({total_steps//1000:4d}k) | cmax {train_envs.cmd_max:.2f} push {push_level:.2f} | '
                f'lr {cur_lr:.1e} kl {kl:.4f} std {stats.action_std:.3f} | wm {stats.wm_loss:.4f} | {c_str}'
                f'surv {ev["ev_survival"]*100:4.0f}% (cur {cur_surv*100:3.0f}% rt {ev["routine_surv"]*100:3.0f}% adv {ev["ev_push_surv"]*100:3.0f}%) | '
                f'fwd {ev["ev_fwd_x"]:+.2f}m({ev["ev_fwd_bvx"]:+.2f}) bwd {ev["ev_bwd_x"]:+.2f}m({ev["ev_bwd_bvx"]:+.2f}) | '
                f'da {ev["ev_da_rms"]:.2f} | com {ev["ev_com_cm"]:4.1f}cm | {elapsed:5.1f}s',
                flush = True
            )

            score = ball_score(ev)
            if score > best_score:
                best_score = score
                save_ckpt(ckpt_file, actor, it, extra = dict(best_eval = ev))
            save_ckpt(latest_file, actor, it, extra = dict(last_eval = ev))
            save_convergence_plot(history, out_path / 'convergence.png', target_surv = target_surv)

            # 3-stage survival-gated curriculum: pure balance -> bidirectional rolling -> adversarial push hardening & calm polish
            if train_envs.cmd_max < 1e-3:
                if cur_surv >= 0.90:
                    train_envs.cmd_max = 0.25
                    print(f'  >>> STAGE 2 UNLOCKED: cmd_max -> {train_envs.cmd_max:.2f} m/s', flush = True)
            elif train_envs.cmd_max < CMD_MAX - 1e-3:
                if cur_surv >= 0.88:
                    train_envs.cmd_max = float(min(CMD_MAX, train_envs.cmd_max + 0.10))
                    if train_envs.cmd_max >= 0.30 and push_level < 0.25:
                        push_level = 0.25
                        train_envs.pusher.scale = push_level * max_push_scale
                    print(f'  >>> CURRICULUM UPGRADE: cmd_max -> {train_envs.cmd_max:.2f} m/s | push -> {push_level:.2f}', flush = True)
            else:
                if cur_surv >= 0.95 and std_cap > polish_action_std:
                    std_cap = float(polish_action_std)
                    po.entropy_weight = 0.
                    print(f'  >>> POLISH MODE: action_std cap -> {std_cap:.2f}, entropy_weight -> 0.0', flush = True)
                if cur_surv >= target_surv and ev['ev_push_surv'] >= 0.80 and push_level < 1.0:
                    push_level = float(min(1.0, push_level + 0.25))
                    train_envs.pusher.scale = push_level * max_push_scale
                    print(f'  >>> STAGE 3 ADVERSARIAL HARDENING: push -> {push_level:.2f}', flush = True)

                if (
                    ev['ev_survival'] >= target_surv
                    and ev['routine_surv'] >= target_surv
                    and ev['ev_push_surv'] >= target_surv
                    and ev['ev_fwd_x'] >= 1.0
                    and ev['ev_da_rms'] <= 0.38
                ):
                    print(f'  >>> TARGET REACHED (>= {target_surv*100:.0f}% survival + forward rolling + push robustness)! Stopping at it {it}.', flush = True)
                    break

    # final evaluation & video export from best checkpoint saved at ckpt_path

    best_ck = torch.load(ckpt_file, map_location = dev, weights_only = False)
    actor.load_state_dict(best_ck['actor'])
    supermimic.obs_normalizer.load_state_dict(best_ck['obs_normalizer'])

    final_ev = evaluate_asimov_ball(
        mj_model, actor, supermimic.obs_normalizer, dev,
        reward_fn = reward_fn, num_episodes = 8,
        render_path = (out_path / 'asimov_ball.mp4') if save_video else None,
        filmstrip_path = (out_path / 'filmstrip_asimov_ball.png') if save_video else None,
    )
    if save_video:
        p_rt = evaluate_circus_routine(
            mj_model, actor, supermimic.obs_normalizer, dev, push_scale = 0.85,
            render_path = out_path / 'asimov_ball_pushed.mp4',
            filmstrip_path = out_path / 'filmstrip_asimov_ball_pushed.png',
        )
        final_ev['pushed_routine_surv'] = p_rt['routine_surv']
        final_ev['pushed_routine_throws'] = p_rt['routine_throws']
        final_ev['pushed_routine_hits_humanoid'] = p_rt['routine_hits_humanoid']
        final_ev['pushed_routine_hits_ball'] = p_rt['routine_hits_ball']

    best_ck['final'] = final_ev
    torch.save(best_ck, ckpt_file)
    save_convergence_plot(best_ck.get('history', history), out_path / 'convergence.png', target_surv = target_surv)
    train_envs.close()

    elapsed = round(time.perf_counter() - t0, 1)
    (out_path / 'metrics.json').write_text(json.dumps(dict(history = history, final = final_ev, total_s = elapsed, ckpt_path = str(ckpt_file)), indent = 2))
    print(
        f'[FINAL] ckpt={ckpt_file} | surv={final_ev["ev_survival"]*100:.1f}% (rt {final_ev["routine_surv"]*100:.1f}% proj {final_ev["ev_push_surv"]*100:.1f}% '
        f'[{final_ev["ev_push_hum_hits"]:.1f}h+{final_ev["ev_push_ball_hits"]:.1f}b/{final_ev["ev_push_throws"]:.1f}t]) | '
        f'fwd={final_ev["ev_fwd_x"]:+.2f}m ({final_ev["ev_fwd_bvx"]:+.2f}m/s) | bwd={final_ev["ev_bwd_x"]:+.2f}m ({final_ev["ev_bwd_bvx"]:+.2f}m/s) | '
        f'com={final_ev["ev_com_cm"]:.2f}cm | da={final_ev["ev_da_rms"]:.3f} | time={elapsed:.1f}s',
        flush = True
    )

if __name__ == '__main__':
    fire.Fire(train)
