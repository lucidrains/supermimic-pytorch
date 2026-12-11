# /// script
# requires-python = ">= 3.10"
# dependencies = [
#     "supermimic-pytorch>=0.3.2",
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
Full 6-DoF SE(3) In-Hand Continuous Z-Axis Cube Rotation on the 16-DoF Wonik Allegro Right Hand.
100% unconstrained 6-DoF MuJoCo `freejoint` cube (7.4 cm, 180 g solid-plastic speedcube density
proportional to the 1.33x human-scale Allegro Hand) under real gravity (-9.81 m/s^2),
torque-limited fingers (+/-0.7 N*m), compliant rubberized fingertips, multi-finger frictional
contacts, and 3D drop termination.

Controlled scientific comparison of:
  1. `cotrain` (default)  - Co-trained PPO + PCGrad(WM-BPTT) on every rollout via native
                            `SuperMimic.policy_optimizer(bptt_updates=6, bptt_pcgrad=True)` with
                            a 3x 768x3 bootstrap WorldModelEnsemble + H=8 pessimistic BPTT
  2. `supermimic_ppo`     - Alternating 80/20 hybrid (80% SuperMimic WM-BPTT / 20% PPO bursts)
  3. `supermimic`         - Pure SuperMimic (3x 768x3 ensemble + H=8 BPTT + real Critic)
  4. `ppo`                - Pure on-policy PPO (via SuperMimic PolicyOptimizer / x-ppo)
"""

from __future__ import annotations

import os
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')

from concurrent.futures import ThreadPoolExecutor
import json
import math
import time
import urllib.request
from pathlib import Path

import fire
import imageio.v2 as imageio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import torch
import torch.nn.functional as F
from torch import Tensor, as_tensor
from torch.nn import Module, SiLU, init
from torch.nn.utils import clip_grad_norm_, clip_grad_value_
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from einops import rearrange
from ema_pytorch import EMA
from memmap_replay_buffer import StreamReplayBuffer
from torch_einops_utils import frozen, pad_right_at_dim, safe_cat, temp_eval
from torch_einops_utils.shape import size
from x_mlps_pytorch.normed_mlp import MLP as NormedMLP

from supermimic_pytorch import Critic, HistoryWindow, SuperMimic, WorldModel, WorldModelEnsemble, WorldModelTrainer

# physics & task constants (16-DoF Wonik Allegro Hand, 20 Hz control, FULL 6-DoF SE(3) freejoint cube)

ALLEGRO_RAW = 'https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/main/wonik_allegro/'
ALLEGRO_ASSETS = (
    'right_hand.xml',
    'assets/base_link.stl',
    'assets/link_0.0.stl',
    'assets/link_1.0.stl',
    'assets/link_2.0.stl',
    'assets/link_3.0.stl',
    'assets/link_3.0_tip.stl',
    'assets/link_12.0_right.stl',
    'assets/link_13.0.stl',
    'assets/link_14.0.stl',
    'assets/link_15.0.stl',
    'assets/link_15.0_tip.stl',
)

CONTROL_HZ = 20
N_SUBSTEPS = 10
PHYSICS_DT = 1.0 / (CONTROL_HZ * N_SUBSTEPS)  # 0.005 s (200 Hz physics, 20 Hz control)
STEP_DT = PHYSICS_DT * N_SUBSTEPS             # 0.05 s
HORIZON = 160                                 # 8.0 seconds per episode

NUM_JOINTS = 16
NUM_TIPS = 4
NUM_CONTACTS = 5                              # 4 fingers (ff, mf, rf, th) + palm contacting cube
CUBE_HALF = 0.037                             # 7.4 cm cube (proportional to the 1.33x human-scale Allegro Hand)
CUBE_MASS = 0.18                              # 180 g (~0.44 g/cm^3, realistic Rubik's speedcube inertia)
ACTION_SCALE = 0.55

TIP_BODIES = ('ff_tip', 'mf_tip', 'rf_tip', 'th_tip')
FINGER_PREFIXES = ('ff_', 'mf_', 'rf_', 'th_')

# Verified 7.4 cm 6-DoF palm-cradle pose: 16/16 static survival across all starting yaws,
# all 4 fingertips cleanly contacting the 4 vertical side faces (below the +37 mm top face).
HOME_QPOS = np.array([
    0.08, 0.85, 0.85, 0.65,   # index (ff)
    0.00, 0.85, 0.85, 0.65,   # middle (mf)
   -0.08, 0.85, 0.85, 0.65,   # ring (rf)
    1.22, 0.38, 0.45, 0.58,   # thumb (th)
], dtype = np.float64)

CUBE_INIT_POS = np.array([-0.018, -0.003, 0.052], dtype = np.float64)

# 59-d full 6-DoF SE(3) Markov physics state:
# [0:16]  q_rel (16)       hand joint positions relative to HOME_QPOS
# [16:32] dq (16)          hand joint velocities
# [32:35] obj_pos_rel (3)  3D cube center relative to settled palm equilibrium
# [35:41] obj_rot6d (6)    first 2 columns of 3D cube rotation matrix R (smooth SO(3))
# [41:44] obj_linvel (3)   anti-aliased step-averaged 3D linear velocity (p_t - p_{t-1}) / STEP_DT
# [44:47] obj_angvel (3)   anti-aliased step-averaged 3D angular velocity log(R_t @ R_{t-1}^T) / STEP_DT (world frame)
# [47:59] tip_in_obj (12)  4 fingertip positions in cube-local 3D frame R^T (p_tip - p_obj)

DIM_STATE = 59
DIM_OBS = 59

DROP_DIST_THR = 0.090  # cube center > 9.0 cm from settled palm center -> dropped!
DROP_Z_THR = 0.020     # cube center falls below 2.0 cm -> dropped!

# helpers

def exists(v):
    return v is not None

def select_device(device_str: str | None = None) -> torch.device:
    if exists(device_str):
        return torch.device(device_str)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')

def euler_to_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    return np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ], dtype = np.float64)

def so3_log_delta_rotvec(R_prev: np.ndarray, R_curr: np.ndarray) -> np.ndarray:
    """Exact world-frame SO(3) Lie-algebra rotation vector log(R_curr @ R_prev.T) in radians."""
    dR = R_curr @ R_prev.T
    tr = float(np.clip((dR[0, 0] + dR[1, 1] + dR[2, 2] - 1.0) * 0.5, -1.0, 1.0))
    angle = math.acos(tr)
    vee = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]], dtype = np.float64)
    if angle < 1e-6:
        return 0.5 * vee
    s = 2.0 * math.sin(angle)
    if abs(s) < 1e-6:
        return np.zeros(3, dtype = np.float64)
    return (angle / s) * vee

def load_hud_font(size_px: int = 16):
    for path in (
        '/System/Library/Fonts/Menlo.ttc',
        '/System/Library/Fonts/Supplemental/Arial Bold.ttf',
        '/System/Library/Fonts/Helvetica.ttc',
    ):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size_px)
            except Exception:
                pass
    return ImageFont.load_default()

def annotate_frame(frame: np.ndarray, header: str, footer: str, accent_rgb: tuple[int, int, int] = (31, 119, 180)) -> np.ndarray:
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    w, h = img.size
    font_h = load_hud_font(16)
    font_f = load_hud_font(13)

    draw.rectangle([0, 0, w, 32], fill = (18, 22, 30))
    draw.rectangle([0, 0, 7, 32], fill = accent_rgb)
    draw.text((15, 7), header, fill = (245, 248, 252), font = font_h)

    draw.rectangle([0, h - 28, w, h], fill = (18, 22, 30))
    draw.text((10, h - 22), footer, fill = (225, 234, 245), font = font_f)
    return np.asarray(img)

# model loading & compilation

def ensure_allegro_mjcf(cache_dir: Path | None = None) -> Path:
    candidates = [
        Path.home() / '.cache/robot_descriptions/mujoco_menagerie/wonik_allegro/right_hand.xml',
        Path(__file__).resolve().parent / 'results_allegro_se3/cache/wonik_allegro/right_hand.xml',
    ]
    if exists(cache_dir):
        candidates.insert(0, cache_dir / 'wonik_allegro/right_hand.xml')

    for p in candidates:
        if p.exists():
            return p

    dst_root = (cache_dir or (Path(__file__).resolve().parent / 'results_allegro_se3/cache')) / 'wonik_allegro'
    for rel in ALLEGRO_ASSETS:
        dst = dst_root / rel
        if not dst.exists():
            dst.parent.mkdir(parents = True, exist_ok = True)
            urllib.request.urlretrieve(ALLEGRO_RAW + rel, dst)
    return dst_root / 'right_hand.xml'

def build_allegro_cube_model(mjcf_path: Path) -> tuple[mujoco.MjModel, np.ndarray]:
    spec = mujoco.MjSpec.from_file(str(mjcf_path))
    spec.option.timestep = PHYSICS_DT
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.iterations = 30
    spec.option.ls_iterations = 30

    spec.add_texture(
        name = 'sky',
        type = mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1 = [0.93, 0.96, 0.99],
        rgb2 = [0.76, 0.82, 0.90],
        width = 64,
        height = 64,
    )
    spec.worldbody.add_light(
        pos = [0.0, 0.0, 1.0],
        dir = [0.0, 0.0, -1.0],
        type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse = [0.85, 0.85, 0.85],
        castshadow = False,
    )
    spec.worldbody.add_light(
        pos = [0.35, -0.35, 0.75],
        dir = [-0.4, 0.4, -0.8],
        type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse = [0.42, 0.42, 0.46],
        castshadow = False,
    )

    cube = spec.worldbody.add_body(name = 'cube', pos = CUBE_INIT_POS.tolist())
    cube.add_freejoint(name = 'cube_freejoint')
    cube.add_geom(
        name = 'cube_geom',
        type = mujoco.mjtGeom.mjGEOM_BOX,
        size = [CUBE_HALF, CUBE_HALF, CUBE_HALF],
        mass = CUBE_MASS,
        friction = [0.85, 0.005, 0.001],
        rgba = [0.95, 0.95, 0.95, 1.0],
        condim = 3,
        priority = 0,
        solref = [0.025, 1.0],
        solimp = [0.9, 0.95, 0.001, 0.5, 2],
    )

    # 6 distinct colored face patches + crisp directional pointer on +Z face so every 3D revolution is crystal clear
    s, t = CUBE_HALF * 0.82, 0.0012
    for fname, fpos, fsize, frgba in (
        ('xp', [ CUBE_HALF, 0, 0], [t, s, s], [0.90, 0.22, 0.22, 1.0]),  # red (+X)
        ('xm', [-CUBE_HALF, 0, 0], [t, s, s], [0.95, 0.55, 0.12, 1.0]),  # orange (-X)
        ('yp', [0,  CUBE_HALF, 0], [s, t, s], [0.18, 0.72, 0.35, 1.0]),  # green (+Y)
        ('ym', [0, -CUBE_HALF, 0], [s, t, s], [0.18, 0.45, 0.88, 1.0]),  # blue (-Y)
        ('zp', [0, 0,  CUBE_HALF], [s, s, t], [0.96, 0.86, 0.18, 1.0]),  # yellow (+Z)
        ('zm', [0, 0, -CUBE_HALF], [s, s, t], [0.70, 0.25, 0.82, 1.0]),  # purple (-Z)
    ):
        cube.add_geom(
            name = f'cube_face_{fname}',
            type = mujoco.mjtGeom.mjGEOM_BOX,
            pos = fpos,
            size = fsize,
            rgba = frgba,
            contype = 0,
            conaffinity = 0,
            mass = 0.0,
            group = 0,
        )

    cube.add_geom(
        name = 'cube_top_arrow_stem',
        type = mujoco.mjtGeom.mjGEOM_BOX,
        pos = [CUBE_HALF * 0.25, 0.0, CUBE_HALF + 0.0015],
        size = [CUBE_HALF * 0.48, CUBE_HALF * 0.12, 0.0010],
        rgba = [0.12, 0.12, 0.15, 1.0],
        contype = 0,
        conaffinity = 0,
        mass = 0.0,
        group = 0,
    )
    cube.add_geom(
        name = 'cube_top_arrow_tip',
        type = mujoco.mjtGeom.mjGEOM_BOX,
        pos = [CUBE_HALF * 0.65, 0.0, CUBE_HALF + 0.0015],
        size = [CUBE_HALF * 0.14, CUBE_HALF * 0.28, 0.0010],
        rgba = [0.85, 0.14, 0.14, 1.0],
        contype = 0,
        conaffinity = 0,
        mass = 0.0,
        group = 0,
    )

    model = spec.compile()
    model.actuator_gainprm[:, 0] = 3.5
    model.actuator_biasprm[:, 1] = -3.5
    model.actuator_biasprm[:, 2] = -0.14
    model.actuator_forcelimited[:] = 1
    model.actuator_forcerange[:, 0] = -0.70
    model.actuator_forcerange[:, 1] =  0.70
    model.dof_damping[:NUM_JOINTS] = 0.08
    model.dof_armature[:NUM_JOINTS] = 0.002

    for gid in range(model.ngeom):
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[gid]) or ''
        if bname == 'palm':
            model.geom_friction[gid] = [0.06, 0.001, 0.0001]
            model.geom_priority[gid] = 2
            model.geom_condim[gid] = 3
        elif 'tip' in bname:
            model.geom_friction[gid] = [1.0, 0.008, 0.002]
            model.geom_priority[gid] = 1
            model.geom_condim[gid] = 3
            model.geom_solref[gid] = [0.025, 1.0]

    # Settle exact 6-DoF resting equilibrium on palm under gravity
    d = mujoco.MjData(model)
    d.qpos[:NUM_JOINTS] = HOME_QPOS
    d.ctrl[:NUM_JOINTS] = HOME_QPOS
    d.qpos[NUM_JOINTS : NUM_JOINTS + 3] = CUBE_INIT_POS
    d.qpos[NUM_JOINTS + 3 : NUM_JOINTS + 7] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(model, d)
    mujoco.mj_step(model, d, nstep = 200)
    obj_target_pos = d.qpos[NUM_JOINTS : NUM_JOINTS + 3].copy()

    return model, obj_target_pos

# parallel MuJoCo environments

class AllegroCubeEnvs:
    def __init__(
        self,
        model: mujoco.MjModel,
        obj_target_pos: np.ndarray,
        num_envs: int = 32,
        horizon: int = HORIZON,
        seed: int = 0,
        reset_noise_scale: float = 1.0,
        num_workers: int = 8,
    ):
        self.model = model
        self.obj_target_pos = np.asarray(obj_target_pos, dtype = np.float64)
        self.num_envs = int(num_envs)
        self.horizon = int(horizon)
        self.reset_noise_scale = float(reset_noise_scale)

        self.ctrl_lo = model.actuator_ctrlrange[:, 0].copy()
        self.ctrl_hi = model.actuator_ctrlrange[:, 1].copy()

        self.cube_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'cube')
        self.cube_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'cube_geom')
        self.tip_bodies = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in TIP_BODIES], dtype = np.int64)

        self.geom_to_channel: dict[int, int] = {}
        for gid in range(model.ngeom):
            bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[gid]) or ''
            if bname == 'palm':
                self.geom_to_channel[gid] = 4
            else:
                for ch, pref in enumerate(FINGER_PREFIXES):
                    if bname.startswith(pref):
                        self.geom_to_channel[gid] = ch
                        break

        self.datas = [mujoco.MjData(model) for _ in range(self.num_envs)]
        self.rngs = [np.random.default_rng(seed + i) for i in range(self.num_envs)]
        self.steps = np.zeros(self.num_envs, dtype = np.int64)
        self.states = np.zeros((self.num_envs, DIM_STATE), dtype = np.float32)
        self.contacts = np.zeros((self.num_envs, NUM_CONTACTS), dtype = np.float32)
        self._prev_actions = np.zeros((self.num_envs, 2, NUM_JOINTS), dtype = np.float32)
        self._pool = ThreadPoolExecutor(max_workers = min(num_workers, self.num_envs)) if self.num_envs > 1 else None
        self.reset_all()

    def close(self):
        if exists(self._pool):
            self._pool.shutdown(wait = False)
            self._pool = None

    def _contacts_now(self, d: mujoco.MjData) -> np.ndarray:
        c = np.zeros(NUM_CONTACTS, dtype = np.float32)
        cg = self.cube_geom
        g2c = self.geom_to_channel
        for ci in range(d.ncon):
            g1, g2 = int(d.contact[ci].geom1), int(d.contact[ci].geom2)
            if g1 == cg:
                ch = g2c.get(g2)
                if exists(ch):
                    c[ch] = 1.0
            elif g2 == cg:
                ch = g2c.get(g1)
                if exists(ch):
                    c[ch] = 1.0
        return c

    def _pack_state(self, d: mujoco.MjData, lin_v: np.ndarray, ang_v: np.ndarray) -> tuple[np.ndarray, float, float]:
        q_rel = d.qpos[:NUM_JOINTS] - HOME_QPOS
        dq = d.qvel[:NUM_JOINTS]

        obj_pos = d.xpos[self.cube_body]
        obj_pos_rel = obj_pos - self.obj_target_pos
        R = d.xmat[self.cube_body].reshape(3, 3)
        obj_rot6d = R[:, :2].reshape(6)
        tip_in_obj = (d.xpos[self.tip_bodies] - obj_pos) @ R

        state = np.concatenate((
            q_rel, dq, obj_pos_rel, obj_rot6d,
            lin_v, ang_v, tip_in_obj.reshape(12),
        )).astype(np.float32)
        return state, float(np.linalg.norm(obj_pos_rel)), float(obj_pos[2])

    def reset_one(self, i: int, *, clean: bool = False, yaw_override: float | None = None):
        d, rng = self.datas[i], self.rngs[i]
        mujoco.mj_resetData(self.model, d)
        d.qpos[:NUM_JOINTS] = HOME_QPOS
        d.qvel[:] = 0.0

        yaw = float(yaw_override) if exists(yaw_override) else (0.0 if clean else float(rng.uniform(-math.pi, math.pi)))
        s = 0.0 if clean else self.reset_noise_scale
        roll = float(s * rng.uniform(-0.05, 0.05)) if s > 0.0 else 0.0
        pitch = float(s * rng.uniform(-0.05, 0.05)) if s > 0.0 else 0.0

        pos = self.obj_target_pos.copy()
        pos[2] += 0.002
        if s > 0.0:
            pos[0] += float(s * rng.uniform(-0.003, 0.003))
            pos[1] += float(s * rng.uniform(-0.003, 0.003))
            pos[2] += float(s * rng.uniform(0.0, 0.003))
            d.qpos[:NUM_JOINTS] = np.clip(HOME_QPOS + s * rng.uniform(-0.04, 0.04, NUM_JOINTS), self.ctrl_lo, self.ctrl_hi)
            d.qvel[:NUM_JOINTS] = s * rng.uniform(-0.08, 0.08, NUM_JOINTS)

        d.qpos[NUM_JOINTS : NUM_JOINTS + 3] = pos
        d.qpos[NUM_JOINTS + 3 : NUM_JOINTS + 7] = euler_to_quat(roll, pitch, yaw)
        d.ctrl[:NUM_JOINTS] = d.qpos[:NUM_JOINTS]
        mujoco.mj_forward(self.model, d)

        self.steps[i] = 0
        self._prev_actions[i] = 0.0
        self.states[i], _, _ = self._pack_state(d, np.zeros(3), np.zeros(3))
        self.contacts[i] = self._contacts_now(d)

    def reset_all(self, *, clean: bool = False, yaws: np.ndarray | None = None):
        for i in range(self.num_envs):
            yw = float(yaws[i]) if exists(yaws) else None
            self.reset_one(i, clean = clean, yaw_override = yw)

    def _step_one(self, idx: int):
        d = self.datas[idx]
        p0 = d.xpos[self.cube_body].copy()
        R0 = d.xmat[self.cube_body].reshape(3, 3).copy()
        mujoco.mj_step(self.model, d, nstep = N_SUBSTEPS)
        p1 = d.xpos[self.cube_body]
        R1 = d.xmat[self.cube_body].reshape(3, 3)
        lin_v = np.clip((p1 - p0) / STEP_DT, -2.0, 2.0)
        drot = so3_log_delta_rotvec(R0, R1)
        ang_v = np.clip(drot / STEP_DT, -12.0, 12.0)
        return lin_v, ang_v, float(drot[2]), self._contacts_now(d)

    def step(self, actions: np.ndarray, *, auto_reset: bool = True):
        a = np.clip(np.asarray(actions, dtype = np.float64), -1.0, 1.0)
        for i in range(self.num_envs):
            self.datas[i].ctrl[:NUM_JOINTS] = np.clip(HOME_QPOS + ACTION_SCALE * a[i], self.ctrl_lo, self.ctrl_hi)

        if exists(self._pool):
            res = list(self._pool.map(self._step_one, range(self.num_envs)))
        else:
            res = [self._step_one(i) for i in range(self.num_envs)]

        prev_states = self.states.copy()
        prev_acts_snapshot = self._prev_actions.copy()
        next_states = np.empty_like(self.states)
        next_contacts = np.empty_like(self.contacts)
        dz_rad = np.zeros(self.num_envs, dtype = np.float64)
        terms = np.zeros(self.num_envs, dtype = bool)
        truncs = np.zeros(self.num_envs, dtype = bool)

        for i, d in enumerate(self.datas):
            self.steps[i] += 1
            lin_v, ang_v, dz, c_now = res[i]
            dz_rad[i] = dz
            if not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()):
                next_states[i], next_contacts[i], terms[i] = self.states[i], 0.0, True
            else:
                st, dist, obj_z = self._pack_state(d, lin_v, ang_v)
                next_states[i] = st
                next_contacts[i] = c_now
                dropped = (dist > DROP_DIST_THR) or (obj_z < DROP_Z_THR)
                terms[i] = dropped
                truncs[i] = (self.steps[i] >= self.horizon) and not dropped

            if auto_reset and (terms[i] or truncs[i]):
                self.reset_one(i)
            else:
                self.states[i], self.contacts[i] = next_states[i], next_contacts[i]
                self._prev_actions[i, 0] = self._prev_actions[i, 1]
                self._prev_actions[i, 1] = a[i].astype(np.float32)

        return prev_states, next_states, next_contacts, terms, truncs, prev_acts_snapshot, dz_rad

# differentiable 6-DoF SE(3) reward & 3D drop termination gate (100% identical across all arms & eval)

def cube_drop_termination(
    next_states: Tensor,
    references = None,
    *,
    obj_target_z: float = 0.055,
    dist_thresh: float = 0.089,
    dist_sharpness: float = 250.0,
    z_thresh: float = 0.0205,
    z_sharpness: float = 250.0,
) -> Tensor:
    pos_rel = next_states[..., 32:35]
    dist = pos_rel.square().sum(dim = -1).clamp(min = 1e-10).sqrt()
    obj_z = pos_rel[..., 2] + obj_target_z
    p_far = torch.sigmoid((dist - dist_thresh) * dist_sharpness)
    p_low = torch.sigmoid((z_thresh - obj_z) * z_sharpness)
    return (1.0 - (1.0 - p_far) * (1.0 - p_low)).clamp(0.0, 1.0)

class InHandRotateReward(Module):
    def __init__(self, obj_target_z: float = 0.055):
        super().__init__()
        self.obj_target_z = float(obj_target_z)

    def forward(
        self,
        next_states: Tensor,
        references = None,
        *,
        actions: Tensor | None = None,
        past_actions: Tensor | None = None,
        **_,
    ) -> Tensor:
        q_rel = next_states[..., 0:16]
        dq = next_states[..., 16:32]
        obj_pos_rel = next_states[..., 32:35]
        obj_linvel = next_states[..., 41:44]
        obj_angvel = next_states[..., 44:47]
        obj_wz = obj_angvel[..., 2]

        dist_sq = obj_pos_rel.square().sum(dim = -1)
        dist = dist_sq.clamp(min = 1e-10).sqrt()
        drift_excess = F.relu(dist - 0.022).clamp(max = 0.07)
        obj_z = obj_pos_rel[..., 2] + self.obj_target_z
        centered = torch.exp(-dist_sq / (0.035 ** 2)) * torch.sigmoid((obj_z - 0.028) * 120.0)
        p_drop = cube_drop_termination(next_states, obj_target_z = self.obj_target_z)

        # Globally concave Z-rotation reward (linear below +5 rad/s, smoothly capped above, NO state multiplier):
        # by Jensen's inequality, any zero-net-rotation wiggle yields <= 0 rotation reward, while w_cap=5.0 avoids
        # penalizing natural +-4 rad/s contact chatter. Smooth palm-centering barrier gives BPTT a restoring
        # gradient before the cube slips off the edge (0 inside 22mm, -0.50 at 45mm, -1.76 at 65mm).
        w_cap = 5.0
        r_rot = 1.5 * (w_cap - F.softplus(w_cap - obj_wz, beta = 2.0))
        r_hold = (
            0.30 * centered
            - 12.0 * dist_sq
            - 950.0 * drift_excess.square()
            - 0.12 * obj_linvel.square().sum(dim = -1).clamp(max = 4.0)
            - 0.015 * obj_angvel[..., :2].square().sum(dim = -1).clamp(max = 16.0)
            - 24.0 * p_drop
        )
        r_reg = -0.05 * q_rel.square().mean(dim = -1) - 0.003 * dq.square().mean(dim = -1)

        if exists(actions):
            r_reg = r_reg - 0.015 * actions.square().mean(dim = -1)
            if actions.ndim == 3:
                pad_prev = past_actions[:, -1:] if (exists(past_actions) and past_actions.shape[1] >= 1) else actions[:, :1]
                a_seq = torch.cat((pad_prev, actions), dim = 1)
                da = a_seq[:, 1:] - a_seq[:, :-1]
                r_reg = r_reg - 0.04 * da.square().mean(dim = -1)
            elif exists(past_actions) and past_actions.ndim == 3 and past_actions.shape[1] >= 1:
                da = actions - past_actions[:, -1]
                r_reg = r_reg - 0.04 * da.square().mean(dim = -1)

        return (r_rot + r_hold + r_reg) * 0.25

# shared policy network

class AllegroHandActor(Module):
    def __init__(self, obs_window: int = 3, action_window: int = 2, dim_hidden: int = 256, depth: int = 3):
        super().__init__()
        self.dim_action = NUM_JOINTS
        self.obs_history = HistoryWindow(obs_window, DIM_OBS, pad_mode = 'replicate')
        self.action_history = HistoryWindow(action_window, NUM_JOINTS, lag = 1, pad_mode = 'zero')
        self.dim_in = obs_window * DIM_OBS + action_window * NUM_JOINTS
        self.net = NormedMLP(self.dim_in, *([dim_hidden] * depth), NUM_JOINTS, activation = SiLU())
        init.orthogonal_(self.net.layers[-1][0].weight, gain = 0.01)
        init.zeros_(self.net.layers[-1][0].bias)

    def forward(self, x: Tensor | tuple[Tensor, ...]) -> Tensor:
        x = torch.cat(x, dim = -1) if isinstance(x, (list, tuple)) else x
        pad = self.dim_in - size(x, '... [d]')
        return self.net(pad_right_at_dim(x, pad, dim = -1) if pad > 0 else x).tanh()

class AllegroDeployPolicy:
    def __init__(self, actor: AllegroHandActor, obs_normalizer, batch_size: int, device: torch.device, noise: float = 0.0):
        self.actor, self.obs_normalizer, self.noise = actor, obs_normalizer, noise
        self.obs_cache = None
        self.action_cache = actor.action_history.init_cache(batch_size, device = device)
        self.ar_noise = torch.zeros((batch_size, actor.dim_action), device = device)

    def __call__(self, state: Tensor, *, random: bool = False) -> Tensor:
        obs = self.obs_normalizer.normalize(state) if exists(self.obs_normalizer) else state
        obs_w, self.obs_cache = self.actor.obs_history.step(obs, self.obs_cache)
        past_act = self.actor.action_history.read(self.action_cache)

        rho = 0.85 if random else 0.82
        self.ar_noise = rho * self.ar_noise + math.sqrt(1.0 - rho * rho) * torch.randn_like(self.ar_noise)
        if random:
            action = (self.ar_noise * 0.50).clamp(-1.0, 1.0)
        else:
            feat = safe_cat((rearrange(obs_w, 'b w d -> b (w d)'), rearrange(past_act, 'b w d -> b (w d)')), dim = -1)
            action = (self.actor(feat) + self.ar_noise * self.noise).clamp(-1.0, 1.0)

        self.action_cache = self.actor.action_history.push(action, self.action_cache)
        return action

    def reset(self, done: Tensor):
        self.obs_cache = self.actor.obs_history.reset(self.obs_cache, done)
        self.action_cache = self.actor.action_history.reset(self.action_cache, done)
        self.ar_noise[done] = 0.0

# deterministic held-out evaluation & annotated MP4 / filmstrip rendering

MODE_META = dict(
    ppo = ('Pure PPO', (214, 39, 40)),
    supermimic = ('SuperMimic', (31, 119, 180)),
    supermimic_ppo = ('SuperMimic + PPO', (44, 160, 44)),
    cotrain = ('Co-Train PPO+WM', (148, 103, 189)),
)

@torch.no_grad()
def evaluate_allegro(
    model: mujoco.MjModel,
    obj_target_pos: np.ndarray,
    actor: AllegroHandActor,
    obs_normalizer,
    device: torch.device,
    *,
    reward_fn: InHandRotateReward,
    num_episodes: int = 16,
    horizon: int = HORIZON,
    render_path: Path | None = None,
    render_label: str = 'SuperMimic (6-DoF SE3)',
    render_accent: tuple[int, int, int] = (31, 119, 180),
) -> dict:
    envs = AllegroCubeEnvs(model, obj_target_pos, num_envs = num_episodes, horizon = horizon, seed = 99_000, reset_noise_scale = 0.0)
    yaws = np.linspace(0.0, 2.0 * math.pi, num_episodes, endpoint = False)
    envs.reset_all(clean = True, yaws = yaws)
    policy = AllegroDeployPolicy(actor, obs_normalizer, num_episodes, device, noise = 0.0)

    alive = np.ones(num_episodes, dtype = bool)
    dropped = np.zeros(num_episodes, dtype = bool)
    surv = np.zeros(num_episodes, dtype = np.int64)
    rot_rad = np.zeros(num_episodes, dtype = np.float64)

    pos_errs_mm, wz_list, da_sq = [], [], []
    ret_acc = np.zeros(num_episodes, dtype = np.float64)
    prev_act = None

    should_render = exists(render_path)
    qpos_hist = np.empty((horizon, num_episodes, model.nq), dtype = np.float64) if should_render else None
    rot_hist = np.empty((horizon, num_episodes), dtype = np.float64) if should_render else None
    ret_hist = np.empty((horizon, num_episodes), dtype = np.float64) if should_render else None
    drop_hist = np.zeros((horizon, num_episodes), dtype = bool) if should_render else None

    try:
        with temp_eval(actor):
            for step_idx in range(horizon):
                step_alive = alive.copy()
                if alive.any():
                    actions = policy(as_tensor(envs.states, device = device)).cpu().numpy()
                    if exists(prev_act):
                        da_sq.append(float(np.mean((actions[alive] - prev_act[alive]) ** 2)))
                    prev_act = actions.copy()

                    _, next_st, _, term, trunc, prev_acts_snap, dz_rad = envs.step(actions, auto_reset = False)

                    step_rews = reward_fn(
                        as_tensor(next_st, device = device),
                        actions = as_tensor(actions, device = device),
                        past_actions = as_tensor(prev_acts_snap, device = device),
                    ).cpu().numpy()
                    ret_acc[step_alive] += step_rews[step_alive]

                    for i in np.flatnonzero(step_alive):
                        rot_rad[i] += dz_rad[i]
                        pos_errs_mm.append(float(np.linalg.norm(next_st[i, 32:35])) * 1000.0)
                        wz_list.append(float(next_st[i, 46]))
                        surv[i] += 1
                        if term[i]:
                            dropped[i] = True
                            alive[i] = False
                        elif trunc[i]:
                            alive[i] = False

                if should_render:
                    for i in range(num_episodes):
                        qpos_hist[step_idx, i] = envs.datas[i].qpos if (step_alive[i] or step_idx == 0) else qpos_hist[step_idx - 1, i]
                    rot_hist[step_idx] = rot_rad
                    ret_hist[step_idx] = ret_acc
                    drop_hist[step_idx] = dropped
                elif not alive.any():
                    break
    finally:
        envs.close()

    mean_rot_rad = float(rot_rad.mean())
    mean_revs = mean_rot_rad / (2.0 * math.pi)

    if should_render:
        # Replay recorded qpos_hist of the best episode bit-exactly (zero MPS batch-size divergence)
        best_idx = int(np.argmax(ret_acc))
        best_yaw = float(yaws[best_idx])
        r_data = mujoco.MjData(model)
        renderer = mujoco.Renderer(model, height = 480, width = 480)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [obj_target_pos[0], obj_target_pos[1], obj_target_pos[2] + 0.008]
        cam.distance = 0.275
        cam.azimuth = 135
        cam.elevation = -46
        frames = []
        try:
            for step_idx in range(horizon):
                r_data.qpos[:] = qpos_hist[step_idx, best_idx]
                mujoco.mj_forward(model, r_data)
                renderer.update_scene(r_data, camera = cam)
                raw = renderer.render().copy()
                revs_cur = float(rot_hist[step_idx, best_idx]) / (2.0 * math.pi)
                r_ret = float(ret_hist[step_idx, best_idx])
                status = 'DROPPED' if bool(drop_hist[step_idx, best_idx]) else 'IN-HAND'
                header = f'{render_label} | mean {mean_revs:+.2f} rev'
                footer = f't={(step_idx+1)*STEP_DT:4.1f}s | {revs_cur:+.2f} rev ({revs_cur*360:+4.0f}d) | y{math.degrees(best_yaw):+4.0f} | r {r_ret:4.1f} | {status}'
                frames.append(annotate_frame(raw, header, footer, accent_rgb = render_accent))
        finally:
            renderer.close()
        if frames:
            render_path.parent.mkdir(parents = True, exist_ok = True)
            imageio.mimsave(render_path, frames, fps = CONTROL_HZ, codec = 'libx264', quality = 8, macro_block_size = 1)
            imageio.mimsave(render_path.with_suffix('.webp'), frames[::2], fps = CONTROL_HZ // 2, loop = 0, quality = 72, method = 4)
            idx = np.linspace(0, len(frames) - 1, min(6, len(frames)), dtype = int)
            imageio.imwrite(render_path.with_name(f'filmstrip_{render_path.stem}.png'), np.concatenate([frames[j] for j in idx], axis = 1))

    return dict(
        ev_return = float(ret_acc.mean()),
        ev_rot_rad = mean_rot_rad,
        ev_revs = mean_revs,
        ev_omega_z = float(np.mean(wz_list)) if wz_list else 0.0,
        ev_survival = float(surv.mean() / horizon),
        ev_pos_err_mm = float(np.mean(pos_errs_mm)) if pos_errs_mm else 0.0,
        ev_da_rms = float(math.sqrt(np.mean(da_sq))) if da_sq else 0.0,
    )

def format_eval(ev: dict) -> str:
    return (
        f'ret {ev["ev_return"]:6.1f} | revs {ev["ev_revs"]:+.2f} ({ev["ev_rot_rad"]:+5.1f}rad) | '
        f'wz {ev["ev_omega_z"]:+.2f} | surv {ev["ev_survival"]*100:4.0f}% | '
        f'drift {ev["ev_pos_err_mm"]:4.1f}mm | da {ev["ev_da_rms"]:.2f}'
    )

def save_run_plot(history: list[dict], out_path: Path, title: str):
    if len(history) < 2:
        return
    fig, axes = plt.subplots(2, 2, figsize = (11.5, 7.2), dpi = 150)

    def color_segments(ax, key, ylabel, plot_title, scale = 1.0):
        phase_style = dict(
            supermimic = ('SuperMimic (WM+BPTT)', '#1f77b4', None),
            ppo = ('PPO Grounding', '#d62728', '#d62728'),
            cotrain = ('Co-Train PPO + PCGrad(WM)', '#9467bd', None),
        )
        segs = []
        for h in history:
            p = h.get('phase', 'supermimic')
            if not segs or segs[-1][0] != p:
                seg = [segs[-1][1][-1], h] if segs else [h]
                segs.append((p, seg))
            else:
                segs[-1][1].append(h)
        seen = set()
        for p, seg in segs:
            name, color, shade = phase_style.get(p, (p, '#2ca02c', '#2ca02c'))
            lbl = None if p in seen else name
            seen.add(p)
            ax.plot(
                [h['env_steps'] / 1000.0 for h in seg],
                [h[key] * scale for h in seg],
                '-o', ms = 2.8, lw = 1.8,
                color = color,
                label = lbl,
            )
            if exists(shade) and len(segs) > 1:
                ax.axvspan(seg[0]['env_steps'] / 1000.0, seg[-1]['env_steps'] / 1000.0, color = shade, alpha = 0.08)
        ax.set(title = plot_title, xlabel = 'Env Steps (k)', ylabel = ylabel)
        ax.grid(alpha = 0.3)
        ax.legend(fontsize = 8)

    color_segments(axes[0, 0], 'ev_return', 'Undiscounted Return', 'Episode Return (8s, 6-DoF SE3)')
    color_segments(axes[0, 1], 'ev_revs', 'Full Revolutions', 'Net World-Z Cube Revolutions (8s)')
    color_segments(axes[1, 0], 'ev_survival', 'Survival %', '3D In-Hand Survival %', scale = 100.0)
    axes[1, 0].set_ylim(-5, 105)
    color_segments(axes[1, 1], 'ev_omega_z', 'rad / s', 'Mean World-Z Angular Velocity (rad/s)')

    fig.suptitle(title, fontsize = 12, fontweight = 'bold')
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches = 'tight')
    plt.close(fig)

# unified training entrypoint

def train(
    mode: str = 'cotrain',
    out_dir: str = './results_allegro_se3',
    seed: int = 42,
    total_env_steps: int = 1_400_000,
    num_envs: int = 64,
    obs_window: int = 3,
    action_window: int = 2,
    resume_ckpt: str | None = None,
    resume_refill_steps: int = 256,
    # world model & imagination
    wm_width: int = 768,
    wm_depth: int = 3,
    num_wm_members: int = 3,
    epistemic_penalty_weight: float = 1.0,
    wm_horizon: int = 8,
    imag_horizon: int = 8,
    batch_size: int = 256,
    warmup_wm_updates: int = 220,
    wm_weight_decay: float = 2e-2,
    # PPO & co-trained PPO + PCGrad(WM-BPTT)
    ppo_rollout_steps: int = 128,
    ppo_lr: float = 2.0e-4,
    ppo_critic_lr: float = 5e-4,
    ppo_init_std: float = 0.30,
    ppo_epochs: int = 4,
    ppo_minibatch_size: int = 512,
    ppo_entropy_weight: float = 1e-3,
    cotrain_warmup_iters: int = 3,
    cotrain_wm_updates: int = 16,
    cotrain_bptt_steps: int = 6,
    cotrain_bptt_lr: float = 2.0e-4,
    cotrain_kl_weight: float = 0.25,
    cotrain_pcgrad: bool = True,
    cotrain_polish_return: float | None = 80.0,
    cotrain_bptt_stop_frac: float | None = None,
    polish_method: str = 'ppo',
    polish_lr: float = 4.0e-5,
    polish_std: float = 0.22,
    # SuperMimic / alternating 80/20 baseline
    warmup_steps: int = 320,
    collect_steps: int = 64,
    wm_updates: int = 14,
    policy_updates: int = 5,
    critic_updates: int = 4,
    actor_lr: float = 2.5e-4,
    actor_lr_end: float = 4.0e-5,
    sm_kl_weight: float = 0.30,
    risk_aversion: float = 0.25,
    ema_beta: float = 0.95,
    sm_init_steps: int = 65_536,
    sm_cycle_steps: int = 65_536,
    ppo_burst_iters: int = 2,
    ppo_burst_lr: float = 1.5e-4,
    ppo_burst_init_std: float = 0.20,
    ppo_burst_min_std: float = 0.08,
    # logging & rendering
    eval_every_steps: int = 40_000,
    save_video: bool = True,
    device: str | None = None,
):
    assert mode in ('ppo', 'supermimic', 'supermimic_ppo', 'cotrain'), f'unknown mode: {mode}'
    dev = select_device(device)
    torch.manual_seed(seed)
    np.random.seed(seed)

    out_path = Path(out_dir)
    out_path.mkdir(parents = True, exist_ok = True)

    mj_model, obj_target_pos = build_allegro_cube_model(ensure_allegro_mjcf())
    train_envs = AllegroCubeEnvs(mj_model, obj_target_pos, num_envs = num_envs, horizon = HORIZON, seed = seed)

    actor = AllegroHandActor(obs_window = obs_window, action_window = action_window).to(dev)
    ema_actor = EMA(actor, beta = ema_beta, include_online_model = False, update_after_step = 0, update_every = 1).to(dev)

    def make_wm():
        hdims = tuple([wm_width] * wm_depth)
        return WorldModel(
            dim_state = DIM_STATE,
            dim_action = NUM_JOINTS,
            dim_sim_context = 0,
            dim_hiddens = hdims,
            activation = SiLU(),
            normed_mlp = True,
            pred_residual_state = True,
            pred_terminal = True,
            terminal_loss_weight = 1.5,
            num_contacts = NUM_CONTACTS,
            contact_loss_weight = 0.1,
            rollout_loss_decay = 0.94,
            state_noise_scale = 0.015,
            state_normalizer = True,
        )

    if num_wm_members > 1 and mode != 'ppo':
        world_model = WorldModelEnsemble(make_wm, num_members = num_wm_members, rollout_mode = 'mean').to(dev)
        shared_state_norm = world_model.members[0].state_normalizer
        world_model.state_normalizer = shared_state_norm
    else:
        world_model = make_wm().to(dev)
        shared_state_norm = world_model.state_normalizer

    critic = Critic(
        dim_state = DIM_STATE,
        dim_goal = 0,
        dim_sim_context = 0,
        dim_hiddens = (256, 256),
        activation = SiLU(),
        normed_mlp = True,
        state_normalizer = shared_state_norm,
        state_noise_scale = 0.02 if mode in ('supermimic_ppo', 'cotrain') else 0.0,
    ).to(dev)

    reward_fn = InHandRotateReward(obj_target_z = float(obj_target_pos[2])).to(dev)
    term_fn = lambda s, ref = None: cube_drop_termination(s, ref, obj_target_z = float(obj_target_pos[2]))

    supermimic = SuperMimic(
        actor = actor,
        world_model = world_model,
        critic = critic,
        use_ema_critic = True,
        critic_ema_decay = 0.99,
        obs_history = actor.obs_history,
        action_history = actor.action_history,
        obs_normalizer = True,
        reward_fn = reward_fn,
        termination_fn = term_fn,
        epistemic_penalty_weight = epistemic_penalty_weight if (num_wm_members > 1 and mode != 'ppo') else 0.0,
        discount_factor = 0.99,
        observation_noise_scale = 0.01 if mode != 'ppo' else None,
        use_median_grad_clip = True,
        risk_aversion = risk_aversion,
    ).to(dev)

    history: list[dict] = []
    total_steps = 0
    cycle = 0
    elapsed_offset_s = 0.0
    next_eval_step = 0
    t0 = time.perf_counter()
    best_return = -float('inf')
    best_revs = -float('inf')
    last_live_video_step = -1
    ckpt_path = out_path / f'allegro_{mode}_best.pt'
    best_revs_ckpt_path = out_path / f'allegro_{mode}_best_revs.pt'
    last_ckpt_path = out_path / f'allegro_{mode}_last.pt'
    wm_loss = 0.0
    resumed_action_std: float | None = None

    def cosine_interp(start: float, end: float, progress: float) -> float:
        p = min(1.0, max(0.0, progress))
        return end + 0.5 * (start - end) * (1.0 + math.cos(math.pi * p))

    # Optional full-state checkpoint resume (supports explicit path or 'auto' -> out_dir/allegro_<mode>_last.pt)
    resume_path: Path | None = None
    if exists(resume_ckpt):
        cand = last_ckpt_path if str(resume_ckpt) == 'auto' else Path(str(resume_ckpt))
        if cand.exists():
            resume_path = cand
        elif str(resume_ckpt) != 'auto':
            raise FileNotFoundError(f'resume_ckpt not found: {cand}')

    resumed = False
    if exists(resume_path):
        rckpt = torch.load(resume_path, map_location = dev, weights_only = False)
        actor.load_state_dict(rckpt['actor'])
        ema_actor.ema_model.load_state_dict(rckpt['actor'] if mode in ('ppo', 'cotrain') else rckpt.get('ema_actor', rckpt['actor']))
        if 'obs_normalizer' in rckpt:
            supermimic.obs_normalizer.load_state_dict(rckpt['obs_normalizer'])
        if 'world_model' in rckpt and mode != 'ppo':
            try:
                world_model.load_state_dict(rckpt['world_model'])
            except RuntimeError as e:
                print(f'[RESUME WARN] world_model shape mismatch ({e}); keeping fresh ensemble.', flush = True)
        if 'state_normalizer' in rckpt:
            try:
                shared_state_norm.load_state_dict(rckpt['state_normalizer'])
            except RuntimeError:
                pass
        if 'critic' in rckpt:
            critic.load_state_dict(rckpt['critic'])
        if 'ema_critic' in rckpt and exists(supermimic.ema_critic):
            supermimic.ema_critic.load_state_dict(rckpt['ema_critic'])
        else:
            supermimic.sync_ema_critic()
        history = list(rckpt.get('history', []))
        total_steps = int(rckpt.get('total_steps', history[-1]['env_steps'] if history else 0))
        elapsed_offset_s = float(rckpt.get('elapsed_offset_s', history[-1]['elapsed_s'] if history else 0.0))
        cycle = int(rckpt.get('cycle', history[-1].get('cycle', 0) if history else 0))
        wm_loss = float(history[-1].get('wm_loss', 0.0)) if history else 0.0
        best_return = float(rckpt.get('best_return', max((h['ev_return'] for h in history), default = -float('inf'))))
        best_revs = float(rckpt.get('best_revs', max((h['ev_revs'] for h in history if h.get('ev_survival', 0.0) >= 0.70), default = -float('inf'))))
        resumed_action_std = rckpt.get('po_action_std', None)
        if not exists(resumed_action_std) and history:
            for h in reversed(history):
                if 'action_std' in h:
                    resumed_action_std = float(h['action_std'])
                    break
        if total_steps > 0 and mode not in ('ppo', 'cotrain'):
            supermimic.obs_normalizer.freeze()
        next_eval_step = ((total_steps // eval_every_steps) + 1) * eval_every_steps
        last_live_video_step = total_steps
        resumed = True
        print(
            f'[RESUMED {mode} s{seed}] from {resume_path} | steps={total_steps:,} -> target={total_env_steps:,} | '
            f'cycle={cycle} | best_ret={best_return:.1f} | best_revs={best_revs:+.2f} | hist={len(history)} pts',
            flush = True,
        )

    def save_ckpt(eval_actor: Module, path: Path = ckpt_path, extra: dict = dict()):
        payload_ckpt = dict(
            mode = mode,
            seed = seed,
            total_steps = int(total_steps),
            elapsed_offset_s = round(elapsed_offset_s + (time.perf_counter() - t0), 2),
            cycle = int(cycle),
            best_return = float(best_return),
            best_revs = float(best_revs),
            actor = eval_actor.state_dict(),
            ema_actor = ema_actor.ema_model.state_dict(),
            obs_normalizer = supermimic.obs_normalizer.state_dict(),
            critic = critic.state_dict(),
            ema_critic = supermimic.ema_critic.state_dict() if exists(supermimic.ema_critic) else None,
            world_model = world_model.state_dict(),
            state_normalizer = shared_state_norm.state_dict(),
            obj_target_pos = obj_target_pos,
            history = history,
            **extra,
        )
        torch.save(payload_ckpt, path)

    if resumed and not ckpt_path.exists():
        save_ckpt(actor if mode in ('ppo', 'cotrain') else ema_actor.ema_model, ckpt_path)

    def maybe_eval(phase: str, eval_actor: Module, *, cycle: int = 1, force: bool = False, extra_stats: dict = dict()):
        nonlocal next_eval_step, best_return, best_revs, last_live_video_step
        if not force and total_steps < next_eval_step:
            return None
        ev = evaluate_allegro(mj_model, obj_target_pos, eval_actor, supermimic.obs_normalizer, dev, reward_fn = reward_fn)
        elapsed = elapsed_offset_s + (time.perf_counter() - t0)
        entry = dict(
            mode = mode,
            seed = seed,
            phase = phase,
            cycle = cycle,
            env_steps = int(total_steps),
            elapsed_s = round(elapsed, 2),
            wm_loss = round(float(wm_loss), 5),
            **extra_stats,
            **ev,
        )
        history.append(entry)
        extra_str = ''
        if 'critic_ev' in extra_stats:
            ct_part = f' cos {extra_stats["wm_cos"]:+.2f} p {extra_stats["wm_proj"]*100:.0f}%' if 'wm_cos' in extra_stats else ''
            extra_str = f' | std {extra_stats["action_std"]:.3f} R2 {extra_stats["critic_ev"]:.2f} lr {extra_stats["max_abs_log_ratio"]:.2f}{ct_part}'
        elif 'imag_wz' in extra_stats:
            unc_part = f' unc {extra_stats["ep_unc"]:.4f}' if 'ep_unc' in extra_stats else ''
            extra_str = f' | imag_wz {extra_stats["imag_wz"]:+.2f}{unc_part}'
        print(f'[{mode} s{seed} | {phase:10s} c{cycle:2d}] steps {total_steps:7d} | {format_eval(ev)} | wm {wm_loss:.4f}{extra_str} | {elapsed:6.1f}s', flush = True)
        if ev['ev_return'] > best_return:
            best_return = ev['ev_return']
            save_ckpt(eval_actor, ckpt_path, extra = dict(best = ev))
        new_rev_high = (ev['ev_survival'] >= 0.70 and ev['ev_revs'] > best_revs + 0.05)
        periodic_snap = (total_steps > 0 and (last_live_video_step < 0 or total_steps - last_live_video_step >= 250_000))
        if new_rev_high:
            best_revs = ev['ev_revs']
            save_ckpt(eval_actor, best_revs_ckpt_path, extra = dict(best_revs_ev = ev))
        if save_video and total_steps > 0 and (new_rev_high or periodic_snap):
            last_live_video_step = total_steps
            label, accent = MODE_META[mode]
            evaluate_allegro(
                mj_model, obj_target_pos, eval_actor, supermimic.obs_normalizer, dev,
                reward_fn = reward_fn,
                render_path = out_path / f'allegro_{mode}_live.mp4',
                render_label = f'{label} ({total_steps//1000}k)',
                render_accent = accent,
            )
        if not force:
            while next_eval_step <= total_steps:
                next_eval_step += eval_every_steps
        return ev

    def get_state():
        return train_envs.states

    def step_env(actions: Tensor):
        nonlocal total_steps
        act_np = actions.cpu().numpy()
        _, next_s, next_c, term, trunc, prev_acts_snap, _ = train_envs.step(act_np, auto_reset = True)
        with torch.no_grad():
            rew = reward_fn(
                as_tensor(next_s, device = dev),
                actions = as_tensor(act_np, device = dev),
                past_actions = as_tensor(prev_acts_snap, device = dev),
            )
        total_steps += num_envs
        return next_s, rew, term, trunc, dict(contacts = next_c)

    def store_rollout_to_buffer(buf: StreamReplayBuffer, rollout, *, store_reward: bool = False):
        s, a, ns = (t.detach().cpu().numpy() for t in (rollout.states, rollout.env_actions, rollout.next_states))
        c = rollout.contacts.detach().cpu().numpy() if exists(rollout.contacts) else np.zeros((*s.shape[:2], NUM_CONTACTS), dtype = np.float32)
        term = rollout.terminated.detach().cpu().numpy()
        done = term | (rollout.truncated.detach().cpu().numpy() if exists(rollout.truncated) else False)
        tot_np = rollout.rewards.detach().cpu().numpy() if store_reward else None
        is_real = np.ones(s.shape[0], dtype = bool)
        for t in range(s.shape[1]):
            kw = dict(
                state = s[:, t],
                action = a[:, t],
                next_state = ns[:, t],
                contacts = c[:, t],
                terminal = term[:, t].astype(np.float32),
                is_real = is_real,
                end_episodes = done[:, t],
            )
            if store_reward:
                kw['total_rew'] = tot_np[:, t].astype(np.float32)
            buf.store_steps(**kw)

    def save_progress(eval_actor: Module, extra: dict = dict()):
        save_ckpt(eval_actor, last_ckpt_path, extra = extra)
        save_run_plot(history, out_path / 'convergence.png', title = f'6-DoF SE(3) Allegro In-Hand Rotation — {mode} (seed {seed})')
        (out_path / 'metrics.json').write_text(json.dumps(dict(
            mode = mode,
            seed = seed,
            total_env_steps = int(total_steps),
            total_s = round(elapsed_offset_s + time.perf_counter() - t0, 2),
            history = history,
        ), indent = 2))

    # on-policy arms: pure PPO and co-trained PPO + PCGrad(WM-BPTT)

    if mode in ('ppo', 'cotrain'):
        is_cotrain = (mode == 'cotrain')
        cotrain_kw = dict()
        wm_trainer = None
        buffer = None
        recent_mix = [(0.60, dict(max_age = 60_000)), (0.40, dict())]

        remaining_steps = max(0, total_env_steps - total_steps)
        num_iters = math.ceil(remaining_steps / (num_envs * ppo_rollout_steps)) if remaining_steps > 0 else 0
        progress = total_steps / max(1, total_env_steps)
        ppo_lr_end = ppo_lr * (0.15 if is_cotrain else 0.10)
        start_ppo_lr = cosine_interp(ppo_lr, ppo_lr_end, progress)
        start_ppo_std = float(resumed_action_std) if (resumed and exists(resumed_action_std)) else ppo_init_std

        if is_cotrain:
            buffer = StreamReplayBuffer(
                num_streams = num_envs,
                capacity = min(500_000, max(250_000, total_env_steps)),
                fields = dict(
                    state = ('float', DIM_STATE),
                    action = ('float', NUM_JOINTS),
                    next_state = ('float', DIM_STATE),
                    contacts = ('float', NUM_CONTACTS),
                    terminal = 'float',
                    is_real = ('bool', (), False),
                ),
            )
            real_only = dict(is_real = True)
            seed_horizon = max(obs_window, action_window + 1)

            def sample_wm_replay(bs: int, h: int):
                return buffer.sample(
                    bs, horizon = h,
                    to_named_tuple = ('state', 'action', 'next_state', 'contacts', 'terminal'),
                    mixture = recent_mix, fallback_on_empty = True, device = dev,
                )

            def sample_bptt_seed(bs: int):
                return buffer.sample(
                    bs, horizon = seed_horizon,
                    filter_fields = real_only, window_filter_mode = 'all',
                    max_age = 32_000, fallback_on_empty = True,
                    to_named_tuple = ('state', 'action'), device = dev,
                )

            wm_trainer = WorldModelTrainer(
                world_model,
                lr = cosine_interp(5e-4, 8e-5, progress),
                weight_decay = wm_weight_decay,
                lr_end = 8e-5,
                total_steps = (0 if resumed else warmup_wm_updates) + max(1, num_iters) * cotrain_wm_updates,
            )
            bptt_lr_end = cotrain_bptt_lr * 0.20
            cotrain_kw = dict(
                world_model_trainer = wm_trainer if resumed else None,
                world_model_horizon = wm_horizon,
                world_model_updates = cotrain_wm_updates,
                world_model_batch_size = batch_size,
                world_model_replay_fn = sample_wm_replay,
                world_model_replay_ratio = 1.0,
                bptt_updates = cotrain_bptt_steps,
                bptt_horizon = imag_horizon,
                bptt_batch_size = batch_size,
                bptt_lr = cosine_interp(cotrain_bptt_lr, bptt_lr_end, progress),
                bptt_lr_end = bptt_lr_end,
                bptt_kl_weight = cotrain_kl_weight,
                bptt_pcgrad = cotrain_pcgrad,
                bptt_warmup_steps = 0 if resumed else max(0, cotrain_warmup_iters - 2),
                bptt_seed_fn = sample_bptt_seed,
                bptt_actor_loss_kwargs = dict(risk_aversion = 0.0),
                on_rollout = lambda r: store_rollout_to_buffer(buffer, r),
            )

        if not resumed:
            supermimic.obs_normalizer.init_stats(as_tensor(train_envs.states, device = dev))
            shared_state_norm.init_stats(as_tensor(train_envs.states, device = dev))
            maybe_eval(mode, actor, force = True)
            next_eval_step = eval_every_steps

        po = supermimic.policy_optimizer(
            method = 'ppo',
            lr = start_ppo_lr,
            lr_end = ppo_lr_end,
            total_steps = max(1, num_iters),
            critic_lr = ppo_critic_lr,
            init_action_std = start_ppo_std,
            min_action_std = 0.04 if is_cotrain else 0.03,
            max_action_std = 0.35 if is_cotrain else 0.60,
            action_clip = (-1.0, 1.0),
            per_action_dim = True,
            entropy_weight = ppo_entropy_weight,
            epochs = ppo_epochs,
            minibatch_size = ppo_minibatch_size,
            sync_ema_critic = is_cotrain,
            **cotrain_kw,
        )

        last_po_std = start_ppo_std
        polishing = False
        polish_step_trigger = int(cotrain_bptt_stop_frac * total_env_steps) if (is_cotrain and exists(cotrain_bptt_stop_frac) and 0.0 < cotrain_bptt_stop_frac < 1.0) else None
        for it in range(1, num_iters + 1):
            hit_spike = exists(cotrain_polish_return) and best_return >= cotrain_polish_return
            hit_step = exists(polish_step_trigger) and total_steps >= polish_step_trigger
            if is_cotrain and not polishing and (hit_spike or hit_step):
                polishing = True
                if ckpt_path.exists():
                    best_ck = torch.load(ckpt_path, map_location = dev, weights_only = False)
                    actor.load_state_dict(best_ck['actor'])
                    if 'critic' in best_ck:
                        critic.load_state_dict(best_ck['critic'])
                po.bptt_updates = 0
                po.world_model_trainer = None
                po.on_rollout = None
                po.sync_ema_critic = False
                po.method = polish_method
                po.eps_clip = 0.12
                po.epochs = 3
                po.entropy_weight = 1e-4
                rem_polish_iters = max(1, math.ceil((total_env_steps - total_steps) / (num_envs * ppo_rollout_steps)))
                po.enter_phase(
                    lr = polish_lr,
                    lr_end = polish_lr * 0.20,
                    total_steps = rem_polish_iters,
                    action_std = polish_std,
                    reset_actor_optimizer = True,
                    reset_critic_optimizer = False,
                )
                train_envs.reset_all()
                po.warmup_critic(get_state, step_env, ppo_rollout_steps, num_rollouts = 3, min_rollouts = 2, target_ev = 0.88, verbose = False)
                print(f'[cotrain s{seed} | -> {polish_method.upper()} polish] steps={total_steps:,} | best_ret={best_return:.1f} | lr={polish_lr:.1e} std={polish_std:.2f}', flush = True)
                maybe_eval(polish_method, actor, force = True)

            rollout = po.collect(get_state, step_env, ppo_rollout_steps)

            if it == 1 and not resumed:
                flat_s = rearrange(rollout.states, 'b t d -> (b t) d')
                supermimic.obs_normalizer.update(flat_s)
                shared_state_norm.update(flat_s)
                stats = po.update(rollout, critic_only = True)
                if is_cotrain:
                    po.sync_target_critic()
                extra = dict(action_std = round(stats.action_std, 4), critic_ev = round(stats.critic_ev, 4), max_abs_log_ratio = round(stats.max_abs_log_ratio, 4))
                maybe_eval(mode, actor, force = (it == num_iters), extra_stats = extra)
                continue

            if total_steps <= total_env_steps * 0.25:
                flat_s = rearrange(rollout.states, 'b t d -> (b t) d')
                supermimic.obs_normalizer.update(flat_s)
                shared_state_norm.update(flat_s)

            if is_cotrain and not polishing and not resumed and it == cotrain_warmup_iters:
                wm_loss = wm_trainer.fit(
                    buffer, warmup_wm_updates,
                    batch_size = batch_size, horizon = wm_horizon,
                    fields = ('state', 'action', 'next_state', 'contacts', 'terminal'),
                    sample_kwargs = dict(mixture = recent_mix, fallback_on_empty = True),
                )
                po.world_model_trainer = wm_trainer
                print(f'[cotrain s{seed} | WM ({num_wm_members}x{wm_width}x{wm_depth}) warmup] steps={total_steps} | loss={wm_loss:.4f} | t={time.perf_counter()-t0:.1f}s', flush = True)

            stats = po.update(rollout)
            if stats.wm_loss > 0.0:
                wm_loss = stats.wm_loss
            last_po_std = float(stats.action_std)

            extra = dict(
                action_std = round(stats.action_std, 4),
                critic_ev = round(stats.critic_ev, 4),
                max_abs_log_ratio = round(stats.max_abs_log_ratio, 4),
            )
            if is_cotrain and not polishing and cotrain_bptt_steps > 0 and (resumed or it >= cotrain_warmup_iters):
                extra['wm_cos'] = round(stats.bptt_cos, 3)
                extra['wm_proj'] = round(stats.bptt_proj_frac, 2)

            cur_phase = polish_method if polishing else mode
            maybe_eval(cur_phase, actor, force = (it == num_iters or total_steps >= total_env_steps), extra_stats = extra)
            if it % 10 == 0:
                save_progress(actor, extra = dict(po_action_std = last_po_std))
            if total_steps >= total_env_steps:
                break

    # pure SuperMimic & alternating 80/20 SuperMimic + PPO arms

    else:
        alternating = (mode == 'supermimic_ppo')
        buffer = StreamReplayBuffer(
            num_streams = num_envs,
            capacity = min(500_000, max(250_000, total_env_steps)),
            fields = dict(
                state = ('float', DIM_STATE),
                action = ('float', NUM_JOINTS),
                next_state = ('float', DIM_STATE),
                total_rew = 'float',
                contacts = ('float', NUM_CONTACTS),
                terminal = 'float',
                is_real = ('bool', (), False),
            ),
        )
        real_only = dict(is_real = True)
        recent_mix = [(0.60, dict(max_age = 60_000)), (0.40, dict())]
        wm_fit_kwargs = dict(
            batch_size = batch_size,
            horizon = wm_horizon,
            fields = ('state', 'action', 'next_state', 'contacts', 'terminal'),
            sample_kwargs = dict(mixture = recent_mix, fallback_on_empty = True),
        )

        rem_steps = max(1, total_env_steps - total_steps)
        wm_lr_start = cosine_interp(5e-4, 8e-5, total_steps / max(1, total_env_steps))
        est_wm_updates = (0 if resumed else warmup_wm_updates) + max(1, rem_steps // (num_envs * collect_steps)) * wm_updates
        wm_trainer = WorldModelTrainer(
            world_model,
            lr = wm_lr_start,
            weight_decay = wm_weight_decay,
            lr_end = 8e-5,
            total_steps = est_wm_updates,
        )
        critic_opt = AdamW(critic.parameters(), lr = 3e-4, weight_decay = 1e-5)
        deploy = AllegroDeployPolicy(actor, supermimic.obs_normalizer, num_envs, dev, noise = 0.20)
        seed_horizon = max(obs_window, action_window + 1)
        is_real_vec = np.ones(num_envs, dtype = bool)

        def collect_rollout(n_steps: int, *, random: bool = False, noise: float = 0.18, init_norm: bool = False):
            nonlocal total_steps
            deploy.noise = noise
            n_drops = 0
            n_eps = 0
            with temp_eval(actor), torch.no_grad():
                for _ in range(n_steps):
                    cur_s = train_envs.states.copy()
                    if init_norm and not random:
                        supermimic.obs_normalizer.init_stats(as_tensor(cur_s, device = dev))
                    act_np = deploy(as_tensor(cur_s, device = dev), random = random).cpu().numpy()
                    _, next_s, next_c, term, trunc, prev_acts_snap, _ = train_envs.step(act_np, auto_reset = True)
                    tot_np = reward_fn(
                        as_tensor(next_s, device = dev),
                        actions = as_tensor(act_np, device = dev),
                        past_actions = as_tensor(prev_acts_snap, device = dev),
                    ).cpu().numpy()
                    done = term | trunc
                    buffer.store_steps(
                        state = cur_s,
                        action = act_np.astype(np.float32),
                        next_state = next_s,
                        total_rew = tot_np.astype(np.float32),
                        contacts = next_c,
                        terminal = term.astype(np.float32),
                        is_real = is_real_vec,
                        end_episodes = done,
                    )
                    n_drops += int(term.sum())
                    n_eps += int(done.sum())
                    total_steps += num_envs
                    if done.any():
                        deploy.reset(as_tensor(done, device = dev))
            return 1.0 - (n_drops / max(1, n_eps))

        def sample_wm_replay(bs: int, h: int):
            return buffer.sample(bs, horizon = h, to_named_tuple = ('state', 'action', 'next_state', 'contacts', 'terminal'), mixture = recent_mix, fallback_on_empty = True, device = dev)

        def run_critic_updates(n_updates: int, max_age: int):
            critic.train()
            for _ in range(n_updates):
                rb = buffer.sample(batch_size, horizon = 24, max_age = max_age, fallback_on_empty = True, to_named_tuple = ('state', 'next_state', 'total_rew', 'terminal'), device = dev)
                c_loss = supermimic.critic_loss(torch.cat((rb.state, rb.next_state[:, -1:]), dim = 1), rb.total_rew, pred_terminal = rb.terminal, lam = 0.95)
                critic_opt.zero_grad()
                c_loss.backward()
                clip_grad_norm_(critic.parameters(), 1.0)
                critic_opt.step()
                supermimic.update_ema()

        po = None
        def ensure_po():
            nonlocal po
            if not exists(po):
                po = supermimic.policy_optimizer(
                    method = 'ppo',
                    lr = ppo_burst_lr,
                    lr_end = ppo_burst_lr * 0.25,
                    total_steps = max(1, ppo_burst_iters),
                    critic_lr = 3e-4,
                    init_action_std = ppo_burst_init_std,
                    min_action_std = 0.025,
                    max_action_std = 0.35,
                    action_clip = (-1.0, 1.0),
                    per_action_dim = True,
                    entropy_weight = 2e-4,
                    epochs = ppo_epochs,
                    minibatch_size = ppo_minibatch_size,
                    world_model_trainer = wm_trainer,
                    world_model_horizon = wm_horizon,
                    world_model_updates = wm_updates,
                    world_model_batch_size = batch_size,
                    world_model_replay_fn = sample_wm_replay,
                    world_model_replay_ratio = 1.0,
                    on_rollout = lambda r: store_rollout_to_buffer(buffer, r, store_reward = True),
                    sync_ema_critic = True,
                )
            return po

        if not resumed:
            supermimic.obs_normalizer.init_stats(as_tensor(train_envs.states, device = dev))
            maybe_eval('supermimic', actor, cycle = 1, force = True)
            next_eval_step = eval_every_steps

            collect_rollout(warmup_steps, random = True, noise = 0.20)
            supermimic.obs_normalizer.update(
                buffer.sample(min(4096, total_steps), filter_fields = real_only, fields = ('state',), device = dev)['state']
            )
            wm_loss = wm_trainer.fit(buffer, warmup_wm_updates, **wm_fit_kwargs)
            print(f'[{mode} s{seed} | WM ({num_wm_members}x{wm_width}x{wm_depth}) warmup] steps={total_steps} | loss={wm_loss:.4f} | t={time.perf_counter()-t0:.1f}s', flush = True)
        else:
            refill_n = min(resume_refill_steps, max(32, (total_env_steps - total_steps) // max(1, num_envs)))
            if total_steps < total_env_steps and refill_n > 0:
                refill_surv = collect_rollout(refill_n, random = False, noise = 0.12)
                wm_loss = wm_trainer.fit(buffer, 24, **wm_fit_kwargs)
                run_critic_updates(32, max_age = 60_000)
                print(f'[{mode} s{seed} | RESUME refill] steps={total_steps:,} | refill_surv={refill_surv*100:.0f}% | wm={wm_loss:.4f} | t={elapsed_offset_s + time.perf_counter()-t0:.1f}s', flush = True)

        while total_steps < total_env_steps:
            cycle += 1
            is_first_cycle = (cycle == 1)
            is_continuation = not is_first_cycle

            # ---- Phase A: SuperMimic Pessimistic World-Model BPTT (80% of steps) ----
            if not alternating:
                phase_step_budget = total_env_steps - total_steps
                sm_iters = max(1, math.ceil(phase_step_budget / (num_envs * collect_steps)))
            else:
                target_sm_steps = sm_init_steps if is_first_cycle else sm_cycle_steps
                phase_step_budget = min(target_sm_steps, total_env_steps - total_steps)
                sm_iters = max(1, phase_step_budget // (num_envs * collect_steps))

            base_lr_now = cosine_interp(actor_lr, actor_lr_end, total_steps / max(1, total_env_steps))
            if is_continuation:
                supermimic.obs_normalizer.freeze()
                supermimic.sync_ema_critic()
                ema_actor.ema_model.load_state_dict(actor.state_dict())
                train_envs.reset_all()
                deploy.reset(torch.ones(num_envs, dtype = torch.bool, device = dev))
                cur_actor_lr = base_lr_now * 0.80
                cur_kl_weight = sm_kl_weight if alternating else 0.0
                lr_warmup_steps = min(8, sm_iters * policy_updates)
                if alternating:
                    ensure_po()
            else:
                cur_actor_lr = base_lr_now
                cur_kl_weight = 0.0
                lr_warmup_steps = 0

            actor_opt = AdamW(actor.parameters(), lr = cur_actor_lr, betas = (0.9, 0.95), weight_decay = 1e-5)
            actor_sched = CosineAnnealingLR(
                actor_opt,
                T_max = max(1, sm_iters * policy_updates - lr_warmup_steps),
                eta_min = cur_actor_lr * (0.40 if is_continuation else 0.25),
            )

            sm_step_num = 0
            for it in range(1, sm_iters + 1):
                frac = (it - 1) / max(1, sm_iters - 1)
                prog_now = total_steps / max(1, total_env_steps)
                col_noise = cosine_interp(0.18, 0.06, prog_now) if is_continuation else (0.22 + (0.08 - 0.22) * frac)
                collect_rollout(collect_steps, noise = col_noise, init_norm = is_first_cycle)

                wm_loss = wm_trainer.fit(buffer, wm_updates, **wm_fit_kwargs)

                actor.train()
                critic.train()
                cur_risk = (0.0 if is_continuation else risk_aversion * 0.5 * (1.0 + math.cos(math.pi * frac))) if risk_aversion != 0.0 else 0.0

                for _ in range(policy_updates):
                    sm_step_num += 1
                    if lr_warmup_steps > 0 and sm_step_num <= lr_warmup_steps:
                        for pg in actor_opt.param_groups:
                            pg['lr'] = cur_actor_lr * (sm_step_num / lr_warmup_steps)

                    if is_continuation:
                        sb = buffer.sample(batch_size, horizon = seed_horizon, filter_fields = real_only, window_filter_mode = 'all', max_age = 45_000, fallback_on_empty = True, to_named_tuple = ('state', 'action'), device = dev)
                    else:
                        sb = buffer.sample(batch_size, horizon = seed_horizon, filter_fields = real_only, window_filter_mode = 'all', mixture = recent_mix, to_named_tuple = ('state', 'action'), device = dev)

                    s0 = sb.state[:, -1]
                    past_obs = sb.state[:, :-1]
                    past_act = sb.action[:, -(action_window + 1):-1]

                    rollout = supermimic(
                        s0,
                        past_obs = past_obs,
                        past_actions = past_act,
                        num_rollout_timesteps = imag_horizon,
                        update_normalizer = False if is_continuation else None,
                    )

                    with torch.no_grad(), frozen(supermimic.target_critic, eval = True):
                        v0 = supermimic.target_critic(s0)

                    actor_loss = supermimic.actor_loss(
                        rollout.rewards,
                        pred_terminal = rollout.terminals,
                        final_state = rollout.states[:, -1],
                        uncertainties = rollout.uncertainties,
                        baseline_value = v0,
                        risk_aversion = cur_risk,
                    )

                    if cur_kl_weight > 0.0:
                        actor_loss = actor_loss + cur_kl_weight * po.policy_kl_loss(ema_actor.ema_model, s0, past_obs = past_obs, past_actions = past_act)

                    actor_opt.zero_grad()
                    actor_loss.backward()
                    clip_grad_norm_(actor.parameters(), 1.0)
                    clip_grad_value_(actor.parameters(), 0.1)
                    actor_opt.step()
                    if sm_step_num > lr_warmup_steps:
                        actor_sched.step()
                    ema_actor.update()

                    # Train Critic 100% on unbiased recent real trajectories (no imagined V(s) bias)
                    run_critic_updates(critic_updates, max_age = 45_000 if is_continuation else 60_000)

                with torch.no_grad():
                    imag_wz = float(rollout.states[:, 1:, 46].mean().item())
                    ep_unc = float(rollout.uncertainties.mean().item()) if exists(rollout.uncertainties) else 0.0
                maybe_eval('supermimic', ema_actor.ema_model, cycle = cycle, extra_stats = dict(imag_wz = round(imag_wz, 3), ep_unc = round(ep_unc, 4)))
                if total_steps >= total_env_steps:
                    break

            actor.load_state_dict(ema_actor.ema_model.state_dict())

            # ---- Phase B: Minimal On-Policy PPO Reality-Grounding Burst (20% of steps) ----
            if alternating and total_steps < total_env_steps:
                supermimic.obs_normalizer.freeze()
                supermimic.sync_ema_critic()
                if not history or history[-1]['env_steps'] < total_steps:
                    maybe_eval('supermimic', actor, cycle = cycle, force = True)

                ensure_po()
                prog_po = total_steps / max(1, total_env_steps)
                cycle_po_lr = cosine_interp(ppo_burst_lr, ppo_burst_lr * 0.2, prog_po)
                cycle_po_std = cosine_interp(ppo_burst_init_std, ppo_burst_min_std, prog_po)
                po.enter_phase(
                    lr = cycle_po_lr,
                    lr_end = cycle_po_lr * 0.35,
                    total_steps = ppo_burst_iters,
                    action_std = cycle_po_std,
                    reset_actor_optimizer = True,
                    reset_critic_optimizer = False,
                )
                train_envs.reset_all()

                for po_it in range(1, ppo_burst_iters + 1):
                    if total_steps >= total_env_steps:
                        break
                    stats = po.step(get_state, step_env, ppo_rollout_steps)
                    if stats.wm_loss > 0.0:
                        wm_loss = stats.wm_loss
                    extra = dict(action_std = round(stats.action_std, 4), critic_ev = round(stats.critic_ev, 4), max_abs_log_ratio = round(stats.max_abs_log_ratio, 4))
                    maybe_eval('ppo', actor, cycle = cycle, force = (po_it == ppo_burst_iters or total_steps >= total_env_steps), extra_stats = extra)

                po.sync_target_critic()
                ema_actor.ema_model.load_state_dict(actor.state_dict())

            save_progress(ema_actor.ema_model)

        if not history or history[-1]['env_steps'] < total_steps:
            maybe_eval('supermimic' if not alternating else history[-1]['phase'], actor, cycle = cycle, force = True)

    train_envs.close()

    # always save final checkpoint alongside best checkpoint (resumable for multi-stage 1M -> 5M -> 10M runs!)
    save_ckpt(ema_actor.ema_model if mode not in ('ppo', 'cotrain') else actor, last_ckpt_path)

    best_final = None
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location = dev, weights_only = False)
        actor.load_state_dict(ckpt['actor'])
        supermimic.obs_normalizer.load_state_dict(ckpt['obs_normalizer'])
        label, accent = MODE_META[mode]
        best_final = evaluate_allegro(
            mj_model, obj_target_pos, actor, supermimic.obs_normalizer, dev,
            reward_fn = reward_fn,
            render_path = (out_path / f'allegro_{mode}.mp4') if save_video else None,
            render_label = f'{label} ({total_steps//1000}k)',
            render_accent = accent,
        )

    save_run_plot(history, out_path / 'convergence.png', title = f'6-DoF SE(3) Allegro In-Hand Rotation — {mode} (seed {seed})')
    total_elapsed = round(elapsed_offset_s + time.perf_counter() - t0, 2)
    payload = dict(
        mode = mode,
        seed = seed,
        total_env_steps = int(total_steps),
        total_s = total_elapsed,
        best_final = best_final,
        last = history[-1] if history else None,
        history = history,
    )
    (out_path / 'metrics.json').write_text(json.dumps(payload, indent = 2))
    print(f'[DONE {mode} s{seed}] steps={total_steps} | best_ret={best_final["ev_return"]:.1f} | best_revs={best_final["ev_revs"]:+.2f} | surv={best_final["ev_survival"]*100:.0f}% | t={payload["total_s"]:.1f}s', flush = True)
    return payload

if __name__ == '__main__':
    fire.Fire(train)
