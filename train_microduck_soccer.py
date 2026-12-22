#!/usr/bin/env python3
# /// script
# requires-python = ">= 3.10"
# dependencies = [
#     "supermimic-pytorch>=0.4.2",
#     "x-ppo>=0.1.4",
#     "x-mlps-pytorch>=0.7.2",
#     "mujoco_warp_lucidrains_fork[mlx]>=0.0.8",
#     "mujoco>=3.12,<4.0",
#     "mlx",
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
1v1 stereovision MicroDuck soccer self-play (`SuperMimic` macro world model + `x-ppo` HPO league).

  uv run train_microduck_soccer.py smoke
  uv run train_microduck_soccer.py harden_skills --iters 25
  uv run train_microduck_soccer.py train --iters 200 --num_arenas 24
  uv run train_microduck_soccer.py eval_full --ckpt ./results_microduck_soccer/best_checkpoint.pt
"""

from __future__ import annotations

import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')

from concurrent.futures import ThreadPoolExecutor
import copy
import json
import math
from pathlib import Path
import shutil
import subprocess
import time
from typing import Callable, NamedTuple

from einops import einsum, rearrange, reduce, repeat
import fire
import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor, cat
from torch.distributions import Categorical, Normal
from torch.nn import Conv2d, GroupNorm, LayerNorm, Linear, Module, RMSNorm, Sequential, SiLU
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch_einops_utils import freeze, frozen

torch.set_num_threads(1)

from supermimic_pytorch import WorldModel, load_skill, save_skill
from supermimic_pytorch.skills import SkillActor, SkillBank
from x_ppo import calc_gae, hpo_actor_loss, improved_value_clipping_fn

try:
    from x_ppo import grouped_actor_loss as _xppo_grouped_actor_loss
except ImportError:
    _xppo_grouped_actor_loss = None

# constants

HERE = Path(__file__).resolve().parent
BASE_SKILLS_DIR = HERE / 'skills'
HARDENED_SKILLS_DIR = BASE_SKILLS_DIR / '_soccer'

CONTROL_HZ = 50
N_SUBSTEPS = 5
PHYSICS_DT = 1. / (CONTROL_HZ * N_SUBSTEPS)
STEP_DT = PHYSICS_DT * N_SUBSTEPS

MACRO_SUBSTEPS = 20                     # 2.5 Hz commander (0.40s / decision, 60 steps / 24s match)
MACRO_DT = MACRO_SUBSTEPS * STEP_DT
STEREO_REFRESH = 5                      # 10 Hz stereo rendering
STEREO_FLOW_DT = 0.20

ACTION_SCALE = 1.
KP_MULT = 3.
KV = 0.1

NUM_JOINTS = 14
DIM_PROPRIO = 34
DIM_CMD = 4
NUM_DUCKS = 2
SKILL_OBS_WIN = 6
SKILL_ACT_WIN = 3

HEAD_CTRL_LO = np.array([-0.10, -0.35, -2.70], dtype = np.float64)
HEAD_CTRL_HI = np.array([ 0.75,  1.05,  2.70], dtype = np.float64)

STEREO_BASELINE = 0.070
STEREO_PITCH_DEG = 20.
STEREO_FOVY = 92.
STEREO_H = 24
STEREO_W = 32
STEREO_C = 3
STEREO_SUPERSAMPLE = 2
STEREO_VIS_WINDOW = 2
STEREO_MAX_DISP = 9

DIM_STEREO_EMBED = 48
DIM_STEREO_CUES = 18
DIM_VIS_MEM = 5

PITCH_HALF_X = 0.88
PITCH_HALF_Y = 0.68
GOAL_HALF_Y = 0.40
GOAL_DEPTH = 0.24
GOAL_HEIGHT = 0.28
WALL_HEIGHT = 0.085
WALL_THICK = 0.025
CORNER_BEVEL = 0.22

BALL_RADIUS = 0.035
BALL_MASS = 0.014
BALL_ROLLING_FRIC = 0.0022

KICK_DX_SCALE = 0.28
KICK_DY_SCALE = 0.14
DRIBBLE_DX_SCALE = 0.70
DRIBBLE_DY_SCALE = 0.50
CHASE_POS_SCALE = 1.50
ORBIT_POS_SCALE = 0.80
KICK_COMMIT_STEPS = 1
STANDUP_COMMIT_STEPS = 5

WORLD_UP = np.array([0., 0., 1.], dtype = np.float64)
HEAD_ROT_STAND = np.array([
    [0., 0., -1.],
    [0., 1.,  0.],
    [1., 0.,  0.]
], dtype = np.float64)

STAND_QPOS = np.array([
    0., 0., 0.12, 1., 0., 0., 0.,
    0., -0.08726646259971647, -0.457924, -0.004940, 0.452984,
    0.3490658503988659, 0.3490658503988659, 0., 0.,
    0., 0.08726646259971647, 0.457924, 0.004940, -0.452984
], dtype = np.float64)
STAND_CTRL = STAND_QPOS[7:].copy()

PROPRIO_INV_SCALE = (
    1. / np.array([1., 1., 1., 5., 5., 5.] + [1.] * NUM_JOINTS + [10.] * NUM_JOINTS, dtype = np.float32)
).astype(np.float32)

FLOOR_RGB1 = (0.16, 0.36, 0.22)
FLOOR_RGB2 = (0.13, 0.30, 0.18)
COLOR_BALL = (1., 0.42, 0.04, 1.)
COLOR_WALL = (0.65, 0.70, 0.75, 1.)
COLOR_LINE = (0.94, 0.96, 0.96, 0.92)
COLOR_GOAL_POS = (0.92, 0.24, 0.24, 1.)
COLOR_GOAL_NEG = (0.18, 0.54, 0.96, 1.)
BLUE_JERSEY = (0.24, 0.62, 0.98, 1.)
RED_JERSEY = (0.96, 0.28, 0.22, 1.)

EGO_BALL = (1., 0.42, 0.04, 1.)
EGO_TARGET_GOAL = (0.08, 0.92, 0.25, 1.)
EGO_OWN_GOAL = (0.12, 0.62, 0.98, 1.)
EGO_OPPONENT = (0.95, 0.12, 0.55, 1.)

SKILL_NAMES = (
    'sprint',
    'standup',
    'kick',
    'strafe',
    'chase_ball',
    'dribble',
    'orbit_ball',
    'spin',
    'look_ball'
)
SKILL_TAGS = ('P', 'S', 'K', 'T', 'C', 'D', 'O', 'V', 'L')
NUM_SKILLS = len(SKILL_NAMES)

SKILL_SPRINT = 0
SKILL_STANDUP = 1
SKILL_KICK = 2
SKILL_STRAFE = 3
SKILL_CHASE = 4
SKILL_DRIBBLE = 5
SKILL_ORBIT = 6
SKILL_SPIN = 7
SKILL_LOOK_BALL = 8

DIM_POLAR = 30
DIM_PRIV_CANON = 32
DIM_PRIV_TACTICAL = 28
DIM_PRIV_50HZ = DIM_PROPRIO + NUM_JOINTS + DIM_PRIV_TACTICAL                        # 76
DIM_AUX = 12
DIM_WM_STATE = 30
DIM_WM_ACTION = NUM_SKILLS + 3
AUX_INDICES = np.array([0, 1, 2, 3, 7, 8, 9, 10, 15, 16, 26, 4], dtype = np.int64)

DIM_ACTOR_OBS = DIM_POLAR + NUM_SKILLS + 3 + 3 + DIM_STEREO_EMBED                   # 93 (100% onboard)
DIM_CRITIC_OBS = DIM_POLAR + NUM_SKILLS + 3 + DIM_PRIV_CANON + DIM_PRIV_TACTICAL    # 102 (training only)

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')

def ensure_microduck_dir() -> Path:
    rel = Path('microduck_rl/src/mjlab_microduck/robot/microduck')
    for root in (HERE, HERE.parent):
        if (root / rel / 'scene.xml').exists():
            return root / rel

    subprocess.run(
        ['git', 'clone', '--depth', '1', 'https://github.com/pollen-robotics/microduck_rl', str(HERE / 'microduck_rl')],
        check = True
    )
    return HERE / rel

def resolve_skills_root(skills_root: str | Path | None = None, *, prefer_hardened: bool = True) -> Path:
    if exists(skills_root):
        return Path(skills_root)
    if prefer_hardened and (HARDENED_SKILLS_DIR / 'chase_ball' / 'policy.pt').exists():
        return HARDENED_SKILLS_DIR
    if (BASE_SKILLS_DIR / 'kick' / 'policy.pt').exists():
        return BASE_SKILLS_DIR
    raise FileNotFoundError(
        f'Trained MicroDuck skills not found in {BASE_SKILLS_DIR}; train them with train_microduck_skill.py.'
    )

def sync_missing_skills(dst_root: Path, src_root: Path = BASE_SKILLS_DIR):
    dst_root.mkdir(parents = True, exist_ok = True)
    for name in SKILL_NAMES:
        if not (dst_root / name / 'policy.pt').exists() and (src_root / name / 'policy.pt').exists():
            shutil.copytree(src_root / name, dst_root / name, dirs_exist_ok = True)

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

def rotate_2d(x: float, y: float, cos_a: float, sin_a: float) -> tuple[float, float]:
    return cos_a * x - sin_a * y, sin_a * x + cos_a * y

def wrap_angle(a: float) -> float:
    return ((a + math.pi) % (2. * math.pi)) - math.pi

def trunk_upright(data: mujoco.MjData, body_id: int) -> float:
    rot = rearrange(data.xmat[body_id], '(i j) -> i j', i = 3, j = 3)
    return float(np.clip(rot[2, 2], 0., 1.))

def goal_advantage(bx: float, by: float) -> float:
    dist_neg = math.hypot(bx + PITCH_HALF_X, by)
    dist_pos = math.hypot(bx - PITCH_HALF_X, by)
    return (dist_neg - dist_pos) / (2. * PITCH_HALF_X)

def strike_point(bx: float, by: float, attack_sign: float, *, margin: float = 0.08) -> tuple[float, float]:
    tgx, tgy = attack_sign * PITCH_HALF_X - bx, -by
    norm = max(1e-5, math.hypot(tgx, tgy))
    sx = float(np.clip(bx - 0.14 * tgx / norm, -PITCH_HALF_X + margin, PITCH_HALF_X - margin))
    sy = float(np.clip(by - 0.14 * tgy / norm, -PITCH_HALF_Y + margin, PITCH_HALF_Y - margin))
    return sx, sy

def goal_flags(bx: float, by: float, ok: bool) -> tuple[bool, bool, bool]:
    goal_a = ok and bx > PITCH_HALF_X + 0.015 and abs(by) < GOAL_HALF_Y
    goal_b = ok and bx < -(PITCH_HALF_X + 0.015) and abs(by) < GOAL_HALF_Y
    return goal_a, goal_b, (not ok) or goal_a or goal_b

def stereo_cam_pose(side_y: float) -> tuple[np.ndarray, np.ndarray]:
    pitch = math.radians(STEREO_PITCH_DEG)
    d_w = np.array([math.cos(pitch), 0., -math.sin(pitch)], dtype = np.float64)
    r_w = np.cross(d_w, WORLD_UP)
    r_w = r_w / np.linalg.norm(r_w)
    u_w = np.cross(r_w, d_w)

    quat = np.zeros(4, dtype = np.float64)
    cam_mat = HEAD_ROT_STAND.T @ np.column_stack([r_w, u_w, -d_w])
    mujoco.mju_mat2Quat(quat, rearrange(cam_mat, 'i j -> (i j)'))
    return HEAD_ROT_STAND.T @ np.array([0.076, side_y, 0.022]), quat

def ortho_init(layer: Linear, gain: float = math.sqrt(2.)):
    nn.init.orthogonal_(layer.weight, gain = gain)
    if exists(layer.bias):
        nn.init.zeros_(layer.bias)

def init_gru(gru: nn.GRU):
    for name, param in gru.named_parameters():
        if 'weight_' in name:
            nn.init.orthogonal_(param, gain = 1.)
        elif 'bias' in name:
            nn.init.zeros_(param)

def mask_hidden(hidden: Tensor, reset: Tensor) -> Tensor:
    keep = (~reset).to(hidden.dtype)
    return einsum(hidden, keep, 'l b d, b -> l b d')

def run_gru_seq(gru: nn.GRU, x: Tensor, h0: Tensor, reset_before: Tensor) -> Tensor:
    if not bool(reset_before.any()):
        return gru(x, h0)[0]

    h = mask_hidden(h0, reset_before[:, 0]) if reset_before[:, 0].any() else h0
    cuts = torch.nonzero(reset_before[:, 1:].any(dim = 0), as_tuple = True)[0].tolist()
    if not cuts:
        return gru(x, h)[0]

    bounds = [0, *(c + 1 for c in cuts), x.shape[1]]
    segments = []

    for start, end in zip(bounds[:-1], bounds[1:]):
        if start > 0:
            h = mask_hidden(h, reset_before[:, start])
        seg_out, h = gru(x[:, start:end], h)
        segments.append(seg_out)

    return cat(segments, dim = 1)

def grouped_hpo_loss(
    new_lp: Tensor,
    old_lp: Tensor,
    advs: Tensor,
    *,
    mask: Tensor,
    loss_weights: tuple[float, float]
) -> Tensor:
    kw = dict(
        eps_clip = 0.20,
        target_scale = 1.25,
        mask = mask,
        normalize_advantages = True,
        log_ratio_clamp = (-10., 10.),
        per_action_dim = True,
        min_advantage_std = 1e-6
    )
    if exists(_xppo_grouped_actor_loss):
        return _xppo_grouped_actor_loss(
            new_lp, old_lp, advs,
            actor_loss_fn = hpo_actor_loss,
            combine = 'loss',
            group_dim = 1,
            loss_weights = loss_weights,
            loss_reduce = 'sum',
            **kw
        )
    return sum(w * hpo_actor_loss(new_lp, old_lp, advs[:, gi], **kw) for gi, w in enumerate(loss_weights))

# stereo vision

class StereoSkillEncoder(Module):
    """Exact state-dict match to `StereoEyesEncoder` in `train_microduck_skill.py`."""

    def __init__(
        self,
        *,
        eye_h: int = STEREO_H,
        eye_w: int = STEREO_W,
        vis_window: int = STEREO_VIS_WINDOW,
        dim_embed: int = 64
    ):
        super().__init__()
        self.eye_h = int(eye_h)
        self.eye_w = int(eye_w)
        self.vis_window = int(vis_window)

        self.register_buffer('x_grid', rearrange(torch.linspace(-1., 1., eye_w), 'w -> 1 1 w'), persistent = False)
        self.register_buffer('y_grid', rearrange(torch.linspace(-1., 1., eye_h), 'h -> 1 h 1'), persistent = False)

        self.conv = Sequential(
            Conv2d(vis_window * 6, 16, 3, stride = 2, padding = 1), SiLU(),
            Conv2d(16, 32, 3, stride = 2, padding = 1), SiLU(),
            Conv2d(32, 32, 3, stride = 2, padding = 1), SiLU()
        )
        self.cue_mlp = Sequential(Linear(18, 48), SiLU(), RMSNorm(48))
        self.out_proj = Sequential(Linear(32 + 48, dim_embed), SiLU(), RMSNorm(dim_embed))
        self._cache: tuple[Tensor, Tensor] | None = None

    def _stereo_cues(self, left: Tensor, right: Tensor) -> Tensor:
        xg, yg = self.x_grid, self.y_grid
        w3 = self.eye_w // 3

        def obj_cues(ml_m: Tensor, mr_m: Tensor) -> list[Tensor]:
            ml = reduce(ml_m, 'b h w -> b', 'sum')
            mr = reduce(mr_m, 'b h w -> b', 'sum')
            dl, dr = ml + 0.15, mr + 0.15
            xl = reduce(ml_m * xg, 'b h w -> b', 'sum') / dl
            xr = reduce(mr_m * xg, 'b h w -> b', 'sum') / dr
            yl = reduce(ml_m * yg, 'b h w -> b', 'sum') / dl
            return [ml / dl, 0.5 * (xl + xr), yl, (xl - xr) * (ml / dl) * (mr / dr), torch.log1p(ml) / 4.]

        def sector_cues(ml_m: Tensor, mr_m: Tensor) -> list[Tensor]:
            mw = 0.5 * (ml_m + mr_m) * (0.5 + 0.5 * yg).clamp(min = 0.1)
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
            + sector_cues(duck_l, duck_r)
            + sector_cues(wall_l, wall_r)
            + [
                torch.log1p(reduce(opp_l, 'b h w -> b', 'sum')) / 4.,
                torch.log1p(reduce(wall_l, 'b h w -> b', 'sum')) / 5.
            ],
            dim = -1
        )

    def forward(self, sensor_seq: Tensor) -> Tensor:
        recent = sensor_seq[:, -self.vis_window:]
        cached = exists(self._cache) and self._cache[0].shape == recent.shape and torch.equal(self._cache[0], recent)
        if not self.training and cached:
            return self._cache[1]

        img = rearrange(recent, 'b w (c h wp) -> b w c h wp', c = 3, h = self.eye_h, wp = 2 * self.eye_w)
        left, right = img[..., :self.eye_w], img[..., self.eye_w:]

        cue_f = self.cue_mlp(self._stereo_cues(left[:, -1], right[:, -1]))
        conv_in = rearrange(cat((left, right), dim = 2), 'b w c2 h w0 -> b (w c2) h w0')
        conv_f = reduce(self.conv(conv_in), 'b c h w -> b c', 'mean')
        out = self.out_proj(cat((conv_f, cue_f), dim = -1))

        if not self.training:
            self._cache = (recent.detach().clone(), out)
        return out

def skill_sensor_factory(spec):
    if getattr(spec, 'dim_sensor', 0) <= 0 or getattr(spec, 'sensor_type', 'none') != 'stereo_eyes':
        return None
    cfg = dict(getattr(spec, 'sensor_cfg', {}) or {})
    return StereoSkillEncoder(
        eye_h = int(cfg.get('eye_h', STEREO_H)),
        eye_w = int(cfg.get('eye_w', STEREO_W)),
        vis_window = int(cfg.get('vis_window', STEREO_VIS_WINDOW)),
        dim_embed = int(cfg.get('dim_embed', 64))
    )

# arena

def compile_soccer_model(mjcf_dir: Path | None = None) -> mujoco.MjModel:
    mjcf_dir = default(mjcf_dir, ensure_microduck_dir())
    spec = mujoco.MjSpec()
    spec.compiler.degree = False
    spec.compiler.autolimits = True

    spec.visual.headlight.diffuse[:] = [0.65] * 3
    spec.visual.headlight.ambient[:] = [0.35] * 3
    spec.visual.headlight.specular[:] = [0.05] * 3
    spec.visual.rgba.haze[:] = [0.12, 0.18, 0.26, 1.]
    spec.visual.global_.offwidth = 720
    spec.visual.global_.offheight = 432

    sky = spec.add_texture()
    sky.name = 'skybox'
    sky.type = mujoco.mjtTexture.mjTEXTURE_SKYBOX
    sky.builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
    sky.width, sky.height = 512, 3072
    sky.rgb1[:], sky.rgb2[:] = [0.22, 0.38, 0.56], [0.05, 0.08, 0.14]

    tex = spec.add_texture()
    tex.name = 'groundplane'
    tex.type = mujoco.mjtTexture.mjTEXTURE_2D
    tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_CHECKER
    tex.mark = mujoco.mjtMark.mjMARK_NONE
    tex.width, tex.height = 300, 300
    tex.rgb1[:], tex.rgb2[:] = FLOOR_RGB1, FLOOR_RGB2

    mat = spec.add_material()
    mat.name = 'groundplane'
    mat.texuniform = True
    mat.reflectance = 0.08
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = 'groundplane'
    mat.texrepeat[:] = [3., 3.]

    light = spec.worldbody.add_light()
    light.name = 'sun'
    light.pos[:] = [0., 0., 4.5]
    light.dir[:] = [0., 0., -1.]
    light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL

    floor = spec.worldbody.add_geom()
    floor.name = 'floor'
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size[:] = [0., 0., 0.05]
    floor.material = 'groundplane'
    floor.contype = 1 | 16
    floor.conaffinity = 2 | 4

    def add_box(
        name: str,
        pos: list[float],
        size: list[float],
        rgba: tuple[float, ...] | list[float],
        *,
        euler_z: float = 0.,
        collide_ball: bool = False,
        collide_duck: bool = False,
        solref: tuple[float, float] = (0.008, 0.45)
    ):
        g = spec.worldbody.add_geom()
        g.name = name
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.pos[:] = pos
        g.size[:] = size
        g.rgba[:] = rgba
        if abs(euler_z) > 1e-9:
            g.quat[:] = [math.cos(0.5 * euler_z), 0., 0., math.sin(0.5 * euler_z)]
        g.contype = (16 if collide_ball else 0) | (1 if collide_duck else 0)
        g.conaffinity = (4 if collide_ball else 0) | (2 if collide_duck else 0)
        if collide_ball or collide_duck:
            g.condim = 1
            g.solref[:] = solref

    px, py = PITCH_HALF_X, PITCH_HALF_Y
    gy, gd, gh = GOAL_HALF_Y, GOAL_DEPTH, GOAL_HEIGHT
    wh, wt = WALL_HEIGHT, WALL_THICK
    lz, lt = 0.001, 0.009
    invis = (0., 0., 0., 0.)
    rim_h = 0.40
    rim_z = wh + rim_h
    pen_d = 0.36
    pen_w = min(gy + 0.10, py - 0.04)

    for name, pos, sz in (
        ('line_mid',     [ 0.,  0., lz], [lt, py, lz]),
        ('line_top',     [ 0.,  py, lz], [px, lt, lz]),
        ('line_bot',     [ 0., -py, lz], [px, lt, lz]),
        ('line_end_pos', [ px,  0., lz], [lt, py, lz]),
        ('line_end_neg', [-px,  0., lz], [lt, py, lz]),
        ('center_spot',  [ 0.,  0., lz], [0.035, 0.035, lz])
    ):
        add_box(name, pos, sz, COLOR_LINE)

    for sy, tag in ((1., 'north'), (-1., 'south')):
        add_box(
            f'wall_{tag}',
            [0., sy * (py + wt), 0.5 * wh], [px + wt, wt, 0.5 * wh],
            COLOR_WALL, collide_ball = True, collide_duck = True
        )
        add_box(
            f'rim_{tag}',
            [0., sy * (py + wt), rim_z], [px + wt, wt, rim_h],
            invis, collide_ball = True, collide_duck = True
        )

    wing_h = 0.5 * (py - gy)
    wing_cy = gy + wing_h
    post_r = 0.020
    net_sr = (0.045, 2.5)

    for sgn, tag, gcol in ((1., 'pos', COLOR_GOAL_POS), (-1., 'neg', COLOR_GOAL_NEG)):
        net_col = [*gcol[:3], 0.35]
        add_box(f'line_pen_f_{tag}', [sgn * (px - pen_d), 0., lz], [lt * 0.75, pen_w, lz], COLOR_LINE)
        for sy, st in ((1., 't'), (-1., 'b')):
            add_box(f'line_pen_{st}_{tag}', [sgn * (px - 0.5 * pen_d), sy * pen_w, lz], [0.5 * pen_d, lt * 0.75, lz], COLOR_LINE)

        for sy, st in ((1., 'n'), (-1., 's')):
            add_box(
                f'wall_end_{tag}_{st}',
                [sgn * (px + wt), sy * wing_cy, 0.5 * wh], [wt, wing_h, 0.5 * wh],
                COLOR_WALL, collide_ball = True, collide_duck = True
            )
            add_box(
                f'rim_end_{tag}_{st}',
                [sgn * (px + wt), sy * wing_cy, rim_z], [wt, wing_h, rim_h],
                invis, collide_ball = True, collide_duck = True
            )
            add_box(
                f'goal_{tag}_post_{st}',
                [sgn * (px + post_r), sy * (gy + post_r), 0.5 * gh], [post_r, post_r, 0.5 * gh],
                gcol, collide_ball = True, collide_duck = True
            )
            add_box(
                f'goal_{tag}_side_{st}',
                [sgn * (px + 0.5 * gd), sy * (gy + wt), 0.5 * gh], [0.5 * gd, wt, 0.5 * gh],
                net_col, collide_ball = True, collide_duck = True, solref = net_sr
            )

        add_box(
            f'rim_goal_top_{tag}',
            [sgn * (px + wt), 0., gh + 0.26], [wt, gy + wt, 0.24],
            invis, collide_ball = True, collide_duck = True
        )
        add_box(
            f'goal_{tag}_crossbar',
            [sgn * (px + post_r), 0., gh + post_r], [post_r, gy + 2. * post_r, post_r],
            gcol, collide_ball = True
        )
        add_box(
            f'goal_{tag}_back',
            [sgn * (px + gd + wt), 0., 0.5 * gh], [wt, gy + wt, 0.5 * gh],
            net_col, collide_ball = True, collide_duck = True, solref = net_sr
        )

    bev_h = CORNER_BEVEL / math.sqrt(2.) + 0.015
    for sx in (-1., 1.):
        for sy in (-1., 1.):
            ang = math.pi / 4. if sx * sy > 0 else -math.pi / 4.
            tc = f'{"p" if sx > 0 else "n"}{"p" if sy > 0 else "n"}'
            cx = sx * (px - 0.5 * CORNER_BEVEL)
            cy_c = sy * (py - 0.5 * CORNER_BEVEL)
            add_box(
                f'wall_corner_{tc}',
                [cx, cy_c, 0.5 * wh], [wt * 0.8, bev_h, 0.5 * wh],
                COLOR_WALL, euler_z = ang, collide_ball = True, collide_duck = True
            )
            add_box(
                f'rim_corner_{tc}',
                [cx, cy_c, rim_z], [wt * 0.8, bev_h, rim_h],
                invis, euler_z = ang, collide_ball = True, collide_duck = True
            )

    ball = spec.worldbody.add_body()
    ball.name = 'ball'
    ball.pos[:] = [0., 0., BALL_RADIUS]
    ball.add_freejoint().name = 'ball_free'

    bg = ball.add_geom()
    bg.name = 'ball_geom'
    bg.type = mujoco.mjtGeom.mjGEOM_SPHERE
    bg.mass = BALL_MASS
    bg.size[:] = [BALL_RADIUS, 0., 0.]
    bg.rgba[:] = COLOR_BALL
    bg.contype = 4
    bg.conaffinity = 8 | 16
    bg.condim = 6
    bg.priority = 1
    bg.friction[:] = [0.35, 0.005, BALL_ROLLING_FRIC]
    bg.solref[:] = [0.006, 0.55]

    ref = mujoco.MjSpec.from_file(str(mjcf_dir / 'robot_groundcontact.xml'))
    for s in list(ref.sensors):
        ref.delete(s)
    ref_m = ref.compile()

    foot_meshes = {'sole_left', 'sole_right', 'foot_left', 'foot_right'}
    foot_specs = []
    for i in range(ref_m.ngeom):
        if ref_m.geom_dataid[i] < 0:
            continue
        mname = mujoco.mj_id2name(ref_m, mujoco.mjtObj.mjOBJ_MESH, ref_m.geom_dataid[i]) or ''
        if mname in foot_meshes:
            bname = mujoco.mj_id2name(ref_m, mujoco.mjtObj.mjOBJ_BODY, ref_m.geom_bodyid[i]) or ''
            foot_specs.append((bname, mname, i, ref_m.geom_pos[i].copy(), ref_m.geom_quat[i].copy(), ref_m.geom_size[i].copy()))

    jersey_mats = {
        'top_head_shell_material',
        'right_shell_material',
        'left_shell_material',
        'upper_leg_left_material',
        'upper_leg_right_material'
    }

    for di in range(NUM_DUCKS):
        r_spec = mujoco.MjSpec.from_file(str(mjcf_dir / 'robot_groundcontact.xml'))
        for s in list(r_spec.sensors):
            r_spec.delete(s)
        for m_item in r_spec.materials:
            if m_item.name in jersey_mats:
                m_item.rgba[:] = BLUE_JERSEY if di == 0 else RED_JERSEY

        head = r_spec.body('jaw_soft')
        trunk = r_spec.body('trunk_base')

        for cname, sy in (('left_eye', +0.5 * STEREO_BASELINE), ('right_eye', -0.5 * STEREO_BASELINE)):
            p_loc, quat = stereo_cam_pose(sy)
            cam = head.add_camera()
            cam.name = cname
            cam.pos[:] = p_loc
            cam.quat[:] = quat
            cam.fovy = STEREO_FOVY

            for suffix, ox, rad, col in (
                ('housing', -0.004, 0.0085, [0.10, 0.12, 0.16, 1.]),
                ('lens',     0.001, 0.0058, [0.08, 0.90, 0.96, 1.])
            ):
                g = head.add_geom()
                g.name = f'{cname}_{suffix}'
                g.type = mujoco.mjtGeom.mjGEOM_SPHERE
                g.pos[:] = HEAD_ROT_STAND.T @ np.array([0.076 + ox, sy, 0.022])
                g.size[:] = [rad, 0., 0.]
                g.rgba[:] = col
                g.contype = g.conaffinity = 0
                g.density = 0.

        for bname, mname, gi, gpos, gquat, gsize in foot_specs:
            box = r_spec.body(bname).add_geom()
            box.name = f'{bname}_{mname}_ball_box_{gi}'
            box.type = mujoco.mjtGeom.mjGEOM_BOX
            box.pos[:] = gpos
            box.quat[:] = gquat
            box.size[:] = gsize
            box.contype, box.conaffinity, box.condim = 8, 4, 3
            box.density = 0.
            box.solref[:] = [0.004, 0.28]
            box.rgba[:] = [0., 0., 0., 0.]

        proxy_geoms = (
            (trunk, 'trunk_ball_blocker', mujoco.mjtGeom.mjGEOM_BOX,     [-0.015, 0.,  0.010], [0.038, 0.036, 0.038],  8,  4, 3, [0.006, 0.50]),
            (trunk, 'torso_bumper',       mujoco.mjtGeom.mjGEOM_CAPSULE, [-0.005, 0.,  0.012], [0.052, 0.030, 0.000], 32, 32, 1, [0.018, 1.00]),
            (trunk, 'vis_proxy_trunk',    mujoco.mjtGeom.mjGEOM_BOX,     [-0.010, 0., -0.010], [0.048, 0.048, 0.068],  0,  0, 1, [0.020, 1.00]),
            (head,  'vis_proxy_head',     mujoco.mjtGeom.mjGEOM_BOX,     [ 0.000, 0., -0.015], [0.055, 0.055, 0.045],  0,  0, 1, [0.020, 1.00])
        )
        for body, name, gtype, pos, size, ct, ca, cd, sr in proxy_geoms:
            g = body.add_geom()
            g.name = name
            g.type = gtype
            g.pos[:] = pos
            g.size[:] = size
            g.contype, g.conaffinity, g.condim = ct, ca, cd
            g.density = 0.
            g.solref[:] = sr
            g.rgba[:] = [0., 0., 0., 0.]

        frame = spec.worldbody.add_frame()
        frame.pos[:] = [-0.42 if di == 0 else 0.42, 0., 0.]
        spec.attach(r_spec, prefix = f'd{di}_', frame = frame)

    model = spec.compile()
    model.opt.timestep = PHYSICS_DT
    model.actuator_gainprm[:, 0] *= KP_MULT
    model.actuator_biasprm[:, 1] = -model.actuator_gainprm[:, 0]
    model.actuator_biasprm[:, 2] = -KV

    for gi in range(model.ngeom):
        gn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gi) or ''
        if model.geom_contype[gi] == 2 and model.geom_conaffinity[gi] == 2:
            model.geom_contype[gi] = model.geom_conaffinity[gi] = 0
        elif model.geom_bodyid[gi] > 0 and model.geom_contype[gi] == 1 and model.geom_conaffinity[gi] == 1:
            model.geom_contype[gi], model.geom_conaffinity[gi] = 2, 1
        if 'torso_bumper' in gn:
            model.geom_condim[gi] = 1

    return model

class DuckSlot:
    def __init__(self, model: mujoco.MjModel, idx: int):
        self.idx = idx
        self.team = idx
        self.attack_sign = 1. if idx == 0 else -1.
        self.prefix = f'd{idx}_'

        self.trunk_body = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f'{self.prefix}trunk_base'))
        self.left_cam_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, f'{self.prefix}left_eye'))
        self.right_cam_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, f'{self.prefix}right_eye'))

        tj = int(model.body_jntadr[self.trunk_body])
        self.qpos_adr = int(model.jnt_qposadr[tj])
        self.qvel_adr = int(model.jnt_dofadr[tj])
        self.ctrl_adr = idx * NUM_JOINTS

        self.jnt_lo = model.jnt_range[tj + 1 : tj + 1 + NUM_JOINTS, 0].copy()
        self.jnt_hi = model.jnt_range[tj + 1 : tj + 1 + NUM_JOINTS, 1].copy()

        self.body_ids = {
            b for b in range(1, model.nbody)
            if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or '').startswith(self.prefix)
        }
        self.ball_boxes = {
            g for g in range(model.ngeom)
            if (name := mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or '').startswith(self.prefix)
            and 'ball_box' in name
        }

class ArenaHandles:
    def __init__(self, model: mujoco.MjModel):
        bj = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'ball_free'))
        self.ball_qpos_adr = int(model.jnt_qposadr[bj])
        self.ball_qvel_adr = int(model.jnt_dofadr[bj])
        self.ball_geom = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'ball_geom'))

        self.ducks = [DuckSlot(model, i) for i in range(NUM_DUCKS)]
        self.geom_to_kick = {g: d.idx for d in self.ducks for g in d.ball_boxes}
        self.body_to_duck = {b: d.idx for d in self.ducks for b in d.body_ids}
        self.wall_geoms = {
            g for g in range(model.ngeom)
            if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or '').startswith(('wall_', 'rim_', 'goal_'))
        }

def step_physics(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    ah: ArenaHandles,
    low_act: np.ndarray,
    push_xy: np.ndarray | None = None,
    *,
    push_ang: np.ndarray | None = None,
    ball_push_xy: np.ndarray | None = None,
    ctrl_override: np.ndarray | None = None
):
    for di, sl in enumerate(ah.ducks):
        if exists(ctrl_override):
            data.ctrl[sl.ctrl_adr : sl.ctrl_adr + NUM_JOINTS] = ctrl_override[di]
        else:
            data.ctrl[sl.ctrl_adr : sl.ctrl_adr + NUM_JOINTS] = np.clip(
                STAND_CTRL + ACTION_SCALE * low_act[di], sl.jnt_lo, sl.jnt_hi
            )
        if exists(push_xy):
            data.qvel[sl.qvel_adr : sl.qvel_adr + 2] += push_xy[di]
        if exists(push_ang):
            data.qvel[sl.qvel_adr + 3 : sl.qvel_adr + 5] += push_ang[di]
    if exists(ball_push_xy):
        data.qvel[ah.ball_qvel_adr : ah.ball_qvel_adr + 2] += ball_push_xy

    kicks = np.zeros(NUM_DUCKS, dtype = np.float32)
    walls = np.zeros(NUM_DUCKS, dtype = np.float32)
    ducks = np.zeros(NUM_DUCKS, dtype = np.float32)

    bg = ah.ball_geom
    gmap, bmap, wset = ah.geom_to_kick, ah.body_to_duck, ah.wall_geoms
    gbody = model.geom_bodyid

    for _ in range(N_SUBSTEPS):
        mujoco.mj_step(model, data, nstep = 1)
        for ci in range(data.ncon):
            g1, g2 = int(data.contact[ci].geom1), int(data.contact[ci].geom2)
            if g1 == bg or g2 == bg:
                dk = gmap.get(g2 if g1 == bg else g1)
                if exists(dk):
                    kicks[dk] = 1.
                continue

            d1, d2 = bmap.get(int(gbody[g1])), bmap.get(int(gbody[g2]))
            if exists(d1) and exists(d2) and d1 != d2:
                ducks[d1] = ducks[d2] = 1.
            elif exists(d1) and g2 in wset:
                walls[d1] = 1.
            elif exists(d2) and g1 in wset:
                walls[d2] = 1.

    ok = bool(np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all())
    return kicks, walls, ducks, ok

# stereo vision renderer & encoder

class SoccerStereoRig:
    """Batched 2-eye stereo renderer (Metal GPU fast path via `mujoco_warp` + CPU fallback)."""

    def __init__(self, model: mujoco.MjModel, ah: ArenaHandles, max_worlds: int):
        self.max_worlds = int(max_worlds)
        self.width = STEREO_W
        self.height = STEREO_H
        self.ss = STEREO_SUPERSAMPLE
        self.last_hwc: np.ndarray | None = None

        try:
            import mlx.core as mx
            from mujoco_warp.mps.render import SUPPORTED_GEOM_TYPES
            from mujoco_warp.mps.robot import BatchedEngine
            self._mx = mx
            self._metal = True
        except ImportError:
            self._mx = None
            self._metal = False
            self._init_cpu_renderers(model, ah)
            return

        ren_model = copy.copy(model)
        ren_model.geom_contype[:] = 0
        ren_model.geom_conaffinity[:] = 0
        self.eng = BatchedEngine(ren_model, nworld = self.max_worlds, coop = True, tree = False)
        self.eng._mbf_dirty = False
        self.renderers = []

        for di, sl in enumerate(ah.ducks):
            target_prefix, own_prefix = ('goal_pos_', 'goal_neg_') if sl.team == 0 else ('goal_neg_', 'goal_pos_')
            gids, rgbas = [], []

            for g in range(model.ngeom):
                if int(model.geom_type[g]) not in SUPPORTED_GEOM_TYPES or int(model.geom_bodyid[g]) in sl.body_ids:
                    continue
                name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ''
                if any(k in name for k in ('ball_box', 'ball_blocker', 'torso_bumper', 'rim_')):
                    continue

                col = self._geom_color(name, target_prefix, own_prefix)
                if exists(col):
                    gids.append(g)
                    rgbas.append(list(col))

            self.renderers.append(
                self.eng.make_renderer(
                    model,
                    camera = (f'd{di}_left_eye', f'd{di}_right_eye'),
                    width = self.width * self.ss,
                    height = self.height * self.ss,
                    geom_ids = gids,
                    geom_rgba = np.array(rgbas, dtype = np.float32),
                    checker_scale = 3.5,
                    checker_rgb1 = FLOOR_RGB1,
                    checker_rgb2 = FLOOR_RGB2,
                    light_dir = (0., 0., 1.),
                    ambient = 0.44,
                    diffuse = 0.48,
                    headlight = 0.08,
                    haze_dist = 8.
                )
            )

    @staticmethod
    def _geom_color(name: str, target_prefix: str, own_prefix: str):
        if name == 'ball_geom':
            return EGO_BALL
        if name.startswith(target_prefix):
            return EGO_TARGET_GOAL
        if name.startswith(own_prefix):
            return EGO_OWN_GOAL
        if 'vis_proxy_' in name:
            return EGO_OPPONENT
        if name == 'floor':
            return (*FLOOR_RGB1, 1.)
        if name.startswith('wall_'):
            return COLOR_WALL
        if name.startswith('line_') or name == 'center_spot':
            return COLOR_LINE
        return None

    def _init_cpu_renderers(self, model: mujoco.MjModel, ah: ArenaHandles):
        self._cpu_rens = []
        for di, sl in enumerate(ah.ducks):
            cm = copy.copy(model)
            target_prefix, own_prefix = ('goal_pos_', 'goal_neg_') if sl.team == 0 else ('goal_neg_', 'goal_pos_')
            for g in range(cm.ngeom):
                name = mujoco.mj_id2name(cm, mujoco.mjtObj.mjOBJ_GEOM, g) or ''
                if int(cm.geom_bodyid[g]) in sl.body_ids or any(k in name for k in ('ball_box', 'ball_blocker', 'torso_bumper', 'rim_')):
                    cm.geom_rgba[g, 3] = 0.
                elif name == 'ball_geom':
                    cm.geom_rgba[g] = EGO_BALL
                elif name.startswith(target_prefix):
                    cm.geom_rgba[g] = EGO_TARGET_GOAL
                elif name.startswith(own_prefix):
                    cm.geom_rgba[g] = EGO_OWN_GOAL
                elif 'vis_proxy_' in name:
                    cm.geom_rgba[g] = EGO_OPPONENT
                elif name.startswith(f'd{1 - di}_'):
                    cm.geom_rgba[g, 3] = 0.
            self._cpu_rens.append(mujoco.Renderer(cm, height = self.height, width = self.width))

    def _downsample(self, rgb):
        mx, s = self._mx, self.ss
        if s <= 1:
            return rgb
        b, e = rgb.shape[:2]
        blk = rgb.reshape(b, e, self.height, s, self.width, s, 3).transpose(0, 1, 2, 4, 3, 5, 6)
        blk = blk.reshape(b, e, self.height, self.width, s * s, 3)
        chroma = mx.max(blk, axis = -1) - mx.min(blk, axis = -1)
        idx = mx.argmax(chroma, axis = -1)[..., None, None]
        return mx.take_along_axis(blk, idx, axis = 4)[..., 0, :]

    def render_all(self, datas: list[mujoco.MjData]) -> np.ndarray:
        n = len(datas)
        if not self._metal:
            hwc = np.empty((n, NUM_DUCKS, 2, self.height, self.width, 3), dtype = np.float32)
            for wi, d in enumerate(datas):
                for di in range(NUM_DUCKS):
                    for ei, cname in enumerate((f'd{di}_left_eye', f'd{di}_right_eye')):
                        self._cpu_rens[di].update_scene(d, camera = cname)
                        hwc[wi, di, ei] = self._cpu_rens[di].render().astype(np.float32) / 255.
        else:
            mx = self._mx
            pad = datas + [datas[-1]] * (self.max_worlds - n) if n < self.max_worlds else datas[:self.max_worlds]
            self.eng.xpos = mx.array(np.stack([d.xpos for d in pad], 0).astype(np.float32))
            self.eng.xmat = mx.array(
                np.stack([rearrange(d.xmat, 'b (i j) -> b i j', i = 3, j = 3) for d in pad], 0).astype(np.float32)
            )
            self.eng.geom_xpos = mx.array(np.stack([d.geom_xpos for d in pad], 0).astype(np.float32))
            self.eng.geom_xmat = mx.array(
                np.stack([rearrange(d.geom_xmat, 'g (i j) -> g i j', i = 3, j = 3) for d in pad], 0).astype(np.float32)
            )
            self.eng._kin_dirty = False

            outs = [self._downsample(r.render(self.eng)) for r in self.renderers]
            mx.eval(*outs)
            hwc = np.stack([np.asarray(o, dtype = np.float32)[:n] for o in outs], axis = 1)

        self.last_hwc = hwc
        return np.ascontiguousarray(rearrange(hwc, 'n d e h w c -> n d e c h w'))

def binocular_cues(rgb: Tensor, u_grid: Tensor, v_grid: Tensor) -> Tensor:
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    masks = (
        torch.sigmoid(22. * (r - b - 0.55)) * torch.sigmoid(22. * (r - g - 0.28)) * torch.sigmoid(22. * (g - 0.20)),
        torch.sigmoid(22. * (g - r - 0.35)) * torch.sigmoid(22. * (g - b - 0.28)),
        torch.sigmoid(22. * (b - r - 0.40)) * torch.sigmoid(22. * (g - r - 0.18)),
        torch.sigmoid(22. * (r - b - 0.45)) * torch.sigmoid(22. * (g - b - 0.40)) * torch.sigmoid(22. * (0.25 - (r - g).abs())),
        torch.sigmoid(22. * (r - g - 0.40)) * torch.sigmoid(22. * (b - g - 0.20))
    )

    feats = []
    for m in masks:
        mass = reduce(m, 'b e h w -> b e', 'sum')
        den = mass + 0.12
        vis = mass / den
        u = reduce(m * u_grid, 'b e h w -> b e', 'sum') / den
        v = reduce(m * v_grid, 'b e h w -> b e', 'sum') / den
        feats.append(torch.stack((
            vis[:, 0],
            vis[:, 1],
            0.5 * (u[:, 0] + u[:, 1]),
            0.5 * (v[:, 0] + v[:, 1]),
            (u[:, 0] - u[:, 1]) * vis[:, 0] * vis[:, 1],
            torch.log1p(0.5 * (mass[:, 0] + mass[:, 1])) / 4.
        ), dim = -1))

    return cat(feats, dim = -1)

class StereoSoccerEncoder(Module):
    """2-eye temporal epipolar correlation cost-volume encoder (`48-d` embed + `18-d` spatial cues)."""

    def __init__(self):
        super().__init__()
        self.vis_window = STEREO_VIS_WINDOW
        self.max_disp = STEREO_MAX_DISP

        self.eye_stem = Sequential(
            Conv2d(STEREO_VIS_WINDOW * STEREO_C, 16, 3, padding = 1), GroupNorm(4, 16), SiLU(),
            Conv2d(16, 16, 3, stride = 2, padding = 1), GroupNorm(4, 16), SiLU()
        )
        self.match_proj = Conv2d(16, 16, 1)
        self.fuse = Sequential(
            Conv2d(32 + STEREO_MAX_DISP + 2, 48, 3, stride = 2, padding = 1), GroupNorm(8, 48), SiLU(),
            Conv2d(48, 64, 3, stride = 2, padding = 1), GroupNorm(8, 64), SiLU()
        )

        ys = repeat(torch.linspace(-1., 1., STEREO_H // 2), 'h -> 1 1 h w', w = STEREO_W // 2)
        xs = repeat(torch.linspace(-1., 1., STEREO_W // 2), 'w -> 1 1 h w', h = STEREO_H // 2)
        self.register_buffer('coords', cat((xs, ys), dim = 1), persistent = False)
        self.register_buffer('u_grid', rearrange(torch.linspace(-1., 1., STEREO_W), 'w -> 1 1 1 w'), persistent = False)
        self.register_buffer('v_grid', rearrange(torch.linspace(-1., 1., STEREO_H), 'h -> 1 1 h 1'), persistent = False)

        self.binoc_mlp = Sequential(Linear(60, 64), SiLU(), RMSNorm(64))
        dim_fused = 64 * (STEREO_H // 8) * (STEREO_W // 8) + 64
        self.embed_head = Sequential(Linear(dim_fused, DIM_STEREO_EMBED), SiLU(), RMSNorm(DIM_STEREO_EMBED))
        self.cue_head = Sequential(Linear(DIM_STEREO_EMBED + 64, 96), SiLU(), Linear(96, DIM_STEREO_CUES))

    def forward(self, stereo_w: Tensor) -> tuple[Tensor, Tensor]:
        c_cur = binocular_cues(stereo_w[:, -1], self.u_grid, self.v_grid)
        c_prev = binocular_cues(stereo_w[:, -2], self.u_grid, self.v_grid) if stereo_w.shape[1] >= 2 else c_cur
        bf = self.binoc_mlp(cat((c_cur, c_cur - c_prev), dim = -1))

        v = stereo_w * 2. - 1.
        fl = self.eye_stem(rearrange(v[:, :, 0], 'b t c h w -> b (t c) h w'))
        fr = self.eye_stem(rearrange(v[:, :, 1], 'b t c h w -> b (t c) h w'))

        ml = F.normalize(self.match_proj(fl), dim = 1)
        mr_pad = F.pad(F.normalize(self.match_proj(fr), dim = 1), (self.max_disp - 1, 0, 0, 0), mode = 'replicate')
        w = ml.shape[-1]

        cost_vol = torch.stack([
            einsum(ml, mr_pad[:, :, :, self.max_disp - 1 - d : self.max_disp - 1 - d + w], 'b c h w, b c h w -> b h w')
            for d in range(self.max_disp)
        ], dim = 1)

        coords = self.coords.expand(v.shape[0], -1, -1, -1)
        h = rearrange(self.fuse(cat((fl, fr, cost_vol, coords), dim = 1)), 'b c h w -> b (c h w)')
        emb = self.embed_head(cat((h, bf), dim = -1))
        return emb, self.cue_head(cat((emb, bf), dim = -1))

    @staticmethod
    def activate_cues(raw: Tensor) -> Tensor:
        out = raw.clone()
        prob_idx = [0, 5, 6, 9, 12, 15]
        reg_idx = [1, 2, 3, 4, 7, 8, 10, 11, 13, 14, 16, 17]
        out[..., prob_idx] = torch.sigmoid(raw[..., prob_idx])
        out[..., reg_idx] = raw[..., reg_idx].clamp(-1.5, 1.5)
        return out

def pretrain_stereo_encoder(
    model: mujoco.MjModel | None = None,
    ah: ArenaHandles | None = None,
    rig: SoccerStereoRig | None = None,
    save_path: str | Path | None = None,
    *,
    num_scenes: int = 4000,
    epochs: int = 28,
    batch_size: int = 256,
    seed: int = 42,
    force: bool = False
) -> tuple[StereoSoccerEncoder, dict]:
    ckpt_path = Path(default(save_path, HARDENED_SKILLS_DIR / 'stereo_encoder.pt'))
    dev = select_device()
    enc = StereoSoccerEncoder().to(dev)

    if ckpt_path.exists() and not force:
        ck = torch.load(ckpt_path, map_location = 'cpu', weights_only = False)
        enc.load_state_dict(ck['encoder'])
        enc.eval()
        freeze(enc)
        return enc, dict(ck.get('metrics', {}))

    model = default(model, compile_soccer_model())
    ah = default(ah, ArenaHandles(model))
    rig = default(rig, SoccerStereoRig(model, ah, max_worlds = 32))

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    n_w = rig.max_worlds
    datas = [mujoco.MjData(model) for _ in range(n_w)]
    imgs = np.empty((num_scenes * NUM_DUCKS, STEREO_VIS_WINDOW, 2, 3, STEREO_H, STEREO_W), dtype = np.uint8)
    tgts = np.empty((num_scenes * NUM_DUCKS, DIM_STEREO_CUES), dtype = np.float32)

    def fov_targets(d: mujoco.MjData, rgb: np.ndarray) -> np.ndarray:
        bpos = d.qpos[ah.ball_qpos_adr : ah.ball_qpos_adr + 3]
        bvel = d.qvel[ah.ball_qvel_adr : ah.ball_qvel_adr + 3]
        d_xy = np.array([d.xpos[sl.trunk_body, :2] for sl in ah.ducks])
        out = np.zeros((NUM_DUCKS, DIM_STEREO_CUES), dtype = np.float32)

        for i, sl in enumerate(ah.ducks):
            up = trunk_upright(d, sl.trunk_body)
            yaw = yaw_from_quat(d.qpos[sl.qpos_adr + 3 : sl.qpos_adr + 7])
            cy, sy = math.cos(yaw), math.sin(yaw)

            cpos = 0.5 * (d.cam_xpos[sl.left_cam_id] + d.cam_xpos[sl.right_cam_id])
            left_z = rearrange(d.cam_xmat[sl.left_cam_id], '(i j) -> i j', i = 3, j = 3)[:, 2]
            right_z = rearrange(d.cam_xmat[sl.right_cam_id], '(i j) -> i j', i = 3, j = 3)[:, 2]
            cfwd = -0.5 * (left_z + right_z)
            cfwd = cfwd / max(1e-6, float(np.linalg.norm(cfwd)))

            def in_fov(pt: np.ndarray, deg: float = 55.) -> bool:
                dist = float(np.linalg.norm(pt - cpos))
                return up >= 0.35 and dist >= 0.04 and float(np.dot(cfwd, (pt - cpos) / dist)) > math.cos(math.radians(deg))

            bxh, byh = rotate_2d(float(bpos[0] - d_xy[i, 0]), float(bpos[1] - d_xy[i, 1]), cy, -sy)
            bvxh, bvyh = rotate_2d(float(bvel[0]), float(bvel[1]), cy, -sy)
            has_orange = bool(
                ((rgb[i, :, 0] - rgb[i, :, 2] > 0.45) & (rgb[i, :, 0] - rgb[i, :, 1] > 0.22) & (rgb[i, :, 1] > 0.18)).any()
            )
            bv = 1. if (in_fov(bpos, 58.) and has_orange) else 0.
            in_kick = 1. if (bv > 0.5 and 0.06 <= bxh <= 0.27 and abs(byh) <= 0.12 and up > 0.80) else 0.

            out[i, :6] = [
                bv,
                np.clip(bxh / 1.5, -1.2, 1.2),
                np.clip(byh / 1.5, -1.2, 1.2),
                np.clip(bvxh / 1.5, -1.2, 1.2),
                np.clip(bvyh / 1.5, -1.2, 1.2),
                in_kick
            ]

            for off, gx in ((6, sl.attack_sign * PITCH_HALF_X), (9, -sl.attack_sign * PITCH_HALF_X)):
                dxh, dyh = rotate_2d(gx - float(d_xy[i, 0]), -float(d_xy[i, 1]), cy, -sy)
                g_vis = 1. if any(in_fov(np.array([gx, gy_p, 0.12]), 58.) for gy_p in (-GOAL_HALF_Y, 0., GOAL_HALF_Y)) else 0.
                out[i, off : off + 3] = [g_vis, np.clip(dxh / 2.5, -1.2, 1.2), np.clip(dyh / 2.5, -1.2, 1.2)]

            opos = d.xpos[ah.ducks[1 - i].trunk_body]
            if in_fov(opos, 55.):
                oxh, oyh = rotate_2d(float(opos[0] - d_xy[i, 0]), float(opos[1] - d_xy[i, 1]), cy, -sy)
                out[i, 15:18] = [1., np.clip(oxh / 1.5, -1.2, 1.2), np.clip(oyh / 1.5, -1.2, 1.2)]

        return out

    ptr = 0
    for bi in range(math.ceil(num_scenes / n_w)):
        cur_n = min(n_w, num_scenes - bi * n_w)
        v_ball = np.zeros((cur_n, 2), dtype = np.float64)

        for wi in range(cur_n):
            d = datas[wi]
            mujoco.mj_resetData(model, d)
            d.qvel[:] = 0.

            bx = float(rng.uniform(-PITCH_HALF_X + 0.08, PITCH_HALF_X - 0.08))
            by = float(rng.uniform(-PITCH_HALF_Y + 0.08, PITCH_HALF_Y - 0.08))
            v_ball[wi] = rng.uniform(-1.1, 1.1, size = 2) if rng.random() < 0.55 else 0.
            d.qpos[ah.ball_qpos_adr : ah.ball_qpos_adr + 7] = [bx, by, BALL_RADIUS, 1., 0., 0., 0.]
            d.qvel[ah.ball_qvel_adr : ah.ball_qvel_adr + 2] = v_ball[wi]

            for sl in ah.ducks:
                qa = sl.qpos_adr
                yaw = float(rng.uniform(-math.pi, math.pi))
                d.qpos[qa : qa + 21] = STAND_QPOS

                if rng.random() < 0.45:
                    dx_l = float(rng.uniform(0.08, 0.34))
                    dy_l = float(rng.uniform(-0.14, 0.14))
                    px = float(np.clip(bx - (math.cos(yaw) * dx_l - math.sin(yaw) * dy_l), -PITCH_HALF_X + 0.10, PITCH_HALF_X - 0.10))
                    py = float(np.clip(by - (math.sin(yaw) * dx_l + math.cos(yaw) * dy_l), -PITCH_HALF_Y + 0.10, PITCH_HALF_Y - 0.10))
                else:
                    px = float(rng.uniform(-PITCH_HALF_X + 0.10, PITCH_HALF_X - 0.10))
                    py = float(rng.uniform(-PITCH_HALF_Y + 0.10, PITCH_HALF_Y - 0.10))

                if rng.random() < 0.10:
                    r, p, dz = float(rng.uniform(-1.4, 1.4)), float(rng.uniform(-1.2, 1.2)), 0.075
                else:
                    r, p, dz = float(rng.uniform(-0.12, 0.12)), float(rng.uniform(-0.12, 0.12)), 0.12 + float(rng.uniform(-0.012, 0.012))

                d.qpos[qa : qa + 3] = [px, py, dz]
                d.qpos[qa + 3 : qa + 7] = euler_to_quat(r, p, yaw)
                d.qpos[qa + 7 : qa + 21] = np.clip(
                    STAND_QPOS[7:] + rng.uniform(-0.22, 0.22, size = NUM_JOINTS),
                    sl.jnt_lo + 0.02,
                    sl.jnt_hi - 0.02
                )
            mujoco.mj_forward(model, d)

        f0 = rig.render_all(datas[:cur_n])
        for wi in range(cur_n):
            d = datas[wi]
            d.qpos[ah.ball_qpos_adr : ah.ball_qpos_adr + 2] = np.clip(
                d.qpos[ah.ball_qpos_adr : ah.ball_qpos_adr + 2] + STEREO_FLOW_DT * v_ball[wi],
                [-PITCH_HALF_X + 0.05, -PITCH_HALF_Y + 0.05],
                [ PITCH_HALF_X - 0.05,  PITCH_HALF_Y - 0.05]
            )
            for sl in ah.ducks:
                d.qpos[sl.qpos_adr : sl.qpos_adr + 2] = np.clip(
                    d.qpos[sl.qpos_adr : sl.qpos_adr + 2] + rng.uniform(-0.03, 0.03, size = 2),
                    [-PITCH_HALF_X + 0.08, -PITCH_HALF_Y + 0.08],
                    [ PITCH_HALF_X - 0.08,  PITCH_HALF_Y - 0.08]
                )
            mujoco.mj_forward(model, d)

        f1 = rig.render_all(datas[:cur_n])
        for wi in range(cur_n):
            imgs[ptr : ptr + NUM_DUCKS, 0] = (f0[wi] * 255. + 0.5).clip(0, 255).astype(np.uint8)
            imgs[ptr : ptr + NUM_DUCKS, 1] = (f1[wi] * 255. + 0.5).clip(0, 255).astype(np.uint8)
            tgts[ptr : ptr + NUM_DUCKS] = fov_targets(datas[wi], f1[wi])
            ptr += NUM_DUCKS

    n_val = max(256, ptr // 10)
    n_tr = ptr - n_val
    opt = AdamW(enc.parameters(), lr = 2e-3, weight_decay = 1e-4)
    sched = CosineAnnealingLR(opt, T_max = epochs * max(1, n_tr // batch_size), eta_min = 1e-4)

    enc.train()
    for _ in range(epochs):
        perm = rng.permutation(n_tr)
        for s in range(0, n_tr - batch_size + 1, batch_size):
            idx = perm[s : s + batch_size]
            _, pred = enc(torch.from_numpy(imgs[idx]).to(dev, dtype = torch.float32) / 255.)
            yb = torch.from_numpy(tgts[idx]).to(dev)

            loss = sum(
                (2. if vi in (0, 5) else 1.) * F.binary_cross_entropy_with_logits(pred[:, vi], yb[:, vi])
                for vi in (0, 5, 6, 9, 12, 15)
            )
            for vi, ris, wr in ((0, (1, 2, 3, 4), 2.5), (6, (7, 8), 1.5), (9, (10, 11), 1.2), (15, (16, 17), 1.0)):
                m = yb[:, vi]
                denom = m.sum().clamp(min = 1.)
                loss = loss + sum(
                    wr * (F.smooth_l1_loss(pred[:, ri], yb[:, ri], beta = 0.08, reduction = 'none') * m).sum() / denom
                    for ri in ris
                )

            opt.zero_grad(set_to_none = True)
            loss.backward()
            nn.utils.clip_grad_norm_(enc.parameters(), 2.)
            opt.step()
            sched.step()

    enc.eval()
    with torch.no_grad():
        val_preds = [
            enc(torch.from_numpy(imgs[n_tr + s : n_tr + s + 256]).to(dev, dtype = torch.float32) / 255.)[1].cpu()
            for s in range(0, n_val, 256)
        ]
        vp = cat(val_preds)
        vy = torch.from_numpy(tgts[n_tr:ptr])
        bm = vy[:, 0] > 0.5
        metrics = dict(
            samples = ptr,
            ball_vis_acc = round(float(((torch.sigmoid(vp[:, 0]) > 0.5) == bm).float().mean()), 4),
            ball_err_cm = round(float((vp[bm, 1:3] - vy[bm, 1:3]).norm(dim = -1).mean() * 150.) if bm.any() else 0., 2),
            train_sec = round(time.perf_counter() - t0, 1)
        )

    ckpt_path.parent.mkdir(parents = True, exist_ok = True)
    torch.save(dict(encoder = {k: v.detach().cpu() for k, v in enc.state_dict().items()}, metrics = metrics), ckpt_path)
    freeze(enc)

    print(f'[StereoEncoder] pretrained -> {ckpt_path} | {metrics}', flush = True)
    return enc, metrics

# observations & skill routing

def _set_ducks_and_ball(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    ah: ArenaHandles,
    rng: np.random.Generator,
    poses: list[tuple[float, ...]],
    bx: float,
    by: float,
    *,
    clean: bool = False,
    bvel: tuple[float, float] = (0., 0.)
):
    for di, sl in enumerate(ah.ducks):
        px, py, yaw, roll, pitch, dz = poses[di]
        qa = sl.qpos_adr
        data.qpos[qa : qa + 21] = STAND_QPOS
        data.qpos[qa : qa + 3] = [px, py, dz]
        data.qpos[qa + 3 : qa + 7] = euler_to_quat(roll, pitch, yaw)
        if not clean:
            data.qpos[qa + 7 : qa + 21] = np.clip(
                STAND_QPOS[7:] + rng.uniform(-0.04, 0.04, size = NUM_JOINTS),
                sl.jnt_lo + 0.02,
                sl.jnt_hi - 0.02
            )
        data.ctrl[sl.ctrl_adr : sl.ctrl_adr + NUM_JOINTS] = STAND_CTRL

    data.qpos[ah.ball_qpos_adr : ah.ball_qpos_adr + 7] = [bx, by, BALL_RADIUS, 1., 0., 0., 0.]
    data.qvel[ah.ball_qvel_adr : ah.ball_qvel_adr + 2] = bvel
    mujoco.mj_forward(model, data)

def reset_arena(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    ah: ArenaHandles,
    rng: np.random.Generator,
    *,
    scenario_mix: bool = False,
    clean: bool = False
):
    mujoco.mj_resetData(model, data)
    data.qvel[:] = 0.
    u = float(rng.random()) if (scenario_mix and not clean) else 0.

    if u < 0.35:
        wide = scenario_mix and not clean and rng.random() < 0.45
        dx = 0. if clean else float(rng.uniform(-0.04, 0.04))
        dy = 0. if clean else float(rng.uniform(-0.04, 0.04))
        yaw_lim = 0.65 if wide else 0.14
        ry = 0. if clean else float(rng.uniform(-yaw_lim, yaw_lim))
        rr = 0. if clean else float(rng.uniform(-0.03, 0.03))
        rp = 0. if clean else float(rng.uniform(-0.03, 0.03))

        poses = [
            (
                sl.attack_sign * (-0.42 + dx),
                sl.attack_sign * dy,
                (0. if sl.attack_sign > 0 else math.pi) + ry,
                rr, rp, STAND_QPOS[2]
            )
            for sl in ah.ducks
        ]
        by = 0. if clean else (
            float(rng.choice([-1., 1.]) * rng.uniform(0.24, 0.48)) if wide else float(rng.uniform(-0.20, 0.20))
        )
        _set_ducks_and_ball(model, data, ah, rng, poses, 0., by, clean = clean)
        return

    flip = 1. if rng.random() < 0.5 else -1.
    xl, yl = PITCH_HALF_X - 0.18, PITCH_HALF_Y - 0.18

    if u < 0.55:
        bx, by = flip * float(rng.uniform(-0.15, 0.38)), float(rng.uniform(-0.32, 0.32))
        attacker = (
            float(np.clip(bx - flip * rng.uniform(0.18, 0.34), -xl, xl)),
            float(np.clip(by + rng.uniform(-0.12, 0.12), -yl, yl)),
            (0. if flip > 0 else math.pi) + float(rng.uniform(-0.35, 0.35))
        )
        defender = (
            float(np.clip(bx + flip * rng.uniform(0.28, 0.52), -xl, xl)),
            float(np.clip(by + rng.choice([-1., 1.]) * rng.uniform(0.16, 0.34), -yl, yl)),
            (math.pi if flip > 0 else 0.) + float(rng.uniform(-0.45, 0.45))
        )
        raw = [attacker, defender] if flip > 0 else [defender, attacker]
        fallen = (False, False)
    elif u < 0.72:
        bx, by = float(rng.uniform(-0.40, 0.40)), float(rng.uniform(-0.35, 0.35))
        p0x = float(np.clip(bx + rng.uniform(0.16, 0.32), -xl, xl))
        p1x = float(np.clip(bx - rng.uniform(0.22, 0.42), -xl, xl))
        if flip < 0:
            p0x, p1x = -p1x, -p0x
        raw = [
            (p0x, float(np.clip(by + rng.uniform(-0.20, 0.20), -yl, yl)), float(rng.uniform(-math.pi, math.pi))),
            (p1x, float(np.clip(by + rng.uniform(-0.25, 0.25), -yl, yl)), float(rng.uniform(-math.pi, math.pi)))
        ]
        fallen = (False, False)
    elif u < 0.86:
        side = 1. if rng.random() < 0.5 else -1.
        bx = float(rng.uniform(-0.48, 0.48))
        by = side * float(rng.uniform(0.42, PITCH_HALF_Y - 0.10))
        p0x = float(np.clip(bx - rng.uniform(0.20, 0.38), -xl, xl))
        p1x = float(np.clip(bx + rng.uniform(0.20, 0.38), -xl, xl))
        p0y = float(np.clip(by - side * rng.uniform(0.14, 0.34), -yl, yl))
        p1y = float(np.clip(by - side * rng.uniform(0.14, 0.34), -yl, yl))
        raw = [
            (p0x, p0y, math.atan2(by - p0y, bx - p0x) + float(rng.uniform(-0.6, 0.6))),
            (p1x, p1y, math.atan2(by - p1y, bx - p1x) + float(rng.uniform(-0.6, 0.6)))
        ]
        fallen = (False, False)
    else:
        bx, by = float(rng.uniform(-0.22, 0.22)), float(rng.uniform(-0.24, 0.24))
        both_fallen = rng.random() < 0.55
        raw = [
            (-float(rng.uniform(0.26, 0.45)), float(rng.uniform(-0.20, 0.20)), float(rng.uniform(-0.5, 0.5))),
            ( float(rng.uniform(0.26, 0.45)), float(rng.uniform(-0.20, 0.20)), math.pi + float(rng.uniform(-0.5, 0.5)))
        ]
        fallen = (True, True) if both_fallen else (flip > 0, flip < 0)

    fall_modes = (
        ( 1.30,  0.12, 0.075),
        (-1.30,  0.12, 0.075),
        ( 0.08,  1.25, 0.078),
        ( 0.08, -1.25, 0.078)
    )
    poses = [
        (
            *raw[i],
            *(
                fall_modes[int(rng.integers(0, 4))]
                if fallen[i]
                else (float(rng.uniform(-0.04, 0.04)), float(rng.uniform(-0.04, 0.04)), STAND_QPOS[2])
            )
        )
        for i in range(NUM_DUCKS)
    ]
    bvel = (float(rng.uniform(-0.25, 0.25)), float(rng.uniform(-0.25, 0.25))) if u < 0.86 else (0., 0.)
    _set_ducks_and_ball(model, data, ah, rng, poses, bx, by, bvel = bvel)

def extract_proprio(model: mujoco.MjModel, data: mujoco.MjData, ah: ArenaHandles, out: np.ndarray, vbuf: np.ndarray):
    for i, sl in enumerate(ah.ducks):
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, sl.trunk_body, vbuf, 1)
        rot = rearrange(data.xmat[sl.trunk_body], '(r c) -> r c', r = 3, c = 3)
        out[i, 0:3] = -(rot.T @ WORLD_UP)
        out[i, 3:6] = vbuf[:3]
        out[i, 6:20] = data.qpos[sl.qpos_adr + 7 : sl.qpos_adr + 21] - STAND_QPOS[7:]
        out[i, 20:34] = data.qvel[sl.qvel_adr + 6 : sl.qvel_adr + 20]

def pack_polar_obs(prop: np.ndarray, cues: np.ndarray, vis_mem: np.ndarray, prev_sk: np.ndarray, out: np.ndarray):
    """Strictly deployable 30-d polar stereo + IMU + gyro-memory observation."""
    out.fill(0.)
    inv_fov = 1. / 0.75

    for i in range(NUM_DUCKS):
        g, ang, c, vm, o = prop[i, :3], prop[i, 3:6], cues[i], vis_mem[i], out[i]
        up = float(np.clip(-g[2], -1., 1.))
        o[0] = up
        o[1] = float(np.clip((0.76 - up) / 0.30, -1., 1.))
        o[2] = float(g[0])
        o[3] = float(g[1])
        o[4] = float(np.clip(np.linalg.norm(ang) / 4., 0., 2.))
        o[5] = float(int(prev_sk[i]) == SKILL_STANDUP)

        bv = float(c[0])
        bxm, bym = float(c[1]) * 1.5, float(c[2]) * 1.5
        bd = math.hypot(bxm, bym)
        ba = math.atan2(bym, max(bxm, 0.05))

        mbx, mby, mc = float(vm[0]) * 1.5, float(vm[1]) * 1.5, float(vm[2])
        ma = math.atan2(mby, mbx) if (abs(mbx) + abs(mby)) > 1e-4 else 0.

        o[6] = bv
        o[7] = 1. - bv
        o[8] = float(np.clip(ba * inv_fov, -1.2, 1.2)) if bv > 0.35 else 0.
        o[9] = float(np.clip(bd / 1.5, 0., 1.5)) if bv > 0.35 else 1.2
        o[10] = bv * math.exp(-bd / 0.35)
        o[11] = float(c[5])
        o[12] = float(np.clip(ma / math.pi, -1., 1.)) * mc
        o[13] = mc
        o[14] = 1. if mby > 0.02 else (-1. if mby < -0.02 else 1.)

        tv, ov = float(c[6]), float(c[9])
        ta = math.atan2(float(c[8]) * 2.5, max(float(c[7]) * 2.5, 0.05))
        oa = math.atan2(float(c[11]) * 2.5, max(float(c[10]) * 2.5, 0.05))
        o[15] = tv
        o[16] = float(np.clip(ta * inv_fov, -1.2, 1.2)) * tv
        o[17] = ov
        o[18] = float(np.clip(oa * inv_fov, -1.2, 1.2)) * ov
        o[19] = ov * (1. - tv)
        o[20] = bv * tv * math.cos(ba - ta)
        o[21] = bv * float(np.clip(c[3], -1., 1.))

        opv = float(c[15])
        opa = math.atan2(float(c[17]) * 1.5, max(float(c[16]) * 1.5, 0.05))
        o[24] = opv
        o[25] = float(np.clip(opa * inv_fov, -1.2, 1.2)) * opv
        o[28] = 1.

def pack_privileged(
    data: mujoco.MjData,
    ah: ArenaHandles,
    prev_sk: np.ndarray,
    goals_a: float,
    goals_b: float,
    time_rem: float,
    touch_prev: np.ndarray,
    col_prev: np.ndarray,
    out_canon: np.ndarray,
    out_tact: np.ndarray,
    out_wm: np.ndarray | None = None
):
    """Training-only canonical (32-d), tactical body-frame (28-d), and compact WM (30-d) states."""
    out_canon.fill(0.)
    out_tact.fill(0.)

    bx, by = float(data.qpos[ah.ball_qpos_adr]), float(data.qpos[ah.ball_qpos_adr + 1])
    bvx, bvy = float(data.qvel[ah.ball_qvel_adr]), float(data.qvel[ah.ball_qvel_adr + 1])
    pos = np.array([data.xpos[sl.trunk_body, :2] for sl in ah.ducks], dtype = np.float64)
    vel = np.array([data.qvel[sl.qvel_adr : sl.qvel_adr + 2] for sl in ah.ducks], dtype = np.float64)
    wz = np.array([float(data.qvel[sl.qvel_adr + 5]) for sl in ah.ducks], dtype = np.float64)
    yaws = np.array([yaw_from_quat(data.qpos[sl.qpos_adr + 3 : sl.qpos_adr + 7]) for sl in ah.ducks], dtype = np.float64)
    ups = np.array([trunk_upright(data, sl.trunk_body) for sl in ah.ducks], dtype = np.float64)

    for i in range(NUM_DUCKS):
        j = 1 - i
        sgn = ah.ducks[i].attack_sign
        p, t = out_canon[i], out_tact[i]
        cy, sy = math.cos(yaws[i]), math.sin(yaws[i])

        px_i, py_i = float(pos[i, 0]), float(pos[i, 1])
        yc = yaws[i] if sgn > 0 else yaws[i] - math.pi
        oyc = yaws[j] if sgn > 0 else yaws[j] - math.pi

        dbx, dby = bx - px_i, by - py_i
        b_dist = math.hypot(dbx, dby)
        bxb, byb = rotate_2d(dbx, dby, cy, -sy)
        bvxb, bvyb = rotate_2d(bvx, bvy, cy, -sy)

        tgx, tgy = sgn * PITCH_HALF_X - bx, -by
        tgn = max(1e-5, math.hypot(tgx, tgy))
        ux, uy = tgx / tgn, tgy / tgn

        sxb, syb = rotate_2d(bx - 0.14 * ux - px_i, by - 0.14 * uy - py_i, cy, -sy)
        tgxb, tgyb = rotate_2d(sgn * PITCH_HALF_X - px_i, -py_i, cy, -sy)
        ogxb, ogyb = rotate_2d(-sgn * PITCH_HALF_X - px_i, -py_i, cy, -sy)
        oxb, oyb = rotate_2d(float(pos[j, 0]) - px_i, float(pos[j, 1]) - py_i, cy, -sy)
        ovxb, ovyb = rotate_2d(float(vel[j, 0]), float(vel[j, 1]), cy, -sy)

        gd = (math.hypot(bx + sgn * PITCH_HALF_X, by) - math.hypot(bx - sgn * PITCH_HALF_X, by)) / (2. * PITCH_HALF_X)
        align = (dbx * ux + dby * uy) / max(1e-5, b_dist)
        gdiff = (goals_a - goals_b) if i == 0 else (goals_b - goals_a)
        in_kick = 1. if (0.05 <= bxb <= 0.28 and abs(byb) <= 0.12 and ups[i] > 0.80) else 0.

        p[:] = [
            sgn * px_i / PITCH_HALF_X, sgn * py_i / PITCH_HALF_Y, math.cos(yc), math.sin(yc),
            np.clip(sgn * vel[i, 0], -1.5, 1.5), np.clip(sgn * vel[i, 1], -1.5, 1.5), np.clip(wz[i] / 4., -1.5, 1.5), ups[i],
            sgn * bx / PITCH_HALF_X, sgn * by / PITCH_HALF_Y, np.clip(sgn * bvx / 1.5, -1.5, 1.5), np.clip(sgn * bvy / 1.5, -1.5, 1.5),
            np.clip(bxb / 1.5, -1.5, 1.5), np.clip(byb / 1.5, -1.5, 1.5), np.clip(b_dist / 1.8, 0., 1.5), gd, align, in_kick,
            sgn * pos[j, 0] / PITCH_HALF_X, sgn * pos[j, 1] / PITCH_HALF_Y, math.cos(oyc), math.sin(oyc),
            np.clip(sgn * vel[j, 0], -1.5, 1.5), np.clip(sgn * vel[j, 1], -1.5, 1.5), ups[j],
            math.hypot(bx - float(pos[j, 0]), by - float(pos[j, 1])) / 1.8,
            math.hypot(px_i - float(pos[j, 0]), py_i - float(pos[j, 1])) / 1.8,
            float(int(prev_sk[j]) == SKILL_STANDUP),
            time_rem, np.clip(gdiff / 3., -1., 1.), float(gdiff == 0.),
            1. if gdiff > 0. else (-1. if gdiff < 0. else 0.)
        ]

        ba = math.atan2(byb, bxb) if b_dist > 1e-4 else 0.
        tga = math.atan2(tgyb, tgxb)
        t[:] = [
            np.clip(bxb / 1.5, -1.5, 1.5), np.clip(byb / 1.5, -1.5, 1.5),
            np.clip(bvxb / 1.5, -1.5, 1.5), np.clip(bvyb / 1.5, -1.5, 1.5),
            np.clip(b_dist / 1.8, 0., 1.5), math.cos(ba), math.sin(ba),
            np.clip(sxb / 1.5, -1.5, 1.5), np.clip(syb / 1.5, -1.5, 1.5),
            np.clip(tgxb / 2.2, -1.5, 1.5), np.clip(tgyb / 2.2, -1.5, 1.5), math.cos(tga), math.sin(tga),
            np.clip(ogxb / 2.2, -1.5, 1.5), np.clip(ogyb / 2.2, -1.5, 1.5),
            np.clip(oxb / 1.8, -1.5, 1.5), np.clip(oyb / 1.8, -1.5, 1.5),
            np.clip(ovxb / 1.5, -1.5, 1.5), np.clip(ovyb / 1.5, -1.5, 1.5), ups[j],
            np.clip(sgn * px_i / PITCH_HALF_X, -1.3, 1.3), np.clip(sgn * py_i / PITCH_HALF_Y, -1.3, 1.3), math.cos(yc), math.sin(yc),
            np.clip(sgn * bx / PITCH_HALF_X, -1.3, 1.3), np.clip(sgn * by / PITCH_HALF_Y, -1.3, 1.3), np.clip(align, -1., 1.), time_rem
        ]

        if exists(out_wm):
            out_wm[i] = np.concatenate([
                p[0:6], p[7:12], t[0:2], t[7:9], [t[4], t[26], p[15]],
                p[18:20], p[22:25], t[15:17], t[9:11], [touch_prev[i], col_prev[i], p[28]]
            ])

def steer_active_mask(sk: Tensor) -> Tensor:
    u0 = ((sk == SKILL_SPRINT) | (sk == SKILL_KICK) | (sk == SKILL_STRAFE) | (sk == SKILL_CHASE) | (sk == SKILL_DRIBBLE)).float()
    u1 = ((sk == SKILL_KICK) | (sk == SKILL_STRAFE) | (sk == SKILL_CHASE) | (sk == SKILL_DRIBBLE) | (sk == SKILL_ORBIT)).float()
    u2 = ((sk == SKILL_SPRINT) | (sk == SKILL_STRAFE) | (sk == SKILL_SPIN)).float()
    return torch.stack((u0, u1, u2), dim = -1)

def onboard_skill_mask(obs: Tensor) -> Tensor:
    up = obs[..., 0]
    gyro = obs[..., 4]
    prev_st = obs[..., 5]
    b_vis = obs[..., 6]
    b_dist = obs[..., 9]
    in_kick = obs[..., 11]

    mask = torch.ones((*obs.shape[:-1], NUM_SKILLS), device = obs.device, dtype = torch.bool)
    mask[..., SKILL_STANDUP] = (up < 0.88) | ((prev_st > 0.5) & ((up < 0.92) | (gyro > 0.45)))
    mask[..., SKILL_KICK] = (up >= 0.78) & (b_vis >= 0.38) & ((b_dist <= 0.36) | (in_kick >= 0.28))
    mask[..., SKILL_DRIBBLE] = (b_vis >= 0.35) & (b_dist <= 0.60)
    mask[..., SKILL_ORBIT] = (b_vis >= 0.35) & (b_dist <= 0.65)
    mask[..., SKILL_SPIN] = b_vis < 0.40
    mask[..., SKILL_LOOK_BALL] = (up >= 0.80) & (b_vis < 0.40)
    return mask

def decode_skill_cmd(
    sk_ids: np.ndarray,
    steer: np.ndarray,
    stereo_xy: np.ndarray,
    mem_xy: np.ndarray,
    ball_vis: np.ndarray,
    mem_conf: np.ndarray,
    upright: np.ndarray,
    prev_sk: np.ndarray,
    latch_kick: np.ndarray,
    kick_rem: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sk = sk_ids.astype(np.int64).copy()
    sk[(kick_rem > 0) & (upright >= 0.62) & (sk != SKILL_STANDUP)] = SKILL_KICK

    cmds = np.zeros((len(sk), DIM_CMD), dtype = np.float32)
    off_xy = np.zeros((len(sk), 2), dtype = np.float32)
    st = np.clip(steer, -1., 1.)

    use_live = ball_vis > 0.38
    bxy = np.where(use_live[:, None], stereo_xy, mem_xy)
    has_b = (use_live | (mem_conf > 0.16)).astype(np.float32)

    m = sk == SKILL_SPRINT
    cmds[m, 0] = 0.5 * (st[m, 0] + 1.)
    cmds[m, 2] = st[m, 2]

    m = sk == SKILL_STRAFE
    cmds[m, 0] = 0.60 * st[m, 0]
    cmds[m, 1] = st[m, 1]
    cmds[m, 2] = 0.50 * st[m, 2]

    m = sk == SKILL_CHASE
    if m.any():
        off_xy[m] = 0.24 * st[m, :2]
        cmds[m, 0] = np.clip((bxy[m, 0] + off_xy[m, 0]) / CHASE_POS_SCALE, -1., 1.) * has_b[m]
        cmds[m, 1] = np.clip((bxy[m, 1] + off_xy[m, 1]) / CHASE_POS_SCALE, -1., 1.) * has_b[m]
        cmds[m, 2] = has_b[m]

    m = sk == SKILL_DRIBBLE
    cmds[m, 0] = np.clip(bxy[m, 0] / DRIBBLE_DX_SCALE + 0.18 * st[m, 0], 0.22, 0.90)
    cmds[m, 1] = np.clip(bxy[m, 1] / DRIBBLE_DY_SCALE + 0.28 * st[m, 1], -0.80, 0.80)

    m = sk == SKILL_ORBIT
    cmds[m, 0] = np.clip(bxy[m, 0] / ORBIT_POS_SCALE, -1., 1.)
    cmds[m, 1] = np.clip(bxy[m, 1] / ORBIT_POS_SCALE, -1., 1.)
    cmds[m, 2] = np.where(st[m, 1] >= 0., 1., -1.)

    m = sk == SKILL_SPIN
    cmds[m, 0] = np.where(st[m, 2] >= 0., 0.85, -0.85)

    m = sk == SKILL_KICK
    enter = m & (prev_sk != SKILL_KICK)
    if enter.any():
        latch_kick[enter, 0] = np.clip(bxy[enter, 0] / KICK_DX_SCALE + 0.12 * st[enter, 0], 0.25, 1.)
        latch_kick[enter, 1] = np.clip(bxy[enter, 1] / KICK_DY_SCALE + 0.24 * st[enter, 1], -1., 1.)
        kick_rem[enter] = KICK_COMMIT_STEPS - 1
    kick_rem[m & (~enter)] = np.maximum(0, kick_rem[m & (~enter)] - 1)
    kick_rem[~m] = 0
    cmds[m, :2] = latch_kick[m]

    return sk, cmds, off_xy

# environment

class MatchSummary(NamedTuple):
    goals_a: float
    goals_b: float
    touches_a: int
    touches_b: int
    fwd_kicks_a: int
    fwd_kicks_b: int
    upright_a: float
    upright_b: float
    falls_a: int
    falls_b: int
    gd_mean_a: float
    gd_last_a: float
    mean_spd_a: float
    mean_spd_b: float
    skill_pct_a: list[float]
    skill_pct_b: list[float]

class SkillCtrlSpec(NamedTuple):
    action_scale: np.ndarray
    head_delta_idx: np.ndarray | None
    head_rate_scale: np.ndarray | None

def _extract_skill_ctrl_specs(bank: SkillBank) -> list[SkillCtrlSpec]:
    specs = []
    for actor in bank.actors:
        meta = dict(getattr(actor.spec, 'metadata', {}) or {})
        raw_scale = meta.get('joint_action_scale')
        scale = (
            np.array(raw_scale, dtype = np.float64)
            if exists(raw_scale)
            else np.full(NUM_JOINTS, ACTION_SCALE, dtype = np.float64)
        )
        head_idx = meta.get('head_delta_idx')
        head_rate = meta.get('head_rate_scale')
        specs.append(SkillCtrlSpec(
            action_scale = scale,
            head_delta_idx = np.array(head_idx, dtype = np.int64) if exists(head_idx) else None,
            head_rate_scale = np.array(head_rate, dtype = np.float64) if exists(head_rate) else None
        ))
    return specs

class SoccerEnv:
    """Parallel batched 2.5 Hz 1v1 stereovision soccer environment over the 50 Hz `SkillBank`."""

    def __init__(
        self,
        *,
        num_arenas: int = 24,
        match_seconds: float = 24.,
        skills_root: str | Path | None = None,
        stereo_ckpt: str | Path | None = None,
        num_threads: int = 8
    ):
        self.num_arenas = int(num_arenas)
        self.match_seconds = float(match_seconds)
        self.macro_steps = max(1, int(round(match_seconds / MACRO_DT)))
        self.enc_device = select_device()

        self.skills_root = resolve_skills_root(skills_root, prefer_hardened = True)
        sync_missing_skills(self.skills_root)

        self.model = compile_soccer_model()
        self.ah = ArenaHandles(self.model)
        self.datas = [mujoco.MjData(self.model) for _ in range(self.num_arenas)]
        self.vbufs = [np.zeros(6, dtype = np.float64) for _ in range(self.num_arenas)]

        self.rig = SoccerStereoRig(self.model, self.ah, self.num_arenas)
        self.encoder, self.stereo_metrics = pretrain_stereo_encoder(self.model, self.ah, self.rig, stereo_ckpt)

        self.bank = SkillBank.from_folder(
            self.skills_root,
            list(SKILL_NAMES),
            batch_size = self.num_arenas * NUM_DUCKS,
            device = 'cpu',
            crossfade_steps = 6,
            recovery_crossfade_steps = 8,
            sensor_encoder_factory = skill_sensor_factory
        )
        self.ctrl_specs = _extract_skill_ctrl_specs(self.bank)
        self.has_stereo_skills = any(sa.spec.sensor_type == 'stereo_eyes' for sa in self.bank.actors)
        self.pool = ThreadPoolExecutor(max_workers = min(num_threads, max(1, self.num_arenas))) if self.num_arenas > 1 else None

    def close(self):
        if exists(self.pool):
            self.pool.shutdown(wait = False)
            self.pool = None

    def _encode_stereo(self, prev_f: np.ndarray, cur_f: np.ndarray, valid: np.ndarray, m: int) -> tuple[np.ndarray, np.ndarray]:
        sh = np.empty((m, NUM_DUCKS, STEREO_VIS_WINDOW, 2, 3, STEREO_H, STEREO_W), dtype = np.float32)
        for ai in range(m):
            sh[ai, :, 0] = prev_f[ai] if valid[ai] else cur_f[ai]
            sh[ai, :, 1] = cur_f[ai]

        inp = torch.from_numpy(rearrange(sh, 'm d w e c h w0 -> (m d) w e c h w0')).to(self.enc_device)
        emb, raw = self.encoder(inp)
        emb_np = rearrange(emb.cpu().numpy(), '(m d) c -> m d c', m = m, d = NUM_DUCKS)
        cues_np = rearrange(StereoSoccerEncoder.activate_cues(raw).cpu().numpy(), '(m d) c -> m d c', m = m, d = NUM_DUCKS)
        return emb_np, cues_np

    def _compute_ctrl(
        self,
        ai: int,
        low_act: np.ndarray,
        sk_ids: np.ndarray,
        head_ctrl: np.ndarray,
        head_active: np.ndarray
    ) -> np.ndarray:
        d = self.datas[ai]
        out = np.empty((NUM_DUCKS, NUM_JOINTS), dtype = np.float64)

        for di, sl in enumerate(self.ah.ducks):
            spec = self.ctrl_specs[max(0, int(sk_ids[di]))]
            ctrl = np.clip(STAND_CTRL + spec.action_scale * low_act[di], sl.jnt_lo, sl.jnt_hi)

            if exists(spec.head_delta_idx) and exists(spec.head_rate_scale):
                idx = spec.head_delta_idx
                if not head_active[di]:
                    head_ctrl[di] = d.qpos[sl.qpos_adr + 7 + idx]
                    head_active[di] = True
                lo = np.maximum(sl.jnt_lo[idx], HEAD_CTRL_LO)
                hi = np.minimum(sl.jnt_hi[idx], HEAD_CTRL_HI)
                head_ctrl[di] = np.clip(head_ctrl[di] + STEP_DT * spec.head_rate_scale * low_act[di, idx], lo, hi)
                ctrl[idx] = head_ctrl[di]
            else:
                head_active[di] = False

            out[di] = ctrl

        return out

    @torch.no_grad()
    def run_matches(
        self,
        seeds: list[int],
        policy_fn: Callable,
        *,
        scenario_mix: bool = False,
        clean_kickoff: bool = False,
        strike_app_w: float = 0.55,
        touch_vel_w: float = 0.80,
        goal_reward: float = 12.,
        prog_w: float = 3.,
        fall_ev_pen: float = 0.60,
        fall_step_pen: float = 0.12,
        fall_long_pen: float = 0.35,
        col_pen: float = 0.025,
        on_transition: Callable | None = None,
        record_frames: list[np.ndarray] | None = None,
        labels: tuple[str, str] = ('BLUE', 'RED')
    ) -> list[MatchSummary]:
        m = len(seeds)
        rngs = [np.random.default_rng(int(sd) * 131 + 17) for sd in seeds]
        for ai in range(m):
            reset_arena(self.model, self.datas[ai], self.ah, rngs[ai], scenario_mix = scenario_mix, clean = clean_kickoff)
        for ai in range(m, self.num_arenas):
            reset_arena(self.model, self.datas[ai], self.ah, np.random.default_rng(0), clean = True)
        self.bank.reset()

        f_tm10 = f_tm5 = f_cur = last_hwc = None
        st_valid = np.zeros(m, dtype = bool)
        st_age = np.zeros(m, dtype = np.int64)

        vis_mem = np.zeros((m, NUM_DUCKS, DIM_VIS_MEM), dtype = np.float32)
        polar = np.zeros((m, NUM_DUCKS, DIM_POLAR), dtype = np.float32)
        p_canon = np.zeros((m, NUM_DUCKS, DIM_PRIV_CANON), dtype = np.float32)
        p_tact = np.zeros((m, NUM_DUCKS, DIM_PRIV_TACTICAL), dtype = np.float32)
        aux_buf = np.zeros((m, NUM_DUCKS, DIM_AUX), dtype = np.float32)
        wm_buf = np.zeros((m, NUM_DUCKS, DIM_WM_STATE), dtype = np.float32)
        act_obs = np.zeros((m, NUM_DUCKS, DIM_ACTOR_OBS), dtype = np.float32)
        crt_obs = np.zeros((m, NUM_DUCKS, DIM_CRITIC_OBS), dtype = np.float32)

        prev_sk = np.full((m, NUM_DUCKS), -1, dtype = np.int64)
        prev_st = np.zeros((m, NUM_DUCKS, 3), dtype = np.float32)
        prev_cmd = np.zeros((m, NUM_DUCKS, DIM_CMD), dtype = np.float32)
        chase_off = np.zeros((m, NUM_DUCKS, 2), dtype = np.float32)
        latch_k = np.zeros((m, NUM_DUCKS, 2), dtype = np.float32)
        kick_rem = np.zeros((m, NUM_DUCKS), dtype = np.int64)
        stand_rem = np.zeros((m, NUM_DUCKS), dtype = np.int64)
        head_ctrl = np.zeros((m, NUM_DUCKS, 3), dtype = np.float64)
        head_active = np.zeros((m, NUM_DUCKS), dtype = bool)
        prev_tch = np.zeros((m, NUM_DUCKS), dtype = np.float32)
        prev_col = np.zeros((m, NUM_DUCKS), dtype = np.float32)

        prop_buf = np.zeros((self.num_arenas, NUM_DUCKS, DIM_PROPRIO), dtype = np.float32)
        sens_buf = np.zeros((self.num_arenas * NUM_DUCKS, 3 * STEREO_H * 2 * STEREO_W), dtype = np.float32)

        prev_up = np.array([[trunk_upright(self.datas[ai], sl.trunk_body) for sl in self.ah.ducks] for ai in range(m)], dtype = np.float64)
        goals = np.zeros((m, 2), dtype = np.float64)
        touches = np.zeros((m, 2), dtype = np.int64)
        fkicks = np.zeros((m, 2), dtype = np.int64)
        falls = np.zeros((m, 2), dtype = np.int64)
        up_sum = np.zeros((m, 2), dtype = np.float64)
        spd_sum = np.zeros((m, 2), dtype = np.float64)
        gd_sum = np.zeros(m, dtype = np.float64)
        gd_last = np.zeros(m, dtype = np.float64)
        sk_hist = np.zeros((m, 2, NUM_SKILLS), dtype = np.float64)

        def strike_dist(d: mujoco.MjData, di: int, bx: float, by: float) -> float:
            sl = self.ah.ducks[di]
            sx, sy = strike_point(bx, by, sl.attack_sign)
            p = d.xpos[sl.trunk_body, :2]
            return math.hypot(sx - float(p[0]), sy - float(p[1]))

        prev_gd = np.array([
            goal_advantage(float(self.datas[ai].qpos[self.ah.ball_qpos_adr]), float(self.datas[ai].qpos[self.ah.ball_qpos_adr + 1]))
            for ai in range(m)
        ])
        prev_sd = np.array([
            [
                strike_dist(
                    self.datas[ai], di,
                    float(self.datas[ai].qpos[self.ah.ball_qpos_adr]),
                    float(self.datas[ai].qpos[self.ah.ball_qpos_adr + 1])
                )
                for di in range(NUM_DUCKS)
            ]
            for ai in range(m)
        ])

        kickoff_rst = np.ones(m, dtype = bool)
        full_sk = torch.zeros(self.num_arenas * NUM_DUCKS, dtype = torch.long)
        full_cmd = torch.zeros((self.num_arenas * NUM_DUCKS, DIM_CMD))

        ren = mcam = None
        if exists(record_frames):
            ren = mujoco.Renderer(self.model, height = 432, width = 720)
            mcam = mujoco.MjvCamera()
            mcam.type = mujoco.mjtCamera.mjCAMERA_FREE
            mcam.distance = 2.45
            mcam.azimuth = 90.
            mcam.elevation = -38.
            mcam.lookat[:] = [0., 0., 0.08]

        def render_10hz():
            nonlocal f_tm10, f_tm5, f_cur, last_hwc
            cur = self.rig.render_all(self.datas[:m])
            if exists(record_frames) and exists(self.rig.last_hwc):
                last_hwc = self.rig.last_hwc[0].copy()
            f_tm10, f_tm5, f_cur = f_tm5, f_cur, cur
            st_age[:] += 1
            sens_buf[:m * NUM_DUCKS] = rearrange(
                np.concatenate([cur[:, :, 0], cur[:, :, 1]], axis = -1),
                'm d c h wp -> (m d) (c h wp)'
            )

        def capture(sim_step: int):
            if not exists(ren) or sim_step % 2 != 0:
                return
            d = self.datas[0]
            mcam.lookat[0] = float(np.clip(0.25 * float(d.qpos[self.ah.ball_qpos_adr]), -0.35, 0.35))
            ren.update_scene(d, camera = mcam)
            pil = Image.fromarray(ren.render().copy())
            dr = ImageDraw.Draw(pil)

            dr.rectangle([0, 0, pil.width, 30], fill = (12, 16, 24))
            dr.text((12, 7), f'{labels[0]}  {int(goals[0, 0])} - {int(goals[0, 1])}  {labels[1]}', fill = (240, 245, 255))
            b_tag = SKILL_TAGS[max(0, int(prev_sk[0, 0]))]
            r_tag = SKILL_TAGS[max(0, int(prev_sk[0, 1]))]
            dr.text((pil.width - 255, 7), f't={sim_step * STEP_DT:4.1f}s | B:[{b_tag}] R:[{r_tag}]', fill = (150, 225, 255))

            if exists(last_hwc):
                pw, ph = 88, 66
                insets = (
                    (8, (70, 175, 255), (12, 18, 28), (120, 200, 255), 'BLUE STEREO L / R'),
                    (pil.width - 2 * pw - 10, (255, 110, 110), (28, 12, 16), (255, 145, 145), 'RED STEREO L / R')
                )
                for si, (xb, oc, bc, tc, ttl) in enumerate(insets):
                    for ei in range(2):
                        x0, y0 = xb + ei * (pw + 2), pil.height - ph - 8
                        eye_img = Image.fromarray((last_hwc[si, ei] * 255.).clip(0, 255).astype(np.uint8)).resize((pw, ph), Image.NEAREST)
                        pil.paste(eye_img, (x0, y0))
                        dr.rectangle([x0 - 1, y0 - 1, x0 + pw, y0 + ph], outline = oc)
                    dr.rectangle([xb, pil.height - ph - 22, xb + 2 * pw + 2, pil.height - ph - 9], fill = bc)
                    dr.text((xb + 4, pil.height - ph - 21), ttl, fill = tc)

            record_frames.append(np.asarray(pil))

        try:
            for ms in range(self.macro_steps):
                render_10hz()
                emb_np, cues_np = self._encode_stereo(default(f_tm10, f_cur), f_cur, st_valid & (st_age >= 3), m)
                st_valid[:] = True
                time_rem = float(self.macro_steps - ms) / float(self.macro_steps)
                cues_body = cues_np.copy()

                for ai in range(m):
                    extract_proprio(self.model, self.datas[ai], self.ah, prop_buf[ai], self.vbufs[ai])
                    for di in range(NUM_DUCKS):
                        hy = float(prop_buf[ai, di, 13])
                        ch, sh = math.cos(hy), math.sin(hy)
                        for ix, iy in ((1, 2), (7, 8), (10, 11), (16, 17)):
                            x0, y0 = float(cues_np[ai, di, ix]), float(cues_np[ai, di, iy])
                            cues_body[ai, di, ix], cues_body[ai, di, iy] = rotate_2d(x0, y0, ch, sh)

                        c = cues_body[ai, di]
                        if c[0] > 0.38:
                            vis_mem[ai, di, :3] = [c[1], c[2], 1.]
                        else:
                            vis_mem[ai, di, 2] *= 0.88
                        if c[6] > 0.42:
                            vis_mem[ai, di, 3:5] = [c[7], c[8]]

                    pack_polar_obs(prop_buf[ai], cues_body[ai], vis_mem[ai], prev_sk[ai], polar[ai])
                    pack_privileged(
                        self.datas[ai], self.ah, prev_sk[ai],
                        goals[ai, 0], goals[ai, 1], time_rem,
                        prev_tch[ai], prev_col[ai],
                        p_canon[ai], p_tact[ai], wm_buf[ai]
                    )
                    aux_buf[ai] = p_tact[ai][:, AUX_INDICES]

                    oh = np.zeros((NUM_DUCKS, NUM_SKILLS), dtype = np.float32)
                    hpose = np.zeros((NUM_DUCKS, 3), dtype = np.float32)
                    for di in range(NUM_DUCKS):
                        if 0 <= prev_sk[ai, di] < NUM_SKILLS:
                            oh[di, prev_sk[ai, di]] = 1.
                        hy, hp = float(prop_buf[ai, di, 13]), float(prop_buf[ai, di, 12])
                        hpose[di] = [math.cos(hy), math.sin(hy), float(np.clip(hp, -1.5, 1.5))]

                    act_obs[ai] = np.concatenate([polar[ai], oh, prev_st[ai], hpose, emb_np[ai]], axis = -1)
                    crt_obs[ai] = np.concatenate([polar[ai], oh, prev_st[ai], p_canon[ai], p_tact[ai]], axis = -1)

                up_now, gyro_now = polar[:, :, 0], polar[:, :, 4]
                cont_st = (stand_rem > 0) & ((up_now < 0.88) | (gyro_now > 0.45))
                dec_mask = ~cont_st

                sk_all, st_all = policy_fn(act_obs, crt_obs, aux_buf, wm_buf, kickoff_rst, ms)
                sk_exec = np.where(cont_st, SKILL_STANDUP, sk_all)

                for ai in range(m):
                    for di in range(NUM_DUCKS):
                        if cont_st[ai, di]:
                            stand_rem[ai, di] = max(0, int(stand_rem[ai, di]) - 1)
                        elif int(sk_exec[ai, di]) == SKILL_STANDUP and float(up_now[ai, di]) < 0.80:
                            stand_rem[ai, di] = STANDUP_COMMIT_STEPS - 1
                        else:
                            stand_rem[ai, di] = 0

                    sk_i, cmd_i, off_i = decode_skill_cmd(
                        sk_exec[ai], st_all[ai],
                        cues_body[ai, :, 1:3] * 1.5, vis_mem[ai, :, :2] * 1.5,
                        cues_body[ai, :, 0], vis_mem[ai, :, 2],
                        up_now[ai], prev_sk[ai], latch_k[ai], kick_rem[ai]
                    )
                    prev_sk[ai] = sk_i
                    prev_st[ai] = np.clip(st_all[ai], -1., 1.)
                    prev_cmd[ai] = cmd_i
                    chase_off[ai] = off_i

                    s0, s1 = ai * NUM_DUCKS, (ai + 1) * NUM_DUCKS
                    full_sk[s0:s1] = torch.from_numpy(sk_i)
                    full_cmd[s0:s1] = torch.from_numpy(cmd_i)
                    sk_hist[ai, 0, sk_i[0]] += 1.
                    sk_hist[ai, 1, sk_i[1]] += 1.

                kick_any = np.zeros((m, 2), dtype = np.float32)
                col_any = np.zeros((m, 2), dtype = np.float32)
                g_delta = np.zeros((m, 2), dtype = np.float64)
                scored = np.zeros(m, dtype = bool)

                for sub in range(MACRO_SUBSTEPS):
                    if sub > 0 and sub % STEREO_REFRESH == 0:
                        render_10hz()

                    if sub > 0:
                        for ai in range(m):
                            extract_proprio(self.model, self.datas[ai], self.ah, prop_buf[ai], self.vbufs[ai])
                            for di in range(NUM_DUCKS):
                                if float(-prop_buf[ai, di, 2]) > 0.72:
                                    dth = -float(prop_buf[ai, di, 5]) * STEP_DT
                                    ct, st_s = math.cos(dth), math.sin(dth)
                                    for arr, start in ((vis_mem[ai, di], 0), (vis_mem[ai, di], 3), (chase_off[ai, di], 0)):
                                        arr[start], arr[start + 1] = rotate_2d(float(arr[start]), float(arr[start + 1]), ct, st_s)

                                sk_d = int(prev_sk[ai, di])
                                if sk_d in (SKILL_CHASE, SKILL_DRIBBLE, SKILL_ORBIT):
                                    bxm, bym = float(vis_mem[ai, di, 0]) * 1.5, float(vis_mem[ai, di, 1]) * 1.5
                                    pf = float(cues_body[ai, di, 0] > 0.38 or vis_mem[ai, di, 2] > 0.16)
                                    if sk_d == SKILL_CHASE:
                                        prev_cmd[ai, di, :3] = [
                                            float(np.clip((bxm + chase_off[ai, di, 0]) / CHASE_POS_SCALE, -1., 1.)) * pf,
                                            float(np.clip((bym + chase_off[ai, di, 1]) / CHASE_POS_SCALE, -1., 1.)) * pf,
                                            pf
                                        ]
                                    elif sk_d == SKILL_DRIBBLE:
                                        prev_cmd[ai, di, :2] = [
                                            float(np.clip(bxm / DRIBBLE_DX_SCALE + 0.18 * prev_st[ai, di, 0], 0.22, 0.90)),
                                            float(np.clip(bym / DRIBBLE_DY_SCALE + 0.28 * prev_st[ai, di, 1], -0.80, 0.80))
                                        ]
                                    else:
                                        prev_cmd[ai, di, :2] = [
                                            float(np.clip(bxm / ORBIT_POS_SCALE, -1., 1.)),
                                            float(np.clip(bym / ORBIT_POS_SCALE, -1., 1.))
                                        ]
                                    full_cmd[ai * NUM_DUCKS + di] = torch.from_numpy(prev_cmd[ai, di])

                    sens = dict(stereo_eyes = torch.from_numpy(sens_buf)) if self.has_stereo_skills else None
                    prop_flat = torch.from_numpy(rearrange(prop_buf, 'n d p -> (n d) p'))
                    low_flat = self.bank.step(prop_flat, cmd = full_cmd, sensors = sens, skill_ids = full_sk).numpy()
                    low = rearrange(low_flat, '(n d) j -> n d j', n = self.num_arenas, d = NUM_DUCKS)

                    ctrls = [
                        self._compute_ctrl(ai, low[ai], prev_sk[ai], head_ctrl[ai], head_active[ai])
                        for ai in range(m)
                    ]

                    def step_one(ai: int):
                        return step_physics(self.model, self.datas[ai], self.ah, low[ai], ctrl_override = ctrls[ai])

                    res_step = list(self.pool.map(step_one, range(m))) if exists(self.pool) else [step_one(ai) for ai in range(m)]

                    rst_bank = np.zeros(self.num_arenas * NUM_DUCKS, dtype = bool)
                    for ai, (ka, wa, da, ok) in enumerate(res_step):
                        kick_any[ai] = np.maximum(kick_any[ai], ka)
                        col_any[ai] = np.maximum(col_any[ai], np.maximum(wa, da))

                        d = self.datas[ai]
                        bx, by = float(d.qpos[self.ah.ball_qpos_adr]), float(d.qpos[self.ah.ball_qpos_adr + 1])
                        goal_a, goal_b, hit_goal = goal_flags(bx, by, ok)

                        if hit_goal:
                            if goal_a or goal_b:
                                gi = 0 if goal_a else 1
                                goals[ai, gi] += 1.
                                g_delta[ai, gi] += 1.
                            reset_arena(self.model, d, self.ah, rngs[ai], scenario_mix = (not ok) and scenario_mix, clean = False)
                            scored[ai] = True
                            prev_sk[ai] = -1
                            prev_st[ai] = 0.
                            prev_cmd[ai] = 0.
                            chase_off[ai] = 0.
                            vis_mem[ai] = 0.
                            kick_rem[ai] = 0
                            stand_rem[ai] = 0
                            head_active[ai] = False
                            st_age[ai] = 0
                            prev_up[ai] = 1.
                            st_valid[ai] = False
                            rst_bank[ai * NUM_DUCKS : (ai + 1) * NUM_DUCKS] = True

                    if rst_bank.any():
                        self.bank.reset(torch.from_numpy(rst_bank))
                    capture(ms * MACRO_SUBSTEPS + sub)

                rew_s = np.zeros((m, 2), dtype = np.float32)
                rew_l = np.zeros((m, 2), dtype = np.float32)
                is_final = ms == self.macro_steps - 1
                prev_tch[:] = kick_any
                prev_col[:] = col_any

                for ai in range(m):
                    d = self.datas[ai]
                    bx, by = float(d.qpos[self.ah.ball_qpos_adr]), float(d.qpos[self.ah.ball_qpos_adr + 1])
                    bvx, bvy = float(d.qvel[self.ah.ball_qvel_adr]), float(d.qvel[self.ah.ball_qvel_adr + 1])

                    gd_a = goal_advantage(bx, by)
                    gd_sum[ai] += gd_a
                    gd_last[ai] = gd_a

                    cur_sd = np.array([strike_dist(d, di, bx, by) for di in range(NUM_DUCKS)])
                    d_gd = 0. if scored[ai] else (gd_a - prev_gd[ai])
                    d_sd = np.zeros(NUM_DUCKS) if scored[ai] else (prev_sd[ai] - cur_sd)
                    prev_gd[ai] = gd_a
                    prev_sd[ai] = cur_sd

                    fall_ev = [0., 0.]
                    for di, sl in enumerate(self.ah.ducks):
                        up_v = trunk_upright(d, sl.trunk_body)
                        up_sum[ai, di] += up_v
                        spd_sum[ai, di] += float(np.linalg.norm(d.qvel[sl.qvel_adr : sl.qvel_adr + 2]))
                        touches[ai, di] += int(kick_any[ai, di] > 0)

                        r_tch = 0.
                        if kick_any[ai, di] > 0 and not scored[ai]:
                            tgx, tgy = sl.attack_sign * PITCH_HALF_X - bx, -by
                            v2g = (bvx * tgx + bvy * tgy) / max(1e-5, math.hypot(tgx, tgy))
                            r_tch = touch_vel_w * float(np.clip(v2g, -0.8, 2.2)) + (0.08 if v2g >= -0.05 else 0.)
                            fkicks[ai, di] += int(v2g > 0.25)

                        just_fell = (not scored[ai]) and prev_up[ai, di] >= 0.72 and up_v < 0.70
                        if just_fell:
                            fall_ev[di] = 1.
                            falls[ai, di] += 1

                        r_fall = (-fall_ev_pen if just_fell else 0.) + (
                            -fall_step_pen if up_v < 0.72 else (-0.02 if up_v < 0.84 else 0.)
                        )
                        r_rec = 0.20 if (not scored[ai] and prev_up[ai, di] < 0.72 and up_v >= 0.86) else 0.
                        prev_up[ai, di] = up_v

                        rew_s[ai, di] = (
                            strike_app_w * float(np.clip(d_sd[di], -0.30, 0.30))
                            + r_tch
                            + r_fall
                            + r_rec
                            - col_pen * float(col_any[ai, di])
                        )

                    tie_bonus = 2.5 * gd_a if (is_final and goals[ai, 0] == goals[ai, 1]) else 0.
                    long_a = goal_reward * (g_delta[ai, 0] - g_delta[ai, 1]) + prog_w * d_gd + tie_bonus
                    rew_l[ai, 0] = long_a - fall_long_pen * fall_ev[0]
                    rew_l[ai, 1] = -long_a - fall_long_pen * fall_ev[1]

                if exists(on_transition):
                    on_transition(ms, rew_s, rew_l, scored, dec_mask, is_final)
                kickoff_rst = scored.copy()
        finally:
            if exists(ren):
                ren.close()

        T = float(self.macro_steps)
        return [
            MatchSummary(
                goals_a = float(goals[i, 0]),
                goals_b = float(goals[i, 1]),
                touches_a = int(touches[i, 0]),
                touches_b = int(touches[i, 1]),
                fwd_kicks_a = int(fkicks[i, 0]),
                fwd_kicks_b = int(fkicks[i, 1]),
                upright_a = round(float(up_sum[i, 0] / T), 3),
                upright_b = round(float(up_sum[i, 1] / T), 3),
                falls_a = int(falls[i, 0]),
                falls_b = int(falls[i, 1]),
                gd_mean_a = round(float(gd_sum[i] / T), 3),
                gd_last_a = round(float(gd_last[i]), 3),
                mean_spd_a = round(float(spd_sum[i, 0] / T), 3),
                mean_spd_b = round(float(spd_sum[i, 1] / T), 3),
                skill_pct_a = [round(float(100. * x / max(1., sk_hist[i, 0].sum())), 1) for x in sk_hist[i, 0]],
                skill_pct_b = [round(float(100. * x / max(1., sk_hist[i, 1].sum())), 1) for x in sk_hist[i, 1]]
            )
            for i in range(m)
        ]

    def save_match_video(
        self,
        seed: int,
        policy_fn: Callable,
        out_mp4: Path,
        *,
        labels: tuple[str, str] = ('BLUE', 'RED')
    ) -> MatchSummary:
        frames: list[np.ndarray] = []
        res = self.run_matches([seed], policy_fn, record_frames = frames, labels = labels)[0]
        out_mp4.parent.mkdir(parents = True, exist_ok = True)
        imageio.mimsave(out_mp4, frames + [frames[-1]] * 10, fps = 25)

        idxs = np.linspace(0, len(frames) - 1, min(6, len(frames))).round().astype(int)
        top = np.concatenate([frames[i] for i in idxs[:3]], axis = 1)
        bot = np.concatenate([frames[i] for i in idxs[3:6]], axis = 1)
        Image.fromarray(np.concatenate([top, bot], axis = 0)).save(out_mp4.with_suffix('.png'))
        return res

# networks

class SoccerActor(Module):
    """100% onboard 2-eye stereo GRU commander with ball-anchored steer residual & training-only aux head."""

    def __init__(self, *, hidden_dim: int = 128, emb_proj_dim: int = 32):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.polar_dim = DIM_POLAR + NUM_SKILLS + 6
        self.emb_dim = DIM_STEREO_EMBED

        self.polar_net = Sequential(Linear(self.polar_dim, 96), LayerNorm(96), SiLU())
        self.emb_net = Sequential(Linear(self.emb_dim, emb_proj_dim), LayerNorm(emb_proj_dim), SiLU())
        self.gru = nn.GRU(96 + emb_proj_dim, self.hidden_dim, batch_first = True)
        self.head_norm = LayerNorm(self.hidden_dim)
        self.skill_head = Linear(self.hidden_dim, NUM_SKILLS)
        self.steer_mean = Linear(self.hidden_dim, 3)
        self.steer_log_std = nn.Parameter(torch.full((3,), -1.35))
        self.aux_head = Sequential(Linear(self.hidden_dim, 64), SiLU(), Linear(64, DIM_AUX))

        ortho_init(self.polar_net[0])
        ortho_init(self.emb_net[0])
        init_gru(self.gru)
        ortho_init(self.skill_head, 0.05)
        ortho_init(self.steer_mean, 0.05)
        ortho_init(self.aux_head[0])
        ortho_init(self.aux_head[2], 0.5)

    def init_hidden(self, batch_size: int, device: torch.device) -> Tensor:
        return torch.zeros((1, batch_size, self.hidden_dim), device = device)

    def _encode(self, obs: Tensor) -> Tensor:
        polar_feat = self.polar_net(obs[..., :self.polar_dim])
        emb_feat = self.emb_net(obs[..., self.polar_dim : self.polar_dim + self.emb_dim])
        return cat((polar_feat, emb_feat), dim = -1)

    def _heads(self, out: Tensor, obs: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        z = self.head_norm(out)
        sk_logits = self.skill_head(z).masked_fill(~onboard_skill_mask(obs), -1e9)
        st_mean = torch.tanh(self.steer_mean(z))
        st_std = self.steer_log_std.clamp(-2.2, -0.55).exp().expand_as(st_mean)
        return sk_logits, st_mean, st_std, z

    def forward_step(self, obs: Tensor, h: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        out, h_next = self.gru(rearrange(self._encode(obs), 'b d -> b 1 d'), h)
        sk_logits, st_mean, st_std, _ = self._heads(rearrange(out, 'b 1 d -> b d'), obs)
        return sk_logits, st_mean, st_std, h_next

    def forward_seq(self, obs: Tensor, h0: Tensor, reset_before: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        return self._heads(run_gru_seq(self.gru, self._encode(obs), h0, reset_before), obs)

    @torch.no_grad()
    def act(
        self,
        obs: Tensor,
        h: Tensor,
        *,
        deterministic: bool = False,
        zero_gru: bool = False
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        h_in = torch.zeros_like(h) if zero_gru else h
        sk_logits, st_mean, st_std, h_next = self.forward_step(obs, h_in)

        d_sk, d_st = Categorical(logits = sk_logits), Normal(st_mean, st_std)
        a_sk = sk_logits.argmax(dim = -1) if deterministic else d_sk.sample()
        a_st = st_mean if deterministic else d_st.sample()
        lp = cat((d_sk.log_prob(a_sk).unsqueeze(-1), d_st.log_prob(a_st) * steer_active_mask(a_sk)), dim = -1)
        return a_sk, a_st, lp, (torch.zeros_like(h_next) if zero_gru else h_next)

    def evaluate_seq(self, obs: Tensor, h0: Tensor, reset_before: Tensor, a_sk: Tensor, a_st: Tensor):
        sk_logits, st_mean, st_std, z = self.forward_seq(obs, h0, reset_before)
        d_sk, d_st = Categorical(logits = sk_logits), Normal(st_mean, st_std)
        mask = steer_active_mask(a_sk)
        lp = cat((d_sk.log_prob(a_sk).unsqueeze(-1), d_st.log_prob(a_st) * mask), dim = -1)
        ent = d_sk.entropy() + 0.12 * reduce(d_st.entropy() * mask, '... d -> ...', 'sum')
        return lp, ent, self.aux_head(z), sk_logits, st_mean

class SoccerCritic(Module):
    """Training-only asymmetric centralized 2-lane GRU critic."""

    def __init__(self, *, hidden_dim: int = 128, num_lanes: int = 2):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.in_net = Sequential(Linear(DIM_CRITIC_OBS, 160), LayerNorm(160), SiLU())
        self.gru = nn.GRU(160, self.hidden_dim, batch_first = True)
        self.head = Sequential(LayerNorm(self.hidden_dim), Linear(self.hidden_dim, 64), SiLU(), Linear(64, num_lanes))

        ortho_init(self.in_net[0])
        init_gru(self.gru)
        ortho_init(self.head[1])
        ortho_init(self.head[3], 1.)

    def init_hidden(self, batch_size: int, device: torch.device) -> Tensor:
        return torch.zeros((1, batch_size, self.hidden_dim), device = device)

    def forward_step(self, obs: Tensor, h: Tensor) -> tuple[Tensor, Tensor]:
        out, h_next = self.gru(rearrange(self.in_net(obs), 'b d -> b 1 d'), h)
        return self.head(rearrange(out, 'b 1 d -> b d')), h_next

    def forward_seq(self, obs: Tensor, h0: Tensor, reset_before: Tensor) -> Tensor:
        return self.head(run_gru_seq(self.gru, self.in_net(obs), h0, reset_before))

class MacroImaginer(Module):
    """`supermimic_pytorch.WorldModel` over 2.5 Hz macro soccer transitions for differentiable BPTT."""

    def __init__(self, *, hidden: int = 256):
        super().__init__()
        self.wm = WorldModel(
            dim_state = DIM_WM_STATE,
            dim_action = DIM_WM_ACTION,
            dim_sim_context = 0,
            dim_hiddens = (hidden, hidden, hidden),
            normed_mlp = True,
            pred_residual_state = True,
            pred_terminal = False,
            pred_reward = False
        )
        self.rew_head = Sequential(Linear(DIM_WM_STATE + DIM_WM_ACTION, 128), LayerNorm(128), SiLU(), Linear(128, 2))
        self.val_head = Sequential(Linear(DIM_WM_STATE, 128), LayerNorm(128), SiLU(), Linear(128, 2))
        self.ema_mse = 1.

    def predict_next(self, s_t: Tensor, a_t: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        s_next = self.wm(s_t, a_t).state
        return s_next, self.rew_head(cat((s_t, a_t), dim = -1)), self.val_head(s_next)

class EloPool:
    """AlphaStar-style Elo-PFSP historical opponent pool."""

    def __init__(self, max_size: int = 28, power: float = 2.):
        self.max_size = int(max_size)
        self.power = float(power)
        self.entries: list[dict] = []
        self.cur_elo = 1000.

    def add(self, actor: SoccerActor, iteration: int, tag: str = 'main', elo: float | None = None):
        self.entries.append(dict(
            iter = int(iteration),
            tag = tag,
            elo = float(default(elo, self.cur_elo)),
            sd = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()},
            wr = 0.5,
            games = 0
        ))
        if len(self.entries) > self.max_size:
            easiest = 1 + int(np.argmax([e['wr'] for e in self.entries[1:]]))
            self.entries.pop(easiest)

    def sample(self, k: int, rng: np.random.Generator) -> list[int]:
        if not self.entries or k <= 0:
            return []
        weights = np.array([(1. - e['wr']) ** self.power + 0.08 for e in self.entries], dtype = np.float64)
        return [int(i) for i in rng.choice(len(self.entries), size = k, replace = True, p = weights / weights.sum())]

    def record(self, idx: int, sc: float, so: float):
        if not (0 <= idx < len(self.entries)):
            return
        y = 1. if sc > so else (0. if sc < so else 0.5)
        entry = self.entries[idx]
        entry['games'] += 1
        alpha = max(0.08, 1. / (entry['games'] + 2))
        entry['wr'] = (1. - alpha) * entry['wr'] + alpha * y
        delta = 16. * (y - 1. / (1. + 10. ** ((entry['elo'] - self.cur_elo) / 400.)))
        self.cur_elo += delta
        entry['elo'] -= delta

# stage-1 50 hz court skill hardener

def _skill_fwd_cached(skill: SkillActor, trunk_in: Tensor, s_emb: Tensor) -> Tensor:
    hid = skill._run_hidden(trunk_in, skill.sensor_to_hid(s_emb))
    return (skill.net.layers[-1](hid) + skill.sensor_to_act(s_emb)).tanh()

HARDENABLE_SKILLS = ('chase_ball', 'dribble', 'kick', 'orbit_ball')

# Per-skill (push_scale, ball_perturb_scale) multipliers calibrated to preserve speed & strike power
SKILL_HARDEN_PERTURB: dict[str, tuple[float, float]] = dict(
    dribble = (1.00, 1.00),
    orbit_ball = (0.95, 0.60),
    chase_ball = (0.46, 0.50),
    kick = (0.65, 0.70)
)

# (approach_w, approach_clip, progress_w, touch_base, touch_vel_w, vel_clip, own_goal, opp_goal)
BALL_REWARD_SPEC: dict[str, tuple] = dict(
    chase_ball = (2.8, (-0.45, 0.55), 1.5, 0.35, 0.40, (-0.5, 1.8), 4.,  0.0),
    dribble    = (1.6, (-0.35, 0.45), 5.5, 0.30, 0.65, (-0.6, 2.0), 7., -2.5),
    kick       = (1.2, (-0.30, 0.40), 6.5, 0.55, 1.10, (-0.4, 2.5), 8., -2.0)
)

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

    def apply(self, model: mujoco.MjModel, data: mujoco.MjData, rng: np.random.Generator):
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

def _shove_vec(az: float, vm: float, wm: float) -> tuple[list[float], list[float]]:
    ca, sa = math.cos(az), math.sin(az)
    return [vm * ca, vm * sa], [-wm * sa, wm * ca]

def adversarial_duck_azimuth(
    data: mujoco.MjData,
    sl: DuckSlot,
    rng: np.random.Generator,
    critic_ang_grad: np.ndarray | None = None
) -> float:
    """Target a MicroDuck's live tipping mode from trunk lean, critic roll/pitch sensitivity, or velocity."""
    lean = rearrange(data.xmat[sl.trunk_body], '(i j) -> i j', i = 3, j = 3)[:2, 2]
    if np.linalg.norm(lean) > 0.05:
        return math.atan2(lean[1], lean[0]) + float(rng.uniform(-0.26, 0.26))

    if exists(critic_ang_grad) and np.linalg.norm(critic_ang_grad) > 1e-6:
        yaw = yaw_from_quat(data.qpos[sl.qpos_adr + 3 : sl.qpos_adr + 7])
        fx_w, fy_w = rotate_2d(-float(critic_ang_grad[1]), float(critic_ang_grad[0]), math.cos(yaw), math.sin(yaw))
        if math.hypot(fx_w, fy_w) > 1e-6:
            return math.atan2(fy_w, fx_w) + float(rng.uniform(-0.28, 0.28))

    vel = data.qvel[sl.qvel_adr : sl.qvel_adr + 2]
    if np.linalg.norm(vel) > 0.12:
        side = 1. if rng.random() < 0.5 else -1.
        return math.atan2(vel[1], vel[0]) + side * (0.5 * math.pi) + float(rng.uniform(-0.30, 0.30))

    return float(rng.uniform(-math.pi, math.pi))

def _sample_arena_pushes(
    datas: list[mujoco.MjData],
    ah: ArenaHandles,
    critic: Module,
    crt_in: Tensor,
    rng: np.random.Generator,
    *,
    push_prob: float,
    push_mag: float,
    adv_push_prob: float,
    adv_ramp: float,
    use_critic: bool
) -> tuple[np.ndarray, np.ndarray]:
    n = len(datas)
    pushes = np.zeros((n, 2, 2), dtype = np.float32)
    pushes_ang = np.zeros((n, 2, 2), dtype = np.float32)

    pm = rng.random((n, 2)) < push_prob
    if not pm.any():
        return pushes, pushes_ang

    crt_ang_g = None
    if adv_push_prob > 0. and use_critic:
        with torch.enable_grad():
            c_var = crt_in.detach().clone().requires_grad_(True)
            g_c, = torch.autograd.grad(critic(c_var).sum(), c_var)
            crt_ang_g = rearrange(g_c.detach().numpy()[:, 3:5], '(n d) c -> n d c', n = n, d = 2)

    for ai, di in np.argwhere(pm):
        if adv_push_prob > 0. and rng.random() < adv_push_prob:
            cg = crt_ang_g[ai, di] if exists(crt_ang_g) else None
            az = adversarial_duck_azimuth(datas[ai], ah.ducks[di], rng, cg)
            vm = float(rng.uniform(0.55, 1.)) * push_mag * adv_ramp
            wm = float(rng.uniform(0.55, 1.)) * 1.45 * adv_ramp
            pushes[ai, di], pushes_ang[ai, di] = _shove_vec(az, vm, wm)
        else:
            pushes[ai, di] = rng.uniform(-0.18, 0.18, size = 2) * adv_ramp

    return pushes, pushes_ang

def _sample_ball_pokes(
    datas: list[mujoco.MjData],
    ah: ArenaHandles,
    ball_cd: np.ndarray,
    rng: np.random.Generator,
    scale: float
) -> np.ndarray:
    ball_pushes = np.zeros((len(datas), 2), dtype = np.float32)
    if scale <= 0.:
        return ball_pushes

    ball_cd[:] = np.maximum(0, ball_cd - 1)
    for ai in np.flatnonzero(ball_cd <= 0):
        d = datas[ai]
        bxy = d.qpos[ah.ball_qpos_adr : ah.ball_qpos_adr + 2]
        diffs = [bxy - d.xpos[sl.trunk_body, :2] for sl in ah.ducks]
        dists = [float(np.linalg.norm(v)) for v in diffs]
        if min(dists) < 0.28 and rng.random() < 0.045:
            diff = diffs[int(np.argmin(dists))]
            side = 1. if rng.random() < 0.5 else -1.
            az = math.atan2(diff[1], diff[0]) + side * float(rng.uniform(0.85, 2.15))
            v = float(rng.uniform(0.14, 0.30)) * scale
            ball_pushes[ai] = [v * math.cos(az), v * math.sin(az)]
            ball_cd[ai] = int(rng.integers(32, 68))

    return ball_pushes

def harden_skill(
    task_name: str,
    *,
    src_skills_root: str | Path | None = None,
    dst_skills_root: str = str(HARDENED_SKILLS_DIR),
    iters: int = 25,
    num_arenas: int = 16,
    ep_steps: int = 400,
    ppo_epochs: int = 4,
    batch_size: int = 512,
    lr_actor: float = 1.6e-4,
    lr_critic: float = 8e-4,
    push_prob: float = 0.012,
    push_mag: float = 0.24,
    adv_push_prob: float = 0.65,
    ball_perturb: float = 0.50,
    phys_dr: float = 0.12,
    seed: int = 42
):
    """Fine-tune a soccer skill at 50 Hz in the 1v1 court with adversarial pushes, ball pokes, and dynamics DR."""
    assert task_name in HARDENABLE_SKILLS, f'task_name must be one of {HARDENABLE_SKILLS}, got {task_name!r}'
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)

    src_root = resolve_skills_root(src_skills_root, prefer_hardened = False)
    dst_root = Path(dst_skills_root)
    sync_missing_skills(dst_root, src_root)

    skill, _, meta = load_skill(src_root / task_name, device = 'cpu', sensor_encoder_factory = skill_sensor_factory)
    skill.sensor_encoder.eval()
    freeze(skill.sensor_encoder)

    log_std = nn.Parameter(torch.full((NUM_JOINTS,), -2.40))
    act_params = [*skill.net.parameters(), *skill.sensor_to_hid.parameters(), *skill.sensor_to_act.parameters(), log_std]
    critic = Sequential(
        Linear(DIM_PRIV_50HZ + DIM_CMD, 256), LayerNorm(256), SiLU(),
        Linear(256, 256), LayerNorm(256), SiLU(),
        Linear(256, 1)
    )
    opt_a = AdamW(act_params, lr = lr_actor, eps = 1e-5, weight_decay = 1e-4)
    opt_c = AdamW(critic.parameters(), lr = lr_critic, eps = 1e-5, weight_decay = 1e-4)

    model = compile_soccer_model()
    dr = PhysicsDR(model, phys_dr)
    train_models = [compile_soccer_model() for _ in range(num_arenas)] if dr.scale > 0. else [model] * num_arenas
    ah = ArenaHandles(model)
    datas = [mujoco.MjData(m) for m in train_models]
    eval_datas = [mujoco.MjData(model) for _ in range(8)]
    vbufs = [np.zeros(6, dtype = np.float64) for _ in range(max(8, num_arenas))]
    rig = SoccerStereoRig(model, ah, max(8, num_arenas))
    pool = ThreadPoolExecutor(max_workers = min(8, max(8, num_arenas)))
    N = num_arenas * NUM_DUCKS
    orbit_dirs = np.ones((max(8, num_arenas), 2), dtype = np.float32)
    orbit_prev_phi = np.zeros((max(8, num_arenas), 2), dtype = np.float64)

    def _pose_facing(px: float, py: float, tx: float, ty: float, r_g: np.random.Generator, yaw_jit: float, rp_jit: float = 0.05):
        yaw = math.atan2(ty - py, tx - px) + float(r_g.uniform(-yaw_jit, yaw_jit))
        return (px, py, yaw, float(r_g.uniform(-rp_jit, rp_jit)), float(r_g.uniform(-rp_jit, rp_jit)), STAND_QPOS[2])

    def reset_drill(d: mujoco.MjData, r_g: np.random.Generator, *, m_use: mujoco.MjModel = model, ai: int = 0, is_eval: bool = False):
        if not is_eval:
            dr.apply(m_use, d, r_g)
        mujoco.mj_resetData(m_use, d)
        d.qvel[:] = 0.
        xl, yl = PITCH_HALF_X - 0.18, PITCH_HALF_Y - 0.18

        if task_name == 'kick':
            bx, by = float(r_g.uniform(-0.30, 0.35)), float(r_g.uniform(-0.35, 0.35))
            p0 = (float(np.clip(bx - r_g.uniform(0.11, 0.22), -xl, xl)), float(np.clip(by - r_g.uniform(-0.07, 0.07), -yl, yl)))
            p1 = (float(np.clip(bx + r_g.uniform(0.16, 0.32), -xl, xl)), float(np.clip(by + r_g.uniform(-0.18, 0.18), -yl, yl)))
            poses = [_pose_facing(*p0, bx, by, r_g, 0.18), _pose_facing(*p1, bx, by, r_g, 0.25)]
            bvel = (0., 0.) if is_eval else tuple(float(x) for x in r_g.uniform(-0.12, 0.12, 2))
            _set_ducks_and_ball(m_use, d, ah, r_g, poses, bx, by, bvel = bvel)
            if not is_eval:
                for sl in ah.ducks:
                    yaw = yaw_from_quat(d.qpos[sl.qpos_adr + 3 : sl.qpos_adr + 7])
                    d.qvel[sl.qvel_adr : sl.qvel_adr + 2] += float(r_g.uniform(0., 0.22)) * np.array([math.cos(yaw), math.sin(yaw)])
            return

        if task_name == 'orbit_ball':
            bx, by = float(r_g.uniform(-0.34, 0.34)), float(r_g.uniform(-0.26, 0.26))
            ang = float(r_g.uniform(-math.pi, math.pi))
            r0, r1 = float(r_g.uniform(0.24, 0.36)), float(r_g.uniform(0.28, 0.42))
            p0 = (float(np.clip(bx + r0 * math.cos(ang), -xl, xl)), float(np.clip(by + r0 * math.sin(ang), -yl, yl)))
            p1 = (float(np.clip(bx - r1 * math.cos(ang), -xl, xl)), float(np.clip(by - r1 * math.sin(ang), -yl, yl)))
            poses = [_pose_facing(*p0, bx, by, r_g, 0.35), _pose_facing(*p1, bx, by, r_g, 0.35)]
            _set_ducks_and_ball(m_use, d, ah, r_g, poses, bx, by, bvel = (0., 0.))
            orbit_dirs[ai] = [1. if r_g.random() < 0.5 else -1. for _ in range(2)]
            for di, sl in enumerate(ah.ducks):
                orbit_prev_phi[ai, di] = math.atan2(float(d.xpos[sl.trunk_body, 1]) - by, float(d.xpos[sl.trunk_body, 0]) - bx)
            return

        bx, by = float(r_g.uniform(-0.48, 0.48)), float(r_g.uniform(-0.45, 0.45))
        p0x = p0y = p1x = p1y = 0.
        for _ in range(12):
            p0x, p0y = float(r_g.uniform(-xl, xl)), float(r_g.uniform(-yl, yl))
            p1x, p1y = float(r_g.uniform(-xl, xl)), float(r_g.uniform(-yl, yl))
            if math.hypot(p0x - p1x, p0y - p1y) > 0.36 and math.hypot(p0x - bx, p0y - by) > 0.16 and math.hypot(p1x - bx, p1y - by) > 0.16:
                break

        poses = [_pose_facing(p0x, p0y, bx, by, r_g, 0.7, 0.04), _pose_facing(p1x, p1y, bx, by, r_g, 0.7, 0.04)]
        _set_ducks_and_ball(m_use, d, ah, r_g, poses, bx, by, bvel = tuple(float(x) for x in r_g.uniform(-0.2, 0.2, 2)))

    def make_cmd(ai: int, d_list: list[mujoco.MjData] = datas, use_strike: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        d = d_list[ai]
        bx, by = float(d.qpos[ah.ball_qpos_adr]), float(d.qpos[ah.ball_qpos_adr + 1])
        cmd = np.zeros((NUM_DUCKS, DIM_CMD), dtype = np.float32)
        tw = np.zeros((NUM_DUCKS, 2), dtype = np.float64)

        for di, sl in enumerate(ah.ducks):
            tx_w, ty_w = strike_point(bx, by, sl.attack_sign, margin = 0.10) if (exists(use_strike) and task_name == 'chase_ball' and use_strike[di]) else (bx, by)
            tw[di] = [tx_w, ty_w]

            yaw = yaw_from_quat(d.qpos[sl.qpos_adr + 3 : sl.qpos_adr + 7])
            txb, tyb = rotate_2d(tx_w - float(d.xpos[sl.trunk_body, 0]), ty_w - float(d.xpos[sl.trunk_body, 1]), math.cos(yaw), -math.sin(yaw))

            if task_name == 'chase_ball':
                cmd[di, :3] = [float(np.clip(txb / CHASE_POS_SCALE, -1., 1.)), float(np.clip(tyb / CHASE_POS_SCALE, -1., 1.)), 1.]
            elif task_name == 'dribble':
                cmd[di, :2] = [float(np.clip(txb / DRIBBLE_DX_SCALE, 0.22, 0.90)), float(np.clip(tyb / DRIBBLE_DY_SCALE, -0.80, 0.80))]
            elif task_name == 'kick':
                cmd[di, :2] = [float(np.clip(txb / KICK_DX_SCALE, 0.25, 1.)), float(np.clip(tyb / KICK_DY_SCALE, -1., 1.))]
            else:
                cmd[di, :3] = [float(np.clip(txb / ORBIT_POS_SCALE, -1., 1.)), float(np.clip(tyb / ORBIT_POS_SCALE, -1., 1.)), float(orbit_dirs[ai, di])]

        return cmd, tw

    def eval_24s(n_eval: int = 8, *, stress_push: bool = False) -> dict:
        skill.eval()
        ergs = [np.random.default_rng((930_000 if stress_push else 910_000) + i * 131 + 17) for i in range(n_eval)]
        for ai in range(n_eval):
            reset_drill(eval_datas[ai], ergs[ai], m_use = model, ai = ai, is_eval = True)

        p_h = np.zeros((n_eval, 2, SKILL_OBS_WIN, DIM_PROPRIO), dtype = np.float32)
        a_h = np.zeros((n_eval, 2, SKILL_ACT_WIN, NUM_JOINTS), dtype = np.float32)
        s_h = np.zeros((n_eval, 2, 2, 3 * STEREO_H * 2 * STEREO_W), dtype = np.float32)
        p_raw = np.zeros((n_eval, 2, DIM_PROPRIO), dtype = np.float32)
        val = np.zeros(n_eval, dtype = bool)
        sval = np.zeros(n_eval, dtype = bool)
        s_emb = torch.zeros((n_eval * 2, 64))

        falls = touches = goals = wall_s = 0
        up_s = spd_s = 0.

        with torch.no_grad():
            for tick in range(1200):
                for ai in range(n_eval):
                    extract_proprio(model, eval_datas[ai], ah, p_raw[ai], vbufs[ai])
                    if not val[ai]:
                        p_h[ai] = p_raw[ai, :, None, :]
                        a_h[ai] = 0.
                        val[ai] = True
                    else:
                        p_h[ai] = np.roll(p_h[ai], -1, axis = 1)
                        p_h[ai, :, -1] = p_raw[ai]

                if tick % 5 == 0 or not sval.all():
                    st = rig.render_all(eval_datas[:n_eval])
                    lr = rearrange(np.concatenate([st[:, :, 0], st[:, :, 1]], axis = -1), 'n d c h wp -> n d (c h wp)')
                    for ai in range(n_eval):
                        s_h[ai, :, 0] = lr[ai] if not sval[ai] else s_h[ai, :, 1]
                        s_h[ai, :, 1] = lr[ai]
                        sval[ai] = True
                    s_emb = skill.sensor_encoder(torch.from_numpy(rearrange(s_h, 'n d w f -> (n d) w f')))

                cmds = np.stack([make_cmd(ai, eval_datas)[0] for ai in range(n_eval)])
                tr_in = cat((
                    torch.from_numpy(rearrange(p_h * PROPRIO_INV_SCALE, 'n d w p -> (n d) (w p)')),
                    torch.from_numpy(rearrange(a_h, 'n d w j -> (n d) (w j)')),
                    torch.from_numpy(rearrange(cmds, 'n d c -> (n d) c'))
                ), dim = -1)

                act = rearrange(_skill_fwd_cached(skill, tr_in, s_emb).numpy(), '(n d) j -> n d j', n = n_eval, d = 2)
                a_h = np.roll(a_h, -1, axis = 2)
                a_h[:, :, -1] = act

                pushes_xy = np.zeros((n_eval, 2, 2), dtype = np.float32)
                pushes_ang = np.zeros((n_eval, 2, 2), dtype = np.float32)
                if stress_push and tick > 25 and tick % 55 == 0:
                    for ai in range(n_eval):
                        for di, sl in enumerate(ah.ducks):
                            az = adversarial_duck_azimuth(eval_datas[ai], sl, ergs[ai])
                            pushes_xy[ai, di], pushes_ang[ai, di] = _shove_vec(az, 0.24, 1.25)

                step_res = pool.map(
                    lambda i: step_physics(model, eval_datas[i], ah, act[i], pushes_xy[i], push_ang = pushes_ang[i]),
                    range(n_eval)
                )
                for ai, (ka, wa, _da, ok) in enumerate(step_res):
                    d = eval_datas[ai]
                    bx, by = float(d.qpos[ah.ball_qpos_adr]), float(d.qpos[ah.ball_qpos_adr + 1])
                    goal_a, goal_b, sc = goal_flags(bx, by, ok)
                    goals += int(goal_a or goal_b)
                    touches += int((ka > 0).sum())
                    wall_s += int((wa > 0).sum())

                    for di, sl in enumerate(ah.ducks):
                        u = trunk_upright(d, sl.trunk_body)
                        up_s += u
                        spd_s += float(np.linalg.norm(d.qvel[sl.qvel_adr : sl.qvel_adr + 2]))
                        if not sc and u < 0.62:
                            falls += 1
                            sc = True

                    if sc:
                        reset_drill(d, ergs[ai], m_use = model, ai = ai, is_eval = True)
                        val[ai] = sval[ai] = False

        den = n_eval * 2400.
        return dict(
            up = round(up_s / den, 3),
            falls = round(falls / (n_eval * 2), 2),
            spd = round(spd_s / den, 3),
            touches = round(touches / (n_eval * 2), 1),
            gpm = round(goals / n_eval, 2),
            wall_pct = round(100. * wall_s / den, 2)
        )

    def score_ev(e: dict, e_str: dict | None = None) -> float:
        is_scoring = task_name != 'orbit_ball'
        off_w = (0.08 * min(e['touches'], 20.) + 1.2 * e['gpm']) if is_scoring else 0.
        base = 4. * e['up'] - 1.2 * e['falls'] + 3. * min(e['spd'], 0.40) + off_w - 0.10 * e['wall_pct']
        if exists(e_str):
            str_off = (0.04 * min(e_str['touches'], 20.) + 0.8 * e_str['gpm']) if is_scoring else 0.
            base += 0.40 * (4. * e_str['up'] - 1.0 * e_str['falls'] + 1.5 * min(e_str['spd'], 0.40) + str_off)
        return base

    best_sd = copy.deepcopy(skill.state_dict())

    try:
        e0 = eval_24s(stress_push = False)
        e0_str = eval_24s(stress_push = True)
        best_sc = score_ev(e0, e0_str)
        print(f'[HARDEN {task_name} Iter 0] nom={e0} | adv_stress={e0_str} | score={best_sc:.3f}', flush = True)

        p_canon_tmp = np.zeros((2, DIM_PRIV_CANON), dtype = np.float32)
        p_tact_tmp = np.zeros((2, DIM_PRIV_TACTICAL), dtype = np.float32)
        zeros_2 = np.zeros(2, dtype = np.float32)
        ball_cd = np.zeros(num_arenas, dtype = np.int64)

        for it in range(1, iters + 1):
            frac = float(it - 1) / max(1., float(iters - 1))
            lr_now = lr_actor * (0.25 + 0.75 * 0.5 * (1. + math.cos(math.pi * frac)))
            for pg in opt_a.param_groups:
                pg['lr'] = lr_now
            adv_ramp = 0.55 + 0.45 * min(1., frac / 0.65)

            use_st = rng.random((num_arenas, 2)) < 0.50
            for ai in range(num_arenas):
                reset_drill(datas[ai], rng, m_use = train_models[ai], ai = ai, is_eval = False)
            ball_cd[:] = 15

            p_h = np.zeros((num_arenas, 2, SKILL_OBS_WIN, DIM_PROPRIO), dtype = np.float32)
            a_h = np.zeros((num_arenas, 2, SKILL_ACT_WIN, NUM_JOINTS), dtype = np.float32)
            prev_a = np.zeros((num_arenas, 2, NUM_JOINTS), dtype = np.float32)
            s_h = np.zeros((num_arenas, 2, 2, 3 * STEREO_H * 2 * STEREO_W), dtype = np.float32)
            p_raw = np.zeros((num_arenas, 2, DIM_PROPRIO), dtype = np.float32)
            priv_50 = np.zeros((num_arenas, 2, DIM_PRIV_50HZ), dtype = np.float32)
            val = np.zeros(num_arenas, dtype = bool)
            sval = np.zeros(num_arenas, dtype = bool)
            s_emb = torch.zeros((N, 64))

            b_tr = torch.zeros((N, ep_steps, SKILL_OBS_WIN * DIM_PROPRIO + SKILL_ACT_WIN * NUM_JOINTS + DIM_CMD))
            b_emb = torch.zeros((N, ep_steps, 64))
            b_crt = torch.zeros((N, ep_steps, DIM_PRIV_50HZ + DIM_CMD))
            b_act = torch.zeros((N, ep_steps, NUM_JOINTS))
            b_lp = torch.zeros((N, ep_steps, NUM_JOINTS))
            b_val = torch.zeros((N, ep_steps))
            b_rew = torch.zeros((N, ep_steps))
            b_term = torch.zeros((N, ep_steps), dtype = torch.bool)
            b_trunc = torch.zeros((N, ep_steps), dtype = torch.bool)

            prev_gd = np.array([
                goal_advantage(float(datas[ai].qpos[ah.ball_qpos_adr]), float(datas[ai].qpos[ah.ball_qpos_adr + 1]))
                for ai in range(num_arenas)
            ])
            prev_td = np.array([
                [
                    math.hypot(
                        float(datas[ai].qpos[ah.ball_qpos_adr] - datas[ai].xpos[sl.trunk_body, 0]),
                        float(datas[ai].qpos[ah.ball_qpos_adr + 1] - datas[ai].xpos[sl.trunk_body, 1])
                    )
                    for sl in ah.ducks
                ]
                for ai in range(num_arenas)
            ])

            skill.eval()
            critic.eval()

            with torch.no_grad():
                for t in range(ep_steps):
                    trem = float(ep_steps - t) / float(ep_steps)
                    for ai in range(num_arenas):
                        if task_name == 'orbit_ball' and t > 0 and t % 120 == 0:
                            orbit_dirs[ai] *= -1.
                        extract_proprio(train_models[ai], datas[ai], ah, p_raw[ai], vbufs[ai])
                        if not val[ai]:
                            p_h[ai] = p_raw[ai, :, None, :]
                            a_h[ai] = 0.
                            prev_a[ai] = 0.
                            val[ai] = True
                        else:
                            p_h[ai] = np.roll(p_h[ai], -1, axis = 1)
                            p_h[ai, :, -1] = p_raw[ai]

                        pack_privileged(datas[ai], ah, np.zeros(2, np.int64), 0., 0., trem, zeros_2, zeros_2, p_canon_tmp, p_tact_tmp)
                        priv_50[ai] = np.concatenate([p_raw[ai] * PROPRIO_INV_SCALE, prev_a[ai], p_tact_tmp], axis = -1)

                    if t % 5 == 0 or not sval.all():
                        st = rig.render_all(datas)
                        lr = rearrange(np.concatenate([st[:, :, 0], st[:, :, 1]], axis = -1), 'n d c h wp -> n d (c h wp)')
                        for ai in range(num_arenas):
                            s_h[ai, :, 0] = lr[ai] if not sval[ai] else s_h[ai, :, 1]
                            s_h[ai, :, 1] = lr[ai]
                            sval[ai] = True
                        s_emb = skill.sensor_encoder(torch.from_numpy(rearrange(s_h, 'n d w f -> (n d) w f')))

                    cmd_tw = [make_cmd(ai, datas, use_st[ai]) for ai in range(num_arenas)]
                    cmds = np.stack([x[0] for x in cmd_tw])
                    tw = np.stack([x[1] for x in cmd_tw])

                    tr_in = cat((
                        torch.from_numpy(rearrange(p_h * PROPRIO_INV_SCALE, 'n d w p -> (n d) (w p)')),
                        torch.from_numpy(rearrange(a_h, 'n d w j -> (n d) (w j)')),
                        torch.from_numpy(rearrange(cmds, 'n d c -> (n d) c'))
                    ), dim = -1)
                    crt_in = cat((
                        torch.from_numpy(rearrange(priv_50, 'n d p -> (n d) p')),
                        torch.from_numpy(rearrange(cmds, 'n d c -> (n d) c'))
                    ), dim = -1)

                    mean = _skill_fwd_cached(skill, tr_in, s_emb)
                    dist = Normal(mean, log_std.clamp(-3.2, -1.8).exp().expand_as(mean))
                    act_t = dist.sample()

                    b_tr[:, t] = tr_in
                    b_emb[:, t] = s_emb
                    b_crt[:, t] = crt_in
                    b_act[:, t] = act_t
                    b_lp[:, t] = dist.log_prob(act_t)
                    b_val[:, t] = critic(crt_in).squeeze(-1)

                    act_np = rearrange(act_t.clamp(-1., 1.).numpy(), '(n d) j -> n d j', n = num_arenas, d = 2)
                    da_sq = reduce((act_np - prev_a) ** 2, 'n d j -> n d', 'mean')
                    a_h = np.roll(a_h, -1, axis = 2)
                    a_h[:, :, -1] = prev_a[:] = act_np

                    pushes, pushes_ang = _sample_arena_pushes(
                        datas, ah, critic, crt_in, rng,
                        push_prob = push_prob, push_mag = push_mag, adv_push_prob = adv_push_prob,
                        adv_ramp = adv_ramp, use_critic = it >= 3
                    )
                    ball_scale = (ball_perturb * adv_ramp) if task_name in BALL_REWARD_SPEC else 0.
                    ball_pushes = _sample_ball_pokes(datas, ah, ball_cd, rng, ball_scale)

                    step_res = pool.map(
                        lambda i: step_physics(train_models[i], datas[i], ah, act_np[i], pushes[i], push_ang = pushes_ang[i], ball_push_xy = ball_pushes[i]),
                        range(num_arenas)
                    )
                    for ai, (ka, wa, da, ok) in enumerate(step_res):
                        d = datas[ai]
                        bx, by = float(d.qpos[ah.ball_qpos_adr]), float(d.qpos[ah.ball_qpos_adr + 1])
                        bvx, bvy = float(d.qvel[ah.ball_qvel_adr]), float(d.qvel[ah.ball_qvel_adr + 1])
                        gd = goal_advantage(bx, by)
                        ga, gb, sc = goal_flags(bx, by, ok)
                        d_gd = 0. if sc else (gd - prev_gd[ai])
                        prev_gd[ai] = gd

                        any_fell = False
                        for di, sl in enumerate(ah.ducks):
                            ti = ai * 2 + di
                            u = trunk_upright(d, sl.trunk_body)
                            td = math.hypot(tw[ai, di, 0] - float(d.xpos[sl.trunk_body, 0]), tw[ai, di, 1] - float(d.xpos[sl.trunk_body, 1]))
                            d_td = 0. if sc else (prev_td[ai, di] - td)
                            prev_td[ai, di] = td

                            fell = (not sc) and u < 0.62
                            any_fell = any_fell or fell
                            r_alive = (
                                0.14 * u * u
                                - 0.25 * float(wa[di])
                                - 0.18 * float(da[di])
                                - 0.08 * float(da_sq[ai, di])
                                - (4. if fell else 0.)
                            )

                            tgx, tgy = sl.attack_sign * PITCH_HALF_X - bx, -by
                            v2g = (bvx * tgx + bvy * tgy) / max(1e-5, math.hypot(tgx, tgy))
                            scored_own = (ga and di == 0) or (gb and di == 1)

                            if task_name in BALL_REWARD_SPEC:
                                w_app, app_c, w_prog, t_base, t_vel, vel_c, r_own, r_opp = BALL_REWARD_SPEC[task_name]
                                r_task = (
                                    w_app * float(np.clip(d_td / STEP_DT, *app_c)) * STEP_DT
                                    + w_prog * sl.attack_sign * d_gd
                                    + ((t_base + t_vel * float(np.clip(v2g, *vel_c))) if (ka[di] > 0 and not sc) else 0.)
                                    + (r_own if scored_own else (r_opp if (ga or gb) else 0.))
                                )
                            else:
                                px, py = float(d.xpos[sl.trunk_body, 0]), float(d.xpos[sl.trunk_body, 1])
                                phi = math.atan2(py - by, px - bx)
                                dphi = wrap_angle(phi - orbit_prev_phi[ai, di])
                                orbit_prev_phi[ai, di] = phi
                                yaw = yaw_from_quat(d.qpos[sl.qpos_adr + 3 : sl.qpos_adr + 7])
                                bearing = wrap_angle(math.atan2(by - py, bx - px) - yaw)
                                bdist = math.hypot(bx - px, by - py)
                                r_task = (
                                    0.35 * math.exp(-(bearing ** 2) / 0.16)
                                    + 0.30 * math.exp(-((bdist - 0.28) ** 2) / 0.025)
                                    + 0.45 * math.tanh((dphi / STEP_DT * float(orbit_dirs[ai, di])) / 0.85)
                                )

                            b_rew[ti, t] = float(r_alive + r_task)
                            b_term[ti, t] = bool(fell)
                            b_trunc[ti, t] = bool((sc or t == ep_steps - 1) and not fell)

                        if sc or any_fell:
                            reset_drill(d, rng, m_use = train_models[ai], ai = ai, is_eval = False)
                            use_st[ai] = rng.random(2) < 0.50
                            val[ai] = sval[ai] = False
                            ball_cd[ai] = 15
                            bx2, by2 = float(d.qpos[ah.ball_qpos_adr]), float(d.qpos[ah.ball_qpos_adr + 1])
                            prev_gd[ai] = goal_advantage(bx2, by2)
                            prev_td[ai] = [
                                math.hypot(bx2 - float(d.xpos[sl.trunk_body, 0]), by2 - float(d.xpos[sl.trunk_body, 1]))
                                for sl in ah.ducks
                            ]

            gae = calc_gae(
                rewards = b_rew, values = b_val, terminated = b_term, truncated = b_trunc,
                gamma = 0.985, lam = 0.95, finite_time = True, return_advantages = True, use_accelerated = False
            )
            tr_f = rearrange(b_tr, 'n t d -> (n t) d')
            emb_f = rearrange(b_emb, 'n t d -> (n t) d')
            crt_f = rearrange(b_crt, 'n t d -> (n t) d')
            act_f = rearrange(b_act, 'n t d -> (n t) d')
            olp_f = rearrange(b_lp, 'n t d -> (n t) d')
            ov_f = rearrange(b_val, 'n t -> (n t)')
            rets = rearrange(gae.returns, 'n t -> (n t)')
            advs = rearrange(gae.advantages, 'n t -> (n t)')

            skill.train()
            skill.sensor_encoder.eval()
            critic.train()

            for _ in range(ppo_epochs):
                perm = torch.from_numpy(rng.permutation(tr_f.shape[0]))
                for s0 in range(0, tr_f.shape[0], batch_size):
                    ib = perm[s0 : s0 + batch_size]
                    mean = _skill_fwd_cached(skill, tr_f[ib], emb_f[ib])
                    dist = Normal(mean, log_std.clamp(-3.2, -1.8).exp().expand_as(mean))

                    actor_loss = hpo_actor_loss(
                        dist.log_prob(act_f[ib]), olp_f[ib], advs[ib],
                        eps_clip = 0.15, target_scale = 1.25, normalize_advantages = True,
                        per_action_dim = True, log_ratio_clamp = (-8., 8.), min_advantage_std = 1e-6
                    ).mean()

                    opt_a.zero_grad(set_to_none = True)
                    (actor_loss - 0.001 * dist.entropy().mean()).backward()
                    nn.utils.clip_grad_norm_(act_params, 0.75)
                    opt_a.step()

                    val_loss = improved_value_clipping_fn(
                        critic(crt_f[ib]).squeeze(-1),
                        old_values = ov_f[ib], returns = rets[ib], clip = 1.5
                    )
                    opt_c.zero_grad(set_to_none = True)
                    (0.5 * val_loss).backward()
                    nn.utils.clip_grad_norm_(critic.parameters(), 0.75)
                    opt_c.step()

            if it % 5 == 0 or it == iters:
                ev = eval_24s(stress_push = False)
                ev_str = eval_24s(stress_push = True)
                sc = score_ev(ev, ev_str)
                if sc > best_sc:
                    best_sc = sc
                    best_sd = copy.deepcopy(skill.state_dict())
                print(f'[HARDEN {task_name} Iter {it:2d}/{iters}] nom={ev} | adv_stress={ev_str} | score={sc:.3f}', flush = True)

        skill.load_state_dict(best_sd)
        skill.eval()
        final_ev = eval_24s(stress_push = False)
        final_str = eval_24s(stress_push = True)
        metrics_out = dict(**final_ev, adv_stress = final_str)
        save_skill(dst_root / task_name, skill, base_init_hash = meta.get('base_init_hash'), metrics = metrics_out)
        print(f'[SAVED] {dst_root / task_name} ({(time.perf_counter() - t0) / 60.:.1f}m) | nom={final_ev} | adv_stress={final_str}', flush = True)
    finally:
        pool.shutdown(wait = False)

def harden_skills(
    skills: str | tuple[str, ...] | list[str] = ('chase_ball', 'dribble', 'kick', 'orbit_ball'),
    iters: int = 25,
    num_arenas: int = 16,
    src_skills_root: str | Path | None = None,
    dst_skills_root: str = str(HARDENED_SKILLS_DIR),
    push_mag: float = 0.24,
    adv_push_prob: float = 0.65,
    ball_perturb: float = 0.50,
    phys_dr: float = 0.12
):
    names = [s.strip() for s in skills.split(',') if s.strip()] if isinstance(skills, str) else list(skills)
    for idx, name in enumerate(names):
        push_s, ball_s = SKILL_HARDEN_PERTURB.get(name, (1., 1.))
        harden_skill(
            name,
            src_skills_root = src_skills_root,
            dst_skills_root = dst_skills_root,
            iters = iters,
            num_arenas = num_arenas,
            push_mag = push_mag * push_s,
            adv_push_prob = adv_push_prob,
            ball_perturb = ball_perturb * ball_s,
            phys_dr = phys_dr,
            seed = 42 + idx
        )

# self-play league & HPO + SuperMimic WM updates

class RolloutBuffer:
    def __init__(self, n: int, T: int, h_act: int, h_crt: int):
        self.act_obs = torch.zeros((n, T, DIM_ACTOR_OBS))
        self.crt_obs = torch.zeros((n, T, DIM_CRITIC_OBS))
        self.aux_tgt = torch.zeros((n, T, DIM_AUX))
        self.wm_s = torch.zeros((n, T, DIM_WM_STATE))
        self.h_act = torch.zeros((n, T, h_act))
        self.h_crt = torch.zeros((n, T, h_crt))
        self.rst = torch.zeros((n, T), dtype = torch.bool)
        self.a_sk = torch.zeros((n, T), dtype = torch.long)
        self.a_st = torch.zeros((n, T, 3))
        self.lp = torch.zeros((n, T, 4))
        self.vals = torch.zeros((n, 2, T))
        self.rews = torch.zeros((n, 2, T))
        self.term = torch.zeros((n, T), dtype = torch.bool)
        self.trunc = torch.zeros((n, T), dtype = torch.bool)
        self.dmask = torch.ones((n, T), dtype = torch.bool)

def hpo_update(
    *,
    actor: SoccerActor,
    critic: SoccerCritic,
    opt_a,
    opt_c,
    buf: RolloutBuffer,
    chunk_len: int,
    ppo_epochs: int,
    mb_chunks: int,
    gamma_s: float,
    lam_s: float,
    gamma_l: float,
    lam_l: float,
    w_s: float,
    w_l: float,
    ent_coef: float,
    aux_coef: float,
    vf_coef: float,
    rng: np.random.Generator,
    imaginer: MacroImaginer | None = None,
    opt_wm = None,
    wm_coef: float = 0.04,
    wm_ready: bool = False
) -> dict:
    gae = calc_gae(
        rewards = buf.rews, values = buf.vals, terminated = buf.term, truncated = buf.trunc,
        gamma = (gamma_s, gamma_l), lam = (lam_s, lam_l),
        finite_time = True, group_dim = 1, return_advantages = True, use_accelerated = False
    )
    rets, advs = gae.returns.detach(), gae.advantages.detach()

    wm_mse = 0.
    if exists(imaginer) and exists(opt_wm):
        imaginer.train()
        valid = rearrange((~(buf.term[:, :-1] | buf.trunc[:, :-1])) & buf.dmask[:, :-1], 'n t -> (n t)')
        s_f = rearrange(buf.wm_s[:, :-1], 'n t d -> (n t) d')[valid]
        sn_f = rearrange(buf.wm_s[:, 1:], 'n t d -> (n t) d')[valid]
        a_f = rearrange(
            cat((F.one_hot(buf.a_sk[:, :-1], NUM_SKILLS).float(), buf.a_st[:, :-1].clamp(-1., 1.)), dim = -1),
            'n t a -> (n t) a'
        )[valid]
        r_f = rearrange(buf.rews[:, :, :-1], 'n g t -> (n t) g')[valid]
        vt_f = rearrange(rets[:, :, 1:], 'n g t -> (n t) g')[valid]

        if s_f.shape[0] >= 64:
            mses = []
            for _ in range(4):
                perm = torch.from_numpy(rng.permutation(s_f.shape[0]))
                for st in range(0, s_f.shape[0], 256):
                    ib = perm[st : st + 256]
                    pred_s = imaginer.wm(s_f[ib], a_f[ib]).state
                    pred_r = imaginer.rew_head(cat((s_f[ib], a_f[ib]), dim = -1))
                    pred_v = imaginer.val_head(sn_f[ib])
                    wm_loss = (
                        F.smooth_l1_loss(pred_s, sn_f[ib])
                        + 0.5 * F.smooth_l1_loss(pred_r, r_f[ib])
                        + 0.25 * F.smooth_l1_loss(pred_v, vt_f[ib])
                    )
                    opt_wm.zero_grad(set_to_none = True)
                    wm_loss.backward()
                    nn.utils.clip_grad_norm_(imaginer.parameters(), 1.)
                    opt_wm.step()
                    mses.append(float(F.mse_loss(pred_s.detach(), sn_f[ib]).item()))

            wm_mse = float(np.mean(mses))
            imaginer.ema_mse = wm_mse if imaginer.ema_mse >= 0.99 else (0.8 * imaginer.ema_mse + 0.2 * wm_mse)
        imaginer.eval()

    def chunk(x: Tensor) -> Tensor:
        return rearrange(x, 'n (c l) ... -> (n c) l ...', l = chunk_len)

    def chunk_g(x: Tensor) -> Tensor:
        return rearrange(x, 'n g (c l) -> (n c) g l', l = chunk_len)

    c_ao, c_co, c_aux, c_wm = chunk(buf.act_obs), chunk(buf.crt_obs), chunk(buf.aux_tgt), chunk(buf.wm_s)
    c_ha = rearrange(buf.h_act, 'n (c l) h -> (n c) l h', l = chunk_len)[:, 0]
    c_hc = rearrange(buf.h_crt, 'n (c l) h -> (n c) l h', l = chunk_len)[:, 0]
    c_rst, c_ask, c_ast, c_olp, c_dm = chunk(buf.rst), chunk(buf.a_sk), chunk(buf.a_st), chunk(buf.lp), chunk(buf.dmask)
    c_ov, c_ret, c_adv = chunk_g(buf.vals), chunk_g(rets), chunk_g(advs)

    actor.train()
    critic.train()
    kls, auxs, ents = [], [], []
    stop = False
    wm_conf = float(np.clip(1. - imaginer.ema_mse / 0.08, 0., 1.)) if (exists(imaginer) and wm_ready) else 0.

    for _ in range(ppo_epochs):
        perm = rng.permutation(c_ao.shape[0])
        for st in range(0, c_ao.shape[0], mb_chunks):
            ib = torch.from_numpy(perm[st : st + mb_chunks])
            dm = c_dm[ib]
            nlp, ent_b, aux_p, sk_lg, st_m = actor.evaluate_seq(c_ao[ib], c_ha[ib].unsqueeze(0), c_rst[ib], c_ask[ib], c_ast[ib])

            with torch.no_grad():
                lr_t = reduce(nlp - c_olp[ib], 'b l d -> b l', 'sum')
                kl3 = float(((lr_t.exp() - 1.) - lr_t)[dm].mean().item()) if dm.any() else 0.
                kls.append(kl3)
                if kl3 > 0.15:
                    stop = True
                    break

            act_l = 4. * grouped_hpo_loss(nlp, c_olp[ib], c_adv[ib], mask = dm, loss_weights = (w_s, w_l))
            ent_m = ent_b[dm].mean() if dm.any() else ent_b.mean()
            aux_l = F.smooth_l1_loss(aux_p, c_aux[ib])

            wm_l = torch.zeros(())
            if exists(imaginer) and wm_conf > 0.05 and dm.any():
                probs = F.softmax(sk_lg, dim = -1)
                sk_st = 0.5 * (F.one_hot(sk_lg.argmax(-1), NUM_SKILLS).float() + probs - probs.detach()) + 0.5 * probs
                a_diff = cat((sk_st, st_m), dim = -1)

                with frozen(imaginer):
                    wm_flat = rearrange(c_wm[ib], 'b l d -> (b l) d')
                    sn_h, r_h, vn_h = imaginer.predict_next(wm_flat, rearrange(a_diff, 'b l a -> (b l) a'))

                j_wm = (
                    (0.35 * (r_h[:, 0] + gamma_s * vn_h[:, 0]) + 0.65 * (r_h[:, 1] + gamma_l * vn_h[:, 1])) / 8.
                    + 0.60 * (sn_h[:, 17] - wm_flat[:, 17])
                    + 0.25 * sn_h[:, 6]
                )
                wm_l = -(wm_coef * wm_conf) * j_wm[rearrange(dm, 'b l -> (b l)')].mean()

            opt_a.zero_grad(set_to_none = True)
            (act_l - ent_coef * ent_m + aux_coef * aux_l + wm_l).backward()
            nn.utils.clip_grad_norm_(actor.parameters(), 0.75)
            opt_a.step()

            v_pred = rearrange(critic.forward_seq(c_co[ib], c_hc[ib].unsqueeze(0), c_rst[ib]), 'b l g -> b g l')
            vf_l = improved_value_clipping_fn(v_pred, old_values = c_ov[ib], returns = c_ret[ib], clip = [2., 4.], group_dim = 1)
            opt_c.zero_grad(set_to_none = True)
            (vf_coef * vf_l).backward()
            nn.utils.clip_grad_norm_(critic.parameters(), 0.75)
            opt_c.step()

            auxs.append(float(aux_l.item()))
            ents.append(float(ent_m.item()))

        if stop:
            break

    return dict(
        aux = float(np.mean(auxs or [0.])),
        kl3 = float(np.mean(kls or [0.])),
        ent = float(np.mean(ents or [0.])),
        wm_mse = wm_mse,
        wm_conf = wm_conf
    )

# held-out baselines & evaluation

def blind_gen0_policy(obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = obs.shape[0]
    st = np.zeros((n, 3), dtype = np.float32)
    st[:, 0] = 0.25
    return np.full(n, SKILL_SPRINT, dtype = np.int64), st

def stereo_heuristic_policy(obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = obs.shape[0]
    sk = np.zeros(n, dtype = np.int64)
    st = np.zeros((n, 3), dtype = np.float32)

    for i in range(n):
        up, gyro, prev_st = float(obs[i, 0]), float(obs[i, 4]), float(obs[i, 5])
        bv = float(obs[i, 6])
        ba = float(obs[i, 8]) * 0.75
        bd = float(obs[i, 9]) * 1.5
        ink = float(obs[i, 11])
        mc, ms = float(obs[i, 13]), float(obs[i, 14])
        ma = float(obs[i, 12]) * math.pi / max(0.16, mc)

        facing_own = float(obs[i, 17]) > 0.55 and float(obs[i, 15]) < 0.35
        see_b = bv > 0.40
        known = see_b or mc > 0.20
        eb = ba if see_b else ma

        if up < 0.66 or (prev_st > 0.5 and (up < 0.90 or gyro > 0.42)):
            sk[i] = SKILL_STANDUP
        elif ink > 0.42 and see_b and not facing_own:
            sk[i] = SKILL_KICK
        elif see_b and facing_own and bd < 0.46:
            sk[i] = SKILL_ORBIT
        elif see_b and bd < 0.34 and abs(ba) < 0.35 and not facing_own:
            sk[i] = SKILL_DRIBBLE
        elif known:
            sk[i] = SKILL_CHASE
        else:
            sk[i] = SKILL_SPIN

        st[i] = [
            0.70,
            (-0.85 if ba >= 0. else 0.85) if sk[i] == SKILL_ORBIT else float(np.clip(ba / 0.45, -1., 1.)),
            float(np.clip(eb / 0.55, -1., 1.)) if known else (0.75 if ms >= 0. else -0.75)
        ]

    return sk, st

def make_match_policy(policy_a, policy_b, *, deterministic: bool = True, zero_gru_a: bool = False):
    """Wrap any pair of (`SoccerActor` | stateless baseline fn) into a batched `SoccerEnv` callback."""
    hs: list[Tensor | None] = [None, None]
    policies = (policy_a, policy_b)
    zgs = (zero_gru_a, False)

    def step_fn(act_obs, crt_obs, aux_tgt, wm_s, rst, step_idx):
        m = act_obs.shape[0]
        sk_out = np.zeros((m, 2), dtype = np.int64)
        st_out = np.zeros((m, 2, 3), dtype = np.float32)

        for slot, (pol, zg) in enumerate(zip(policies, zgs)):
            if isinstance(pol, SoccerActor):
                pol.eval()
                dev = next(pol.parameters()).device
                if not exists(hs[slot]) or hs[slot].shape[1] != m:
                    hs[slot] = pol.init_hidden(m, dev)
                elif rst.any():
                    hs[slot] = mask_hidden(hs[slot], torch.from_numpy(rst).to(dev))

                obs_t = torch.from_numpy(act_obs[:, slot]).to(dev)
                sk, st, _, hs[slot] = pol.act(obs_t, hs[slot], deterministic = deterministic, zero_gru = zg)
                sk_out[:, slot] = sk.cpu().numpy()
                st_out[:, slot] = st.cpu().numpy()
            else:
                sk_out[:, slot], st_out[:, slot] = pol(act_obs[:, slot])

        return sk_out, st_out

    return step_fn

def evaluate_matchup(
    env: SoccerEnv,
    actor: SoccerActor,
    opp,
    *,
    num_pairs: int = 6,
    seed_base: int = 800_000,
    zero_gru: bool = False
) -> tuple[dict, list[tuple[int, MatchSummary]]]:
    """Mirrored held-out evaluation (Blue & Red on each seed) or equi-gen mirror when `opp is actor`."""
    is_mirror = opp is actor
    seeds = [seed_base + i for i in range(2 * num_pairs if is_mirror else num_pairs)]
    sides = (True,) if is_mirror else (True, False)

    wins = draws = losses = 0
    gf = ga = gd_s = up_s = tch_s = fk_s = fall_s = spd_s = 0.
    sk_acc = np.zeros(NUM_SKILLS, dtype = np.float64)
    raw: list[tuple[int, MatchSummary]] = []

    for as_blue in sides:
        for s0 in range(0, len(seeds), env.num_arenas):
            chunk = seeds[s0 : s0 + env.num_arenas]
            fn = make_match_policy(actor, opp, zero_gru_a = zero_gru) if as_blue else make_match_policy(opp, actor)
            for sd, r in zip(chunk, env.run_matches(chunk, fn)):
                raw.append((sd, r))
                if is_mirror:
                    gf += r.goals_a + r.goals_b
                    tch_s += r.touches_a + r.touches_b
                    fk_s += r.fwd_kicks_a + r.fwd_kicks_b
                    up_s += 0.5 * (r.upright_a + r.upright_b)
                    fall_s += 0.5 * (r.falls_a + r.falls_b)
                    spd_s += 0.5 * (r.mean_spd_a + r.mean_spd_b)
                    sk_acc += 0.5 * (np.array(r.skill_pct_a) + np.array(r.skill_pct_b))
                else:
                    if as_blue:
                        sf, sa = r.goals_a, r.goals_b
                        gdv = 0.4 * r.gd_mean_a + 0.6 * r.gd_last_a
                        up_s += r.upright_a
                        fall_s += r.falls_a
                        tch_s += r.touches_a
                        fk_s += r.fwd_kicks_a
                        spd_s += r.mean_spd_a
                        sk_acc += np.array(r.skill_pct_a)
                    else:
                        sf, sa = r.goals_b, r.goals_a
                        gdv = -(0.4 * r.gd_mean_a + 0.6 * r.gd_last_a)
                        up_s += r.upright_b
                        fall_s += r.falls_b
                        tch_s += r.touches_b
                        fk_s += r.fwd_kicks_b
                        spd_s += r.mean_spd_b
                        sk_acc += np.array(r.skill_pct_b)

                    gf += sf
                    ga += sa
                    gd_s += gdv
                    wins += int(sf > sa)
                    losses += int(sf < sa)
                    draws += int(sf == sa)

    n = max(1, len(raw))
    base = dict(
        num_matches = len(raw),
        upright = round(up_s / n, 3),
        falls = round(fall_s / n, 2),
        touches = round(tch_s / n, 2),
        fwd_kicks = round(fk_s / n, 2),
        mean_spd = round(spd_s / n, 3),
        skill_pct = [round(float(x / n), 1) for x in sk_acc]
    )
    if is_mirror:
        return dict(gpm = round(gf / n, 3), **base), raw

    return dict(
        wins = wins,
        draws = draws,
        losses = losses,
        win_rate = round((wins + 0.5 * draws) / n, 3),
        goals_for = gf,
        goals_against = ga,
        goal_diff = round((gf - ga) / n, 3),
        gd_tie = round(gd_s / n, 3),
        **base
    ), raw

# training & cli

def train(
    *,
    out_dir: str = './results_microduck_soccer',
    skills_root: str | Path | None = None,
    stereo_ckpt: str | Path | None = None,
    resume_from: str | Path | None = None,
    iters: int = 200,
    num_arenas: int = 24,
    self_play_arenas: int = 12,
    exploiter_arenas: int = 4,
    match_seconds: float = 24.,
    actor_hidden: int = 128,
    critic_hidden: int = 128,
    chunk_len: int = 15,
    ppo_epochs: int = 6,
    mb_chunks: int = 32,
    lr_actor: tuple[float, float] = (9e-4, 2e-4),
    lr_critic: tuple[float, float] = (1.1e-3, 2.5e-4),
    ent_range: tuple[float, float] = (0.010, 0.002),
    use_supermimic_wm: bool = True,
    wm_coef: float = 0.04,
    snapshot_every: int = 4,
    exploiter_reset_every: int = 20,
    bench_every: int = 10,
    bench_pairs: int = 6,
    video_every: int = 20,
    seed: int = 42,
    skip_videos: bool = False
):
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    out_path = Path(out_dir)
    torch.manual_seed(seed)
    np.random.seed(seed)
    out_path.mkdir(parents = True, exist_ok = True)
    dev = torch.device('cpu')

    env = SoccerEnv(num_arenas = num_arenas, match_seconds = match_seconds, skills_root = skills_root, stereo_ckpt = stereo_ckpt)
    T = env.macro_steps
    pfsp_arenas = num_arenas - self_play_arenas - exploiter_arenas
    assert T % chunk_len == 0 and pfsp_arenas >= 0

    actor = SoccerActor(hidden_dim = actor_hidden).to(dev)
    critic = SoccerCritic(hidden_dim = critic_hidden).to(dev)
    me_actor, me_critic = (copy.deepcopy(actor), copy.deepcopy(critic)) if exploiter_arenas > 0 else (None, None)
    imaginer = MacroImaginer(hidden = 256).to(dev) if use_supermimic_wm else None

    opt_a = AdamW(actor.parameters(), lr = lr_actor[0], eps = 1e-5, weight_decay = 1e-4)
    opt_c = AdamW(critic.parameters(), lr = lr_critic[0], eps = 1e-5, weight_decay = 1e-4)
    opt_me_a = AdamW(me_actor.parameters(), lr = lr_actor[0] * 1.15, eps = 1e-5, weight_decay = 1e-4) if exists(me_actor) else None
    opt_me_c = AdamW(me_critic.parameters(), lr = lr_critic[0], eps = 1e-5, weight_decay = 1e-4) if exists(me_critic) else None
    opt_wm = AdamW(imaginer.parameters(), lr = 8e-4, eps = 1e-5, weight_decay = 1e-4) if exists(imaginer) else None

    pool = EloPool()
    start_iter = 0
    me_wr = 0.5
    best_score = -1e9
    best_iter = 0
    history: list[dict] = []
    benchmarks: list[dict] = []

    if exists(resume_from):
        ck = torch.load(Path(resume_from), map_location = 'cpu', weights_only = False)
        actor.load_state_dict(ck['actor'])
        if 'critic' in ck:
            critic.load_state_dict(ck['critic'])
        if exists(imaginer) and exists(ck.get('imaginer')):
            imaginer.load_state_dict(ck['imaginer'])
        if exists(me_actor):
            me_actor.load_state_dict(actor.state_dict())
            me_critic.load_state_dict(critic.state_dict())
        start_iter = int(ck.get('iter', 0))
        pool.cur_elo = float(ck.get('elo', 1000.))

    pool.add(actor, start_iter, tag = 'init')

    def bench_and_save(cur_it: int):
        nonlocal best_score, best_iter
        b0, _ = evaluate_matchup(env, actor, blind_gen0_policy, num_pairs = bench_pairs, seed_base = 700_000)
        bh, _ = evaluate_matchup(env, actor, stereo_heuristic_policy, num_pairs = bench_pairs, seed_base = 750_000)
        bm, _ = evaluate_matchup(env, actor, actor, num_pairs = max(4, bench_pairs), seed_base = 910_000)
        benchmarks.append(dict(iter = cur_it, vs_gen0 = b0, vs_heuristic = bh, mirror = bm))

        sc = (
            2.2 * bh['win_rate']
            + 0.70 * bh['goal_diff']
            + 1.4 * b0['win_rate']
            + 0.45 * min(bm['gpm'], 3.)
            + bm['upright']
            - 0.22 * bm['falls']
        )
        sk_m = ' '.join(f'{SKILL_TAGS[i]}={bm["skill_pct"][i]:.0f}%' for i in range(NUM_SKILLS) if bm['skill_pct'][i] >= 2.)
        print(
            f'[BENCH Iter {cur_it:3d}] vs_Gen0={b0["win_rate"]:.3f} ({b0["goals_for"]:.0f}-{b0["goals_against"]:.0f}) | '
            f'vs_Heur={bh["win_rate"]:.3f} ({bh["goals_for"]:.0f}-{bh["goals_against"]:.0f}) | '
            f'Mirror: gpm={bm["gpm"]:.2f} fk={bm["fwd_kicks"]:.1f} up={bm["upright"]:.3f} falls={bm["falls"]:.2f} [{sk_m}]',
            flush = True
        )

        payload = dict(
            iter = cur_it,
            actor = {k: v.detach().cpu() for k, v in actor.state_dict().items()},
            critic = {k: v.detach().cpu() for k, v in critic.state_dict().items()},
            imaginer = {k: v.detach().cpu() for k, v in imaginer.state_dict().items()} if exists(imaginer) else None,
            actor_hidden = actor_hidden,
            critic_hidden = critic_hidden,
            elo = pool.cur_elo,
            benchmarks = benchmarks
        )
        torch.save(payload, out_path / 'latest_checkpoint.pt')

        if (cur_it > start_iter and sc > best_score) or (cur_it == start_iter and not (out_path / 'best_checkpoint.pt').exists()):
            if cur_it > start_iter:
                best_score = sc
            best_iter = cur_it
            torch.save(payload, out_path / 'best_checkpoint.pt')

    try:
        bench_and_save(start_iter)

        for step_i in range(1, iters + 1):
            it = start_iter + step_i
            t_it = time.perf_counter()

            cos_w = 0.5 * (1. + math.cos(math.pi * float(step_i - 1) / max(1., float(iters - 1))))
            for pg in opt_a.param_groups:
                pg['lr'] = lr_actor[1] + (lr_actor[0] - lr_actor[1]) * cos_w
            for pg in opt_c.param_groups:
                pg['lr'] = lr_critic[1] + (lr_critic[0] - lr_critic[1]) * cos_w

            cur_ent = ent_range[1] + (ent_range[0] - ent_range[1]) * cos_w
            cur_app = 0.25 + 0.35 * cos_w
            fr = min(1., float(step_i - 1) / max(1., 0.45 * float(iters)))
            cur_fev = 0.28 + 0.37 * fr
            cur_flg = 0.15 + 0.20 * fr

            opp_idx = pool.sample(pfsp_arenas, rng)
            opps = []
            for oi in opp_idx:
                om = SoccerActor(hidden_dim = actor_hidden).to(dev)
                om.load_state_dict(pool.entries[oi]['sd'])
                om.eval()
                opps.append(om)

            main_slots = (
                [(ai, di) for ai in range(self_play_arenas) for di in range(2)]
                + [(self_play_arenas + k, k % 2) for k in range(pfsp_arenas)]
                + [(self_play_arenas + pfsp_arenas + k, k % 2) for k in range(exploiter_arenas)]
            )
            me_slots = [(self_play_arenas + pfsp_arenas + k, 1 - (k % 2)) for k in range(exploiter_arenas)]

            mb = RolloutBuffer(len(main_slots), T, actor_hidden, critic_hidden)
            eb = RolloutBuffer(len(me_slots), T, actor_hidden, critic_hidden) if me_slots else None

            actor.eval()
            critic.eval()
            ha_m = actor.init_hidden(len(main_slots), dev)
            hc_m = critic.init_hidden(len(main_slots), dev)
            h_opps = [om.init_hidden(1, dev) for om in opps]

            if exists(me_actor):
                me_actor.eval()
                me_critic.eval()
                ha_e = me_actor.init_hidden(len(me_slots), dev)
                hc_e = me_critic.init_hidden(len(me_slots), dev)
            else:
                ha_e = hc_e = None

            def rollout_step(ao_np, co_np, aux_np, wm_np, rst, t):
                nonlocal ha_m, hc_m, ha_e, hc_e
                sk_out = np.zeros((num_arenas, 2), dtype = np.int64)
                st_out = np.zeros((num_arenas, 2, 3), dtype = np.float32)

                def step_group(act_m, crt_m, buf, slots, ha, hc):
                    rm = np.array([bool(rst[ai]) for ai, _ in slots], dtype = bool)
                    if rm.any():
                        rm_t = torch.from_numpy(rm)
                        ha = mask_hidden(ha, rm_t)
                        hc = mask_hidden(hc, rm_t)

                    ao = torch.from_numpy(np.stack([ao_np[ai, di] for ai, di in slots]))
                    co = torch.from_numpy(np.stack([co_np[ai, di] for ai, di in slots]))
                    buf.act_obs[:, t] = ao
                    buf.crt_obs[:, t] = co
                    buf.aux_tgt[:, t] = torch.from_numpy(np.stack([aux_np[ai, di] for ai, di in slots]))
                    buf.wm_s[:, t] = torch.from_numpy(np.stack([wm_np[ai, di] for ai, di in slots]))
                    buf.h_act[:, t] = ha[0]
                    buf.h_crt[:, t] = hc[0]
                    buf.rst[:, t] = torch.from_numpy(rm)

                    ask, ast, lp, ha = act_m.act(ao, ha, deterministic = False)
                    val, hc = crt_m.forward_step(co, hc)
                    buf.a_sk[:, t] = ask
                    buf.a_st[:, t] = ast
                    buf.lp[:, t] = lp
                    buf.vals[:, :, t] = val

                    for ti, (ai, di) in enumerate(slots):
                        sk_out[ai, di] = int(ask[ti].item())
                        st_out[ai, di] = ast[ti].numpy()
                    return ha, hc

                ha_m, hc_m = step_group(actor, critic, mb, main_slots, ha_m, hc_m)
                if exists(me_actor) and exists(eb):
                    ha_e, hc_e = step_group(me_actor, me_critic, eb, me_slots, ha_e, hc_e)

                for k, om in enumerate(opps):
                    ai, odi = self_play_arenas + k, 1 - (k % 2)
                    if bool(rst[ai]):
                        h_opps[k] = om.init_hidden(1, dev)
                    osk, ost, _, h_opps[k] = om.act(torch.from_numpy(ao_np[ai, odi : odi + 1]), h_opps[k], deterministic = False)
                    sk_out[ai, odi] = int(osk[0].item())
                    st_out[ai, odi] = ost[0].numpy()

                return sk_out, st_out

            def on_trans(t, rs, rl, sc, dm, fin):
                for buf, slots in ((mb, main_slots), (eb, me_slots)):
                    if not exists(buf):
                        continue
                    for ti, (ai, di) in enumerate(slots):
                        buf.rews[ti, 0, t] = float(rs[ai, di])
                        buf.rews[ti, 1, t] = float(rl[ai, di])
                        buf.term[ti, t] = bool(fin)
                        buf.trunc[ti, t] = bool(sc[ai] and not fin)
                        buf.dmask[ti, t] = bool(dm[ai, di])

            match_seeds = [int(rng.integers(1, 500_000)) for _ in range(num_arenas)]
            sums = env.run_matches(
                match_seeds, rollout_step,
                scenario_mix = True,
                strike_app_w = cur_app,
                fall_ev_pen = cur_fev,
                fall_long_pen = cur_flg,
                on_transition = on_trans
            )

            for k, oi in enumerate(opp_idx):
                r = sums[self_play_arenas + k]
                sc_main, sc_opp = (r.goals_a, r.goals_b) if k % 2 == 0 else (r.goals_b, r.goals_a)
                pool.record(oi, sc_main, sc_opp)

            if exploiter_arenas > 0:
                pts = []
                for k in range(exploiter_arenas):
                    r = sums[self_play_arenas + pfsp_arenas + k]
                    sm, se = (r.goals_a, r.goals_b) if k % 2 == 0 else (r.goals_b, r.goals_a)
                    pts.append(1. if se > sm else (0. if se < sm else 0.5))
                me_wr = 0.85 * me_wr + 0.15 * float(np.mean(pts))

            st_m = hpo_update(
                actor = actor, critic = critic, opt_a = opt_a, opt_c = opt_c, buf = mb,
                chunk_len = chunk_len, ppo_epochs = ppo_epochs, mb_chunks = mb_chunks,
                gamma_s = 0.86, lam_s = 0.88, gamma_l = 0.986, lam_l = 0.95, w_s = 0.65, w_l = 1.,
                ent_coef = cur_ent, aux_coef = 0.25, vf_coef = 0.50, rng = rng,
                imaginer = imaginer, opt_wm = opt_wm, wm_coef = wm_coef, wm_ready = step_i >= 4
            )

            if exists(me_actor) and exists(eb):
                hpo_update(
                    actor = me_actor, critic = me_critic, opt_a = opt_me_a, opt_c = opt_me_c, buf = eb,
                    chunk_len = chunk_len, ppo_epochs = 4, mb_chunks = 16,
                    gamma_s = 0.86, lam_s = 0.88, gamma_l = 0.986, lam_l = 0.95, w_s = 0.55, w_l = 1.20,
                    ent_coef = cur_ent * 1.6, aux_coef = 0.25, vf_coef = 0.50, rng = rng
                )
                if step_i % exploiter_reset_every == 0 or (step_i >= 10 and me_wr >= 0.62):
                    pool.add(me_actor, it, tag = 'exploiter', elo = pool.cur_elo + 20.)
                    me_actor.load_state_dict(actor.state_dict())
                    me_critic.load_state_dict(critic.state_dict())
                    me_wr = 0.5

            if step_i % snapshot_every == 0:
                pool.add(actor, it, tag = 'main')

            sp = sums[:self_play_arenas] or sums
            gpm = float(np.mean([r.goals_a + r.goals_b for r in sp]))
            fk = float(np.mean([r.fwd_kicks_a + r.fwd_kicks_b for r in sp]))
            up_m = float(np.mean([0.5 * (r.upright_a + r.upright_b) for r in sp]))
            fall_m = float(np.mean([0.5 * (r.falls_a + r.falls_b) for r in sp]))
            sk_avg = np.mean([0.5 * (np.array(r.skill_pct_a) + np.array(r.skill_pct_b)) for r in sp], axis = 0)
            sk_s = ' '.join(f'{SKILL_TAGS[i]}={sk_avg[i]:.0f}%' for i in range(NUM_SKILLS) if sk_avg[i] >= 2.)

            history.append(dict(
                iter = it, gpm = round(gpm, 3), fk = round(fk, 2),
                up = round(up_m, 3), falls = round(fall_m, 2), elo = round(pool.cur_elo, 1),
                **{k: round(v, 4) for k, v in st_m.items()}
            ))
            print(
                f'Iter {it:3d}/{start_iter + iters} ({time.perf_counter() - t_it:4.1f}s) | '
                f'gpm={gpm:.2f} fk={fk:.1f} up={up_m:.3f} fall={fall_m:.2f} | '
                f'aux={st_m["aux"]:.3f} kl={st_m["kl3"]:.4f} elo={pool.cur_elo:.0f} | {sk_s}',
                flush = True
            )

            if step_i % bench_every == 0 or step_i == iters:
                bench_and_save(it)
                (out_path / 'metrics.json').write_text(
                    json.dumps(dict(best_iter = best_iter, history = history, benchmarks = benchmarks), indent = 2)
                )
            if not skip_videos and step_i % video_every == 0:
                env.save_match_video(
                    900_001, make_match_policy(actor, actor),
                    out_path / f'match_iter{it:03d}.mp4',
                    labels = (f'Iter{it}-Blue', f'Iter{it}-Red')
                )

        print(f'[DONE] finished in {(time.perf_counter() - t0) / 60.:.2f}m | best_iter={best_iter}', flush = True)
    finally:
        env.close()

def eval_full(
    *,
    ckpt: str,
    out_dir: str | None = None,
    skills_root: str | Path | None = None,
    stereo_ckpt: str | Path | None = None,
    num_pairs: int = 8,
    num_arenas: int = 16,
    save_videos: bool = True
):
    p = Path(ckpt)
    ck = torch.load(p, map_location = 'cpu', weights_only = False)
    it = int(ck.get('iter', 0))

    actor = SoccerActor(hidden_dim = int(ck.get('actor_hidden', 128)))
    actor.load_state_dict(ck['actor'])
    actor.eval()

    out_path = Path(default(out_dir, p.parent))
    out_path.mkdir(parents = True, exist_ok = True)
    env = SoccerEnv(num_arenas = num_arenas, match_seconds = 24., skills_root = skills_root, stereo_ckpt = stereo_ckpt)

    try:
        r0, _ = evaluate_matchup(env, actor, blind_gen0_policy, num_pairs = num_pairs, seed_base = 800_000)
        rh, _ = evaluate_matchup(env, actor, stereo_heuristic_policy, num_pairs = num_pairs, seed_base = 820_000)
        rh_ng, _ = evaluate_matchup(env, actor, stereo_heuristic_policy, num_pairs = num_pairs, seed_base = 820_000, zero_gru = True)
        rm, mir_list = evaluate_matchup(env, actor, actor, num_pairs = num_pairs, seed_base = 920_000)

        for lbl, r in (('vs Blind Gen-0', r0), ('vs StereoHeur (GRU ON)', rh), ('vs StereoHeur (GRU OFF)', rh_ng)):
            print(
                f'  {lbl:24s}: {r["wins"]}W-{r["draws"]}D-{r["losses"]}L | '
                f'{r["goals_for"]:.0f}-{r["goals_against"]:.0f} | '
                f'wr={r["win_rate"]:.3f} gd={r["goal_diff"]:+.3f} up={r["upright"]:.3f} falls={r["falls"]:.2f}',
                flush = True
            )
        print(
            f'  {"Equi-Gen Mirror":24s}: gpm={rm["gpm"]:.2f} tch={rm["touches"]:.1f} '
            f'fk={rm["fwd_kicks"]:.1f} up={rm["upright"]:.3f} falls={rm["falls"]:.2f}',
            flush = True
        )

        (out_path / 'eval_report.json').write_text(
            json.dumps(dict(ckpt = str(p), iter = it, vs_gen0 = r0, vs_heuristic = rh, vs_heuristic_gru_off = rh_ng, mirror = rm), indent = 2)
        )
        if save_videos:
            best_sd, _ = max(
                mir_list,
                key = lambda kv: (
                    2.5 * (kv[1].goals_a + kv[1].goals_b)
                    + 0.15 * (kv[1].touches_a + kv[1].touches_b)
                    + 2. * min(kv[1].upright_a, kv[1].upright_b)
                    - 0.8 * (kv[1].falls_a + kv[1].falls_b)
                    - 0.5 * abs(kv[1].goals_a - kv[1].goals_b)
                )
            )
            env.save_match_video(
                best_sd, make_match_policy(actor, actor),
                out_path / 'eval_mirror_top.mp4',
                labels = (f'Iter{it}-Blue', f'Iter{it}-Red')
            )
    finally:
        env.close()

def smoke():
    torch.manual_seed(0)
    act = SoccerActor(hidden_dim = 128).eval()

    obs = torch.randn(4, 16, DIM_ACTOR_OBS)
    obs[..., 0] = 0.96
    obs[..., 5] = 0.
    obs[..., 6] = 0.85

    rst = torch.zeros(4, 16, dtype = torch.bool)
    rst[:, 5] = True
    rst[1, 11] = True

    h = act.init_hidden(4, torch.device('cpu'))
    step_lgs, step_sms = [], []
    for t in range(16):
        h = mask_hidden(h, rst[:, t])
        lg, sm, _, h = act.forward_step(obs[:, t], h)
        step_lgs.append(lg)
        step_sms.append(sm)

    slg, ssm, _, _ = act.forward_seq(obs, act.init_hidden(4, torch.device('cpu')), rst)
    assert (torch.stack(step_lgs, dim = 1) - slg).abs().max().item() < 1e-5
    assert (torch.stack(step_sms, dim = 1) - ssm).abs().max().item() < 1e-5
    assert (slg[..., SKILL_STANDUP] < -1e8).all()
    assert (slg[..., SKILL_SPIN] < -1e8).all()
    assert (slg[..., SKILL_LOOK_BALL] < -1e8).all()

    obs_unseen = obs.clone()
    obs_unseen[..., 6] = 0.10
    mask_unseen = onboard_skill_mask(obs_unseen)
    assert mask_unseen[..., SKILL_LOOK_BALL].all()
    print('[SMOKE 1/2] GRU BPTT equivalence & onboard masks (incl. look_ball) PASS', flush = True)

    train(
        out_dir = '/tmp/supermimic_soccer_smoke',
        iters = 2,
        num_arenas = 6,
        self_play_arenas = 2,
        exploiter_arenas = 2,
        match_seconds = 12.,
        chunk_len = 15,
        ppo_epochs = 2,
        mb_chunks = 8,
        bench_every = 2,
        bench_pairs = 2,
        skip_videos = True
    )
    print('[SMOKE 2/2] SuperMimic-WM + x-ppo HPO 9-skill training & held-out eval PASS', flush = True)

if __name__ == '__main__':
    fire.Fire(dict(
        smoke = smoke,
        pretrain_stereo = pretrain_stereo_encoder,
        harden_skill = harden_skill,
        harden_skills = harden_skills,
        train = train,
        eval_full = eval_full
    ))
