# /// script
# requires-python = ">= 3.10"
# dependencies = [
#     "supermimic-pytorch>=0.3.2",
#     "memmap-replay-buffer>=0.3.0",
#     "mujoco>=3.2",
#     "ema-pytorch>=0.8.3",
#     "einops>=0.8.1",
#     "x-mlps-pytorch>=0.7.2",
#     "x-ppo>=0.1.4",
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
  5. `vision_dagger` /    - 3-camera VisionSimba (x-mlps-pytorch) student distilled via x-ppo
     `--distill-vision`     `DaggerDistiller` from a privileged teacher (zero privileged object
                            state at deployment; `--blind-student` runs a proprio-only control)

Selectable `--shape` objects: `cube` (default), `tri_prism`, `tetrahedron`, `octahedron`,
`dodecahedron`, `icosahedron` (each writes to `./results_allegro_se3/<shape>` with shape presets).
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
from torch.nn import Identity, Linear, Module, RMSNorm, SiLU, init
from torch.nn.utils import clip_grad_norm_, clip_grad_value_
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from einops import rearrange, repeat
from ema_pytorch import EMA
from memmap_replay_buffer import StreamReplayBuffer
from torch_einops_utils import frozen, pad_right_at_dim, safe_cat, temp_eval
from torch_einops_utils.shape import size
from x_mlps_pytorch import VisionSimba
from x_mlps_pytorch.normed_mlp import MLP as NormedMLP
from x_ppo import DaggerDistiller, mse_loss

from supermimic_pytorch import Critic, HistoryWindow, SuperMimic, WelfordNormalizer, WorldModel, WorldModelEnsemble, WorldModelTrainer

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

SHAPES = ('cube', 'tri_prism', 'tetrahedron', 'octahedron', 'dodecahedron', 'icosahedron')
SHARP_SHAPES = ('tri_prism', 'tetrahedron')

# Sharp-vertex shapes (r_out / r_in >= 2.0) use H=6 WM-BPTT to cross the initial exploration
# moat, then ground on exact-reward PPO once spin breaks out. `tetrahedron` (r_out / r_in = 3.0)
# adds an AR(0.85) WM warmup and Phase-1 breakout homotopy (eval & Phase-2 PPO stay exact).
DEFAULT_PRESET = dict(
    total_env_steps = 1_400_000,
    wm_horizon = 8,
    imag_horizon = 8,
    epistemic_penalty_weight = 1.0,
    ppo_init_std = 0.30,
    cotrain_max_action_std = 0.35,
    cotrain_kl_weight = 0.25,
    cotrain_ar_warmup_steps = 0,
    cotrain_breakout_homotopy = False,
    cotrain_polish_revs = None,
    polish_lr = 4.0e-5,
    polish_std = 0.22,
)

SHAPE_PRESETS = dict(
    default = DEFAULT_PRESET,
    sharp = dict(
        DEFAULT_PRESET,
        total_env_steps = 2_800_000,
        wm_horizon = 6,
        imag_horizon = 6,
        cotrain_polish_revs = 0.90,
        polish_lr = 1.1e-4,
        polish_std = 0.28,
    ),
    tetrahedron = dict(
        DEFAULT_PRESET,
        total_env_steps = 2_800_000,
        wm_horizon = 6,
        imag_horizon = 6,
        epistemic_penalty_weight = 0.50,
        ppo_init_std = 0.35,
        cotrain_max_action_std = 0.45,
        cotrain_kl_weight = 0.20,
        cotrain_ar_warmup_steps = 384,
        cotrain_breakout_homotopy = True,
        cotrain_polish_revs = 0.85,
        polish_lr = 1.5e-4,
        polish_std = 0.28,
    ),
)
SHAPE_PALETTE = (
    (0.96, 0.86, 0.18),  # yellow (+Z top)
    (0.90, 0.22, 0.22),  # red
    (0.18, 0.45, 0.88),  # blue
    (0.18, 0.72, 0.35),  # green
    (0.95, 0.55, 0.12),  # orange
    (0.70, 0.25, 0.82),  # purple
    (0.12, 0.74, 0.78),  # teal
    (0.93, 0.36, 0.62),  # coral-pink
    (0.55, 0.80, 0.18),  # lime
    (0.28, 0.34, 0.76),  # indigo
    (0.92, 0.68, 0.16),  # amber-gold
    (0.84, 0.24, 0.50),  # magenta
)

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
DIM_PROPRIO = NUM_JOINTS * 2                  # 32-d deployable hand proprioception ONLY: q_rel (16) + dq (16)
DIM_PRIV = DIM_STATE - DIM_PROPRIO            # 27-d privileged object state (teacher & training-only aux head)

VISION_NUM_VIEWS = 3
VISION_IMG_SIZE = 48
VISION_C = 3
VISION_CAM_AZIMUTHS = (15.0, 135.0, 255.0)    # 3 fixed cameras spaced 120 deg apart, centered on hand + object
VISION_CAM_ELEVATION = -38.0
VISION_CAM_DISTANCE = 0.255
VISION_CAM_LOOKAT_Z_OFFSET = 0.006

DROP_DIST_THR = 0.090  # cube center > 9.0 cm from settled palm center -> dropped!
DROP_Z_THR = 0.020     # cube center falls below 2.0 cm -> dropped!

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype = np.float64)
    return v / np.linalg.norm(v)

def drop_z_threshold(obj_target_z: float, base: float = DROP_Z_THR) -> float:
    return min(base, float(obj_target_z) - 0.034)

def default_out_dir(shape: str | None, out_dir: str | None) -> str:
    return out_dir or ('./results_allegro_se3' if shape in (None, 'cube') else f'./results_allegro_se3/{shape}')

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
    font_h = load_hud_font(13 if len(header) > 44 else 16)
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

def _rot_align(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    a, b = unit(v_from), unit(v_to)
    c = float(np.dot(a, b))
    if c > 1.0 - 1e-10:
        return np.eye(3)
    if c < -1.0 + 1e-10:
        seed = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = unit(seed - np.dot(seed, a) * a)
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    v = np.cross(a, b)
    s = np.linalg.norm(v)
    K = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + K + K @ K * ((1.0 - c) / (s * s))

def _convex_faces_from_normals(verts: np.ndarray, normals: list[np.ndarray], tol: float = 1e-5) -> list[list[int]]:
    faces = []
    for n in normals:
        n = unit(n)
        projs = verts @ n
        idx = np.flatnonzero(projs >= projs.max() - tol)
        pts = verts[idx]
        center = pts.mean(axis = 0)
        ref = pts[0] - center
        u = unit(ref - np.dot(ref, n) * n)
        v = np.cross(n, u)
        order = np.argsort(np.arctan2((pts - center) @ v, (pts - center) @ u))
        faces.append([int(idx[k]) for k in order])
    faces.sort(key = lambda f: -verts[f].mean(axis = 0)[2])
    return faces

def _graph_color_faces(faces: list[list[int]], num_colors: int) -> list[int]:
    n = len(faces)
    edge_to_faces: dict[tuple[int, int], list[int]] = {}
    for fi, f in enumerate(faces):
        for k in range(len(f)):
            a, b = f[k], f[(k + 1) % len(f)]
            edge_to_faces.setdefault((min(a, b), max(a, b)), []).append(fi)

    adj = [set() for _ in range(n)]
    for fs in edge_to_faces.values():
        if len(fs) == 2:
            adj[fs[0]].add(fs[1])
            adj[fs[1]].add(fs[0])

    colors = [-1] * n
    usage = [0] * num_colors
    colors[0] = 0
    usage[0] = 1
    for fi in range(1, n):
        used = {colors[nb] for nb in adj[fi] if colors[nb] >= 0}
        start = 1 if n <= num_colors else 0
        cands = [c for c in range(start, num_colors) if c not in used] or [c for c in range(num_colors) if c not in used]
        best = min(cands, key = lambda c: (usage[c], c))
        colors[fi] = best
        usage[best] += 1
    return colors

def make_polyhedron(shape: str) -> tuple[np.ndarray, list[list[int]], float]:
    """Exact vertices (V, 3), CCW polygon faces (+Z top face first when flat), and mass (kg)."""
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    inv_phi = 1.0 / phi

    if shape == 'tri_prism':
        r_xy, hz = 0.045, 0.035
        angles = [math.pi / 2.0 + 2.0 * math.pi * k / 3.0 for k in range(3)]
        verts = np.array(
            [[r_xy * math.cos(a), r_xy * math.sin(a),  hz] for a in angles]
            + [[r_xy * math.cos(a), r_xy * math.sin(a), -hz] for a in angles],
            dtype = np.float64,
        )
        faces = [[0, 1, 2], [5, 4, 3], [0, 3, 4, 1], [1, 4, 5, 2], [2, 5, 3, 0]]
        return verts, faces, 0.15

    if shape == 'tetrahedron':
        r_base = 0.059
        h = math.sqrt(2.0 / 3.0) * math.sqrt(3.0) * r_base
        angles = [math.pi / 2.0 + 2.0 * math.pi * k / 3.0 for k in range(3)]
        verts = np.array(
            [[r_base * math.cos(a), r_base * math.sin(a), -0.25 * h] for a in angles] + [[0.0, 0.0, 0.75 * h]],
            dtype = np.float64,
        )
        return verts, [[0, 1, 3], [1, 2, 3], [2, 0, 3], [2, 1, 0]], 0.15

    if shape == 'octahedron':
        raw = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype = np.float64) * 0.062
        rot = _rot_align(np.array([1.0, 1.0, 1.0]), np.array([0.0, 0.0, 1.0]))
        verts = raw @ rot.T
        normals = [np.array([sx, sy, sz], dtype = np.float64) @ rot.T for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
        return verts, _convex_faces_from_normals(verts, normals), 0.17

    ico_dirs = np.array(
        [[0.0, s1 * phi, s2] for s1 in (-1, 1) for s2 in (-1, 1)]
        + [[s1 * phi, s2, 0.0] for s1 in (-1, 1) for s2 in (-1, 1)]
        + [[s2, 0.0, s1 * phi] for s1 in (-1, 1) for s2 in (-1, 1)],
        dtype = np.float64,
    )
    dod_dirs = np.array(
        [[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
        + [[0.0, s1 * inv_phi, s2 * phi] for s1 in (-1, 1) for s2 in (-1, 1)]
        + [[s1 * inv_phi, s2 * phi, 0.0] for s1 in (-1, 1) for s2 in (-1, 1)]
        + [[s1 * phi, 0.0, s2 * inv_phi] for s1 in (-1, 1) for s2 in (-1, 1)],
        dtype = np.float64,
    )

    if shape == 'dodecahedron':
        rot = _rot_align(ico_dirs[0], np.array([0.0, 0.0, 1.0]))
        verts = (dod_dirs / np.linalg.norm(dod_dirs[0]) * 0.0505) @ rot.T
        return verts, _convex_faces_from_normals(verts, [n @ rot.T for n in ico_dirs]), 0.18

    if shape == 'icosahedron':
        rot = _rot_align(dod_dirs[0], np.array([0.0, 0.0, 1.0]))
        verts = (ico_dirs / np.linalg.norm(ico_dirs[0]) * 0.0510) @ rot.T
        return verts, _convex_faces_from_normals(verts, [n @ rot.T for n in dod_dirs]), 0.18

    raise ValueError(f'unknown polyhedron shape: {shape}')

def _make_face_texture(rgb: tuple[float, float, float], label: str, *, is_top_arrow: bool = False, size_px: int = 128) -> np.ndarray:
    img = Image.new('RGB', (size_px, size_px), tuple(int(round(c * 255)) for c in rgb))
    draw = ImageDraw.Draw(img)
    luma = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
    fg = (24, 28, 36) if luma > 0.58 else (248, 250, 252)

    if is_top_arrow:
        cx, cy = size_px // 2, size_px // 2
        draw.rectangle([cx - 26, cy - 8, cx + 14, cy + 8], fill = (28, 30, 36))
        draw.rectangle([cx + 10, cy - 18, cx + 26, cy + 18], fill = (218, 36, 36))
    else:
        font = load_hud_font(42 if len(label) == 1 else 30)
        bbox = draw.textbbox((0, 0), label, font = font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text(((size_px - tw) // 2 - bbox[0], (size_px - th) // 2 - bbox[1] - 4), label, fill = fg, font = font)
        uw = max(18, tw + 4)
        uy = (size_px + th) // 2 + 4
        draw.rectangle([(size_px - uw) // 2, uy, (size_px + uw) // 2, uy + 4], fill = fg)

    return np.asarray(img, dtype = np.uint8).ravel()

def _add_polyhedron_object(spec: mujoco.MjSpec, shape: str) -> np.ndarray:
    verts, faces, mass = make_polyhedron(shape)

    body_tris = [idx for f in faces for k in range(1, len(f) - 1) for idx in (f[0], f[k], f[k + 1])]
    body_mesh = spec.add_mesh(name = f'{shape}_body_mesh')
    body_mesh.uservert = verts.reshape(-1).astype(np.float32)
    body_mesh.userface = np.array(body_tris, dtype = np.int32)

    init_pos = CUBE_INIT_POS.copy()
    init_pos[2] = (CUBE_INIT_POS[2] - CUBE_HALF) - float(verts[:, 2].min()) + 0.002

    obj = spec.worldbody.add_body(name = 'cube', pos = init_pos.tolist())
    obj.add_freejoint(name = 'cube_freejoint')
    obj.add_geom(
        name = 'cube_geom',
        type = mujoco.mjtGeom.mjGEOM_MESH,
        meshname = f'{shape}_body_mesh',
        mass = mass,
        friction = [0.85, 0.005, 0.001],
        rgba = [0.95, 0.95, 0.95, 1.0],
        condim = 3,
        priority = 0,
        solref = [0.025, 1.0],
        solimp = [0.9, 0.95, 0.001, 0.5, 2],
    )

    face_colors = _graph_color_faces(faces, min(len(SHAPE_PALETTE), max(6, len(faces))))
    inset, offset = 0.83, 0.0010

    for fi, f in enumerate(faces):
        pts = verts[f]
        center = pts.mean(axis = 0)
        n = unit(np.cross(pts[1] - pts[0], pts[2] - pts[0]))
        if np.dot(n, center) < 0:
            n = -n
            pts = pts[::-1]

        ref_up = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.85 else np.array([0.0, 1.0, 0.0])
        v_ax = unit(ref_up - np.dot(ref_up, n) * n)
        u_ax = unit(np.cross(v_ax, n))

        back_verts = center + inset * (pts - center)
        front_verts = back_verts + offset * n
        m = len(front_verts)
        all_verts = np.concatenate((front_verts, back_verts), axis = 0)

        rel = back_verts - center
        p2 = np.stack((rel @ u_ax, rel @ v_ax), axis = -1)
        e2 = np.roll(p2, -1, axis = 0) - p2
        elen = np.linalg.norm(e2, axis = -1)
        valid = elen > 1e-9
        r_in = float(np.min(np.abs(p2[valid, 0] * e2[valid, 1] - p2[valid, 1] * e2[valid, 0]) / elen[valid])) if valid.any() else float(np.max(np.linalg.norm(p2, axis = -1)))
        uv_scale = (0.28 if m == 3 else 0.34) / max(r_in, 1e-6)
        front_uvs = np.stack((0.5 + p2[:, 0] * uv_scale, 0.5 - p2[:, 1] * uv_scale), axis = -1).clip(0.02, 0.98)
        all_uvs = np.concatenate((front_uvs, np.array([[0.02, 0.02]])), axis = 0)

        cap_tris = [i for k in range(1, m - 1) for i in (0, k, k + 1, m, m + k + 1, m + k)]
        cap_uvs = [i for k in range(1, m - 1) for i in (0, k, k + 1, m, m, m)]
        side_tris = [i for k in range(m) for kn in ((k + 1) % m,) for i in (k, m + k, m + kn, k, m + kn, kn)]
        f_tris = cap_tris + side_tris
        f_uv_tris = cap_uvs + [m] * len(side_tris)

        mname = f'{shape}_face_{fi}'
        fm = spec.add_mesh(name = mname)
        fm.uservert = all_verts.reshape(-1).astype(np.float32)
        fm.userface = np.array(f_tris, dtype = np.int32)
        fm.usertexcoord = all_uvs.reshape(-1).astype(np.float32)
        fm.userfacetexcoord = np.array(f_uv_tris, dtype = np.int32)

        tname = f'{shape}_tex_{fi}'
        tex_data = _make_face_texture(SHAPE_PALETTE[face_colors[fi] % len(SHAPE_PALETTE)], str(fi + 1), is_top_arrow = (fi == 0 and n[2] > 0.8))
        spec.add_texture(
            name = tname, type = mujoco.mjtTexture.mjTEXTURE_2D,
            width = 128, height = 128, nchannel = 3, data = tex_data,
            colorspace = mujoco.mjtColorSpace.mjCOLORSPACE_LINEAR,
        )
        mat = spec.add_material(name = f'{shape}_mat_{fi}', rgba = [1.0, 1.0, 1.0, 1.0], specular = 0.08, shininess = 0.2)
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tname

        obj.add_geom(
            name = f'face_vis_{fi}', type = mujoco.mjtGeom.mjGEOM_MESH, meshname = mname,
            material = f'{shape}_mat_{fi}', contype = 0, conaffinity = 0, mass = 0.0, group = 0,
        )

    return init_pos

def build_allegro_cube_model(mjcf_path: Path, shape: str = 'cube') -> tuple[mujoco.MjModel, np.ndarray]:
    assert shape in SHAPES, f'unknown shape: {shape} (expected one of {SHAPES})'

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

    if shape == 'cube':
        init_pos = CUBE_INIT_POS.copy()
        cube = spec.worldbody.add_body(name = 'cube', pos = init_pos.tolist())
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
    else:
        init_pos = _add_polyhedron_object(spec, shape)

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
    d.qpos[NUM_JOINTS : NUM_JOINTS + 3] = init_pos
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
        self.drop_z_thr = drop_z_threshold(self.obj_target_pos[2])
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
                dropped = (dist > DROP_DIST_THR) or (obj_z < self.drop_z_thr)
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
    z_thresh: float | None = None,
    z_sharpness: float = 250.0,
) -> Tensor:
    pos_rel = next_states[..., 32:35]
    dist = pos_rel.square().sum(dim = -1).clamp(min = 1e-10).sqrt()
    obj_z = pos_rel[..., 2] + obj_target_z
    z_thr = default(z_thresh, drop_z_threshold(obj_target_z, base = 0.0205))
    p_far = torch.sigmoid((dist - dist_thresh) * dist_sharpness)
    p_low = torch.sigmoid((z_thr - obj_z) * z_sharpness)
    return (1.0 - (1.0 - p_far) * (1.0 - p_low)).clamp(0.0, 1.0)

class InHandRotateReward(Module):
    def __init__(self, obj_target_z: float = 0.055, *, breakout: bool = False):
        super().__init__()
        self.obj_target_z = float(obj_target_z)
        self.breakout = bool(breakout)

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
        p_drop = cube_drop_termination(next_states, obj_target_z = self.obj_target_z)

        # Globally concave Z-rotation reward + smooth palm-centering & drop barrier.
        # Phase-1 `breakout` mode (wide-base sharp polyhedra only; never used in eval or
        # Phase-2 PPO) removes the static-hold bribe & roll/pitch penalty and amplifies Z-spin.
        w_cap = 5.0
        b = self.breakout
        rot_w, dist_w, drift_r, drift_w, lv_w = (4.5, 6.0, 0.032, 300.0, 0.04) if b else (1.5, 12.0, 0.022, 950.0, 0.12)
        q_w, dq_w, act_w, da_w = (0.02, 0.001, 0.008, 0.02) if b else (0.05, 0.003, 0.015, 0.04)

        drift_excess = F.relu(dist - drift_r).clamp(max = 0.07)
        r_rot = rot_w * (w_cap - F.softplus(w_cap - obj_wz, beta = 2.0))
        r_hold = (
            - dist_w * dist_sq
            - drift_w * drift_excess.square()
            - lv_w * obj_linvel.square().sum(dim = -1).clamp(max = 4.0)
            - 24.0 * p_drop
        )

        if not b:
            obj_z = obj_pos_rel[..., 2] + self.obj_target_z
            z_cent = min(0.028, self.obj_target_z - 0.026)
            centered = torch.exp(-dist_sq / (0.035 ** 2)) * torch.sigmoid((obj_z - z_cent) * 120.0)
            r_hold = r_hold + 0.30 * centered - 0.015 * obj_angvel[..., :2].square().sum(dim = -1).clamp(max = 16.0)

        r_reg = -q_w * q_rel.square().mean(dim = -1) - dq_w * dq.square().mean(dim = -1)

        if exists(actions):
            r_reg = r_reg - act_w * actions.square().mean(dim = -1)
            if actions.ndim == 3:
                pad_prev = past_actions[:, -1:] if (exists(past_actions) and past_actions.shape[1] >= 1) else actions[:, :1]
                a_seq = torch.cat((pad_prev, actions), dim = 1)
                da = a_seq[:, 1:] - a_seq[:, :-1]
                r_reg = r_reg - da_w * da.square().mean(dim = -1)
            elif exists(past_actions) and past_actions.ndim == 3 and past_actions.shape[1] >= 1:
                da = actions - past_actions[:, -1]
                r_reg = r_reg - da_w * da.square().mean(dim = -1)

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

        if random or self.noise > 0.0:
            rho = 0.85 if random else 0.82
            self.ar_noise = rho * self.ar_noise + math.sqrt(1.0 - rho * rho) * torch.randn_like(self.ar_noise)
        if random:
            action = (self.ar_noise * 0.50).clamp(-1.0, 1.0)
        else:
            feat = safe_cat((rearrange(obs_w, 'b w d -> b (w d)'), rearrange(past_act, 'b w d -> b (w d)')), dim = -1)
            action = self.actor(feat)
            if self.noise > 0.0:
                action = (action + self.ar_noise * self.noise).clamp(-1.0, 1.0)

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
    vision_dagger = ('Vision Student (3-Cam)', (23, 190, 207)),
    blind_dagger = ('Blind Student (Proprio)', (127, 127, 127)),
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
        render_eval_video(
            model, obj_target_pos, qpos_hist, rot_hist, ret_hist, drop_hist, yaws,
            ret_acc = ret_acc, mean_revs = mean_revs, render_path = render_path,
            render_label = render_label, render_accent = render_accent,
        )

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
    color_segments(axes[0, 1], 'ev_revs', 'Full Revolutions', 'Net World-Z Object Revolutions (8s)')
    color_segments(axes[1, 0], 'ev_survival', 'Survival %', '3D In-Hand Survival %', scale = 100.0)
    axes[1, 0].set_ylim(-5, 105)
    color_segments(axes[1, 1], 'ev_omega_z', 'rad / s', 'Mean World-Z Angular Velocity (rad/s)')

    fig.suptitle(title, fontsize = 12, fontweight = 'bold')
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches = 'tight')
    plt.close(fig)

# multi-view 3-camera vision student (VisionSimba from x-mlps-pytorch + DaggerDistiller from x-ppo)

def make_camera(lookat: np.ndarray, distance: float, azimuth: float, elevation: float) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance = distance
    cam.azimuth = azimuth
    cam.elevation = elevation
    return cam

class MultiViewHandRenderer:
    """Renders 3 fixed camera angles spaced 120 deg around the static palm-cradle workspace."""

    def __init__(
        self,
        model: mujoco.MjModel,
        obj_target_pos: np.ndarray,
        img_size: int = VISION_IMG_SIZE,
        azimuths: tuple[float, ...] = VISION_CAM_AZIMUTHS,
        elevation: float = VISION_CAM_ELEVATION,
        distance: float = VISION_CAM_DISTANCE,
        lookat_z_offset: float = VISION_CAM_LOOKAT_Z_OFFSET,
    ):
        self.img_size = int(img_size)
        self.azimuths = tuple(float(a) for a in azimuths)
        self.num_views = len(self.azimuths)
        self.lookat = np.array([obj_target_pos[0], obj_target_pos[1], obj_target_pos[2] + lookat_z_offset], dtype = np.float64)

        self.renderer = mujoco.Renderer(model, height = self.img_size, width = self.img_size)
        self.cameras = [make_camera(self.lookat, distance, az, elevation) for az in self.azimuths]

    def render_one(self, data: mujoco.MjData) -> np.ndarray:
        """Returns (V, 3, H, W) uint8 RGB array."""
        views = np.empty((self.num_views, VISION_C, self.img_size, self.img_size), dtype = np.uint8)
        for v, cam in enumerate(self.cameras):
            self.renderer.update_scene(data, camera = cam)
            views[v] = np.transpose(self.renderer.render(), (2, 0, 1))
        return views

    def render_batch(self, datas: list[mujoco.MjData]) -> np.ndarray:
        """Returns (B, V, 3, H, W) uint8 RGB array."""
        return np.stack([self.render_one(d) for d in datas], axis = 0)

    def close(self):
        if exists(self.renderer):
            self.renderer.close()
            self.renderer = None

def compose_vision_hud_frame(
    hero_rgb: np.ndarray,
    cam_views_chw: np.ndarray | None,
    azimuths: tuple[float, ...],
    header: str,
    footer: str,
    accent_rgb: tuple[int, int, int] = (23, 190, 207),
) -> np.ndarray:
    hero = annotate_frame(hero_rgb, header, footer, accent_rgb = accent_rgb)
    if not exists(cam_views_chw):
        return hero

    tile_sz = hero.shape[0] // len(azimuths)
    font_cam = load_hud_font(12)
    tiles = []
    for vi, az in enumerate(azimuths):
        im = Image.fromarray(np.transpose(cam_views_chw[vi], (1, 2, 0))).resize((tile_sz, tile_sz), Image.NEAREST)
        draw = ImageDraw.Draw(im)
        draw.rectangle([0, 0, tile_sz, 20], fill = (18, 22, 30))
        draw.rectangle([0, 0, 4, 20], fill = accent_rgb)
        draw.text((8, 3), f'Cam {vi + 1} ({int(az)}deg)', fill = (235, 242, 250), font = font_cam)
        draw.rectangle([0, 0, tile_sz - 1, tile_sz - 1], outline = (45, 55, 70), width = 1)
        tiles.append(np.asarray(im))

    strip = np.concatenate(tiles, axis = 0)
    if strip.shape[0] < hero.shape[0]:
        pad = np.full((hero.shape[0] - strip.shape[0], tile_sz, 3), 18, dtype = np.uint8)
        strip = np.concatenate((strip, pad), axis = 0)
    return np.concatenate((hero, strip), axis = 1)

def render_eval_video(
    model: mujoco.MjModel,
    obj_target_pos: np.ndarray,
    qpos_hist: np.ndarray,
    rot_hist: np.ndarray,
    ret_hist: np.ndarray,
    drop_hist: np.ndarray,
    yaws: np.ndarray,
    *,
    ret_acc: np.ndarray,
    mean_revs: float,
    render_path: Path,
    render_label: str,
    render_accent: tuple[int, int, int],
    cam_img_size: int | None = None,
):
    best_idx = int(np.argmax(ret_acc))
    best_yaw = float(yaws[best_idx])
    horizon = qpos_hist.shape[0]

    r_data = mujoco.MjData(model)
    hero_renderer = mujoco.Renderer(model, height = 480, width = 480)
    cam_renderer = MultiViewHandRenderer(model, obj_target_pos, img_size = cam_img_size) if exists(cam_img_size) else None
    hero_cam = make_camera(np.array([obj_target_pos[0], obj_target_pos[1], obj_target_pos[2] + 0.008]), 0.275, 135.0, -46.0)

    frames = []
    try:
        for t in range(horizon):
            r_data.qpos[:] = qpos_hist[t, best_idx]
            mujoco.mj_forward(model, r_data)
            hero_renderer.update_scene(r_data, camera = hero_cam)
            raw = hero_renderer.render().copy()
            cam_views = cam_renderer.render_one(r_data) if exists(cam_renderer) else None
            revs_cur = float(rot_hist[t, best_idx]) / (2.0 * math.pi)
            status = 'DROPPED' if bool(drop_hist[t, best_idx]) else 'IN-HAND'
            header = f'{render_label} | mean {mean_revs:+.2f} rev'
            footer = f't={(t+1)*STEP_DT:4.1f}s | {revs_cur:+.2f} rev ({revs_cur*360:+4.0f}d) | y{math.degrees(best_yaw):+4.0f} | r {float(ret_hist[t, best_idx]):4.1f} | {status}'
            frames.append(compose_vision_hud_frame(
                raw, cam_views,
                cam_renderer.azimuths if exists(cam_renderer) else VISION_CAM_AZIMUTHS,
                header, footer, accent_rgb = render_accent,
            ))
    finally:
        hero_renderer.close()
        if exists(cam_renderer):
            cam_renderer.close()

    if frames:
        render_path.parent.mkdir(parents = True, exist_ok = True)
        imageio.mimsave(render_path, frames, fps = CONTROL_HZ, codec = 'libx264', quality = 8, macro_block_size = 1)
        imageio.mimsave(render_path.with_suffix('.webp'), frames[::2], fps = CONTROL_HZ // 2, loop = 0, quality = 72, method = 4)
        idx = np.linspace(0, len(frames) - 1, min(6, len(frames)), dtype = int)
        imageio.imwrite(render_path.with_name(f'filmstrip_{render_path.stem}.png'), np.concatenate([frames[j] for j in idx], axis = 1))

class AllegroVisionStudentActor(Module):
    """
    Visuomotor student policy encoded with multi-view `VisionSimba` (`x-mlps-pytorch`).
    Takes ONLY deployable hand proprioception (32-d), past actions, and 3 fixed camera views;
    zero privileged object state ever enters this module.
    """

    def __init__(
        self,
        obs_window: int = 3,
        action_window: int = 2,
        vis_window: int = 3,
        img_size: int = VISION_IMG_SIZE,
        num_views: int = VISION_NUM_VIEWS,
        vision_dim: int = 48,
        vision_depth: int = 2,
        vision_dim_proj: int = 24,
        vision_dim_out: int = 128,
        vision_downsample_factor: int = 8,
        vision_share_params: bool = False,
        vision_view_embed_mode: str = 'film',
        vision_combine_views: str = 'concat',
        vision_pool_weight: float | str | None = None,
        dim_hidden: int = 384,
        depth: int = 3,
        use_vision: bool = True,
        predict_aux_priv: bool = True,
    ):
        super().__init__()
        self.obs_window = int(obs_window)
        self.action_window = int(action_window)
        self.vis_window = int(vis_window)
        self.img_size = int(img_size)
        self.num_views = int(num_views)
        self.dim_action = NUM_JOINTS
        self.dim_hidden = int(dim_hidden)
        self.depth = int(depth)
        self.use_vision = bool(use_vision)

        self.proprio_norm = WelfordNormalizer(DIM_PROPRIO)
        self.proprio_history = HistoryWindow(self.obs_window, DIM_PROPRIO, pad_mode = 'replicate')
        self.action_history = HistoryWindow(self.action_window, NUM_JOINTS, lag = 1, pad_mode = 'zero')

        dim_proprio_flat = self.obs_window * DIM_PROPRIO
        dim_act_flat = self.action_window * NUM_JOINTS

        if self.use_vision:
            self.vision_encoder = VisionSimba(
                dim = vision_dim,
                channels = self.vis_window * VISION_C,
                dim_out = vision_dim_out,
                depth = vision_depth,
                expansion_factor = 2.0,
                dim_proj = vision_dim_proj,
                image_size = (self.img_size, self.img_size),
                downsample_factor = vision_downsample_factor,
                coord_conv = True,
                pool_weight = vision_pool_weight,
                num_views = self.num_views,
                share_params = vision_share_params,
                view_embed_mode = vision_view_embed_mode,
                combine_views = vision_combine_views,
            )
            dim_vis_total = int(self.vision_encoder.dim_out)
            self.vision_norm = RMSNorm(dim_vis_total)
        else:
            self.vision_encoder = None
            self.vision_norm = None
            dim_vis_total = 0

        self.dim_vis_total = dim_vis_total
        self.dim_in = dim_proprio_flat + dim_act_flat + dim_vis_total

        self.aux_feat = Identity()
        self.net = NormedMLP(self.dim_in, *([self.dim_hidden] * self.depth), NUM_JOINTS, activation = SiLU())
        init.orthogonal_(self.net.layers[-1][0].weight, gain = 0.01)
        init.zeros_(self.net.layers[-1][0].bias)

        # Training-only / diagnostic head predicting normalized 27-d object state from (vision + proprio)
        self.aux_priv_head = NormedMLP(dim_vis_total + dim_proprio_flat, 256, DIM_PRIV, activation = SiLU()) if predict_aux_priv else None

    def init_proprio_norm_from_teacher(self, teacher_obs_norm: WelfordNormalizer):
        dev = self.proprio_norm.mean.device
        self.proprio_norm.mean.copy_(teacher_obs_norm.mean[:DIM_PROPRIO].to(dev))
        self.proprio_norm.m2.copy_(teacher_obs_norm.m2[:DIM_PROPRIO].to(dev))
        self.proprio_norm.count.copy_(teacher_obs_norm.count.to(dev))
        self.proprio_norm.freeze()

    def encode_vision(self, vision_w: Tensor) -> Tensor:
        imgs = rearrange(vision_w, 'b w v c h w2 -> b v (w c) h w2')
        imgs = imgs.float() * (2.0 / 255.0) - 1.0 if imgs.dtype == torch.uint8 else imgs.float() * 2.0 - 1.0
        return self.vision_norm(self.vision_encoder(imgs))

    def _extract_features(self, state: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        proprio_w, past_act = state['proprio'], state['past_act']
        assert proprio_w.shape[-1] == DIM_PROPRIO, f'expected {DIM_PROPRIO}-d unprivileged proprio, got {proprio_w.shape[-1]}'

        proprio_flat = rearrange(self.proprio_norm.normalize(proprio_w), 'b w d -> b (w d)')
        act_flat = rearrange(past_act, 'b w d -> b (w d)')

        if self.use_vision:
            vis_feat = self.encode_vision(state['vision'])
            aux_in = self.aux_feat(torch.cat((vis_feat, proprio_flat), dim = -1))
            return torch.cat((proprio_flat, act_flat, vis_feat), dim = -1), aux_in

        return torch.cat((proprio_flat, act_flat), dim = -1), self.aux_feat(proprio_flat)

    def forward(self, state: dict[str, Tensor], *, return_aux: bool = False):
        feat, aux_in = self._extract_features(state)
        action = self.net(feat).tanh()
        if return_aux:
            return action, (self.aux_priv_head(aux_in) if exists(self.aux_priv_head) else None)
        return action

    def predict_aux(self, state: dict[str, Tensor]) -> Tensor | None:
        return self.aux_priv_head(self._extract_features(state)[1]) if exists(self.aux_priv_head) else None

class AllegroVisionDeployPolicy:
    """Deployable vision student rollout wrapper (strictly unprivileged proprio + 3-camera RGB)."""

    def __init__(self, actor: AllegroVisionStudentActor, batch_size: int, device: torch.device):
        self.actor = actor
        self.device = device
        self.proprio_cache = None
        self.action_cache = actor.action_history.init_cache(int(batch_size), device = device)
        self.vision_buf: Tensor | None = None

    def _step_vision(self, vision_uint8: np.ndarray | Tensor | None) -> Tensor | None:
        if not self.actor.use_vision:
            return None
        assert exists(vision_uint8), '3-camera vision frames required when actor.use_vision=True'
        v = torch.as_tensor(vision_uint8, dtype = torch.uint8, device = self.device)
        if not exists(self.vision_buf):
            self.vision_buf = repeat(v, 'b v c h w -> b t v c h w', t = self.actor.vis_window).contiguous()
        elif self.actor.vis_window > 1:
            self.vision_buf = torch.cat((self.vision_buf[:, 1:], v.unsqueeze(1)), dim = 1)
        else:
            self.vision_buf = v.unsqueeze(1)
        return self.vision_buf

    def __call__(self, proprio: Tensor, vision: np.ndarray | Tensor | None = None, *, return_aux: bool = False):
        assert proprio.shape[-1] == DIM_PROPRIO, f'expected {DIM_PROPRIO}-d unprivileged proprio, got {proprio.shape[-1]}'
        proprio_w, self.proprio_cache = self.actor.proprio_history.step(proprio, self.proprio_cache)
        past_act = self.actor.action_history.read(self.action_cache)

        state = dict(proprio = proprio_w, past_act = past_act)
        vision_w = self._step_vision(vision)
        if exists(vision_w):
            state['vision'] = vision_w

        out = self.actor(state, return_aux = return_aux)
        action = out[0] if return_aux else out
        self.action_cache = self.actor.action_history.push(action, self.action_cache)
        return out

class AllegroVisionDaggerEnv:
    """Vectorized env adapter for `x_ppo.DaggerDistiller` synchronizing executed-action history."""

    def __init__(
        self,
        envs: AllegroCubeEnvs,
        mv_renderer: MultiViewHandRenderer | None,
        teacher_obs_norm: WelfordNormalizer,
        obs_window: int = 3,
        action_window: int = 2,
        device: torch.device = torch.device('cpu'),
    ):
        self.envs = envs
        self.mv_renderer = mv_renderer
        self.teacher_obs_norm = teacher_obs_norm
        self.device = device
        self.num_envs = envs.num_envs

        self.teacher_obs_history = HistoryWindow(obs_window, DIM_OBS, pad_mode = 'replicate')
        self.action_history = HistoryWindow(action_window, NUM_JOINTS, lag = 1, pad_mode = 'zero')
        self._teacher_obs_cache = None
        self._action_cache = None

    @torch.no_grad()
    def _build_obs(self) -> dict[str, np.ndarray | Tensor]:
        state_t = as_tensor(self.envs.states, device = self.device)
        norm_state = self.teacher_obs_norm.normalize(state_t)
        obs_w, self._teacher_obs_cache = self.teacher_obs_history.step(norm_state, self._teacher_obs_cache)
        past_act = self.action_history.read(self._action_cache)
        teacher_feat = safe_cat((rearrange(obs_w, 'b w d -> b (w d)'), rearrange(past_act, 'b w d -> b (w d)')), dim = -1)

        obs: dict[str, np.ndarray | Tensor] = dict(
            proprio = self.envs.states[:, :DIM_PROPRIO].copy(),
            past_act = past_act.detach(),
            teacher_feat = teacher_feat.detach(),
            priv = norm_state[:, DIM_PROPRIO:].detach(),
        )
        if exists(self.mv_renderer):
            obs['vision'] = self.mv_renderer.render_batch(self.envs.datas)
        return obs

    def reset(self):
        self.envs.reset_all()
        self._teacher_obs_cache = None
        self._action_cache = self.action_history.init_cache(self.num_envs, device = self.device)
        return self._build_obs(), {}

    def step(self, actions):
        act_t = as_tensor(actions, dtype = torch.float32, device = self.device).clamp(-1.0, 1.0)
        self._action_cache = self.action_history.push(act_t, self._action_cache)

        _, _, _, term, trunc, _, _ = self.envs.step(act_t.detach().cpu().numpy(), auto_reset = True)
        done = term | trunc
        if done.any():
            done_t = as_tensor(done, dtype = torch.bool, device = self.device)
            self._teacher_obs_cache = self.teacher_obs_history.reset(self._teacher_obs_cache, done_t)
            self._action_cache = self.action_history.reset(self._action_cache, done_t)

        return self._build_obs(), np.zeros(self.num_envs, dtype = np.float32), term, trunc, {}

def make_vision_augment_fn(noise_std: float = 0.015, brightness_jitter: float = 0.05):
    def augment(state: dict[str, Tensor]) -> dict[str, Tensor]:
        if 'vision' not in state:
            return state
        vis = state['vision']
        v = vis.float() * (1.0 / 255.0) if vis.dtype == torch.uint8 else vis.float()
        if brightness_jitter > 0.0:
            shape_b = (v.shape[0], 1, 1, 1, 1, 1)
            scale = 1.0 + torch.empty(shape_b, device = v.device).uniform_(-brightness_jitter, brightness_jitter)
            shift = torch.empty(shape_b, device = v.device).uniform_(-brightness_jitter * 0.5, brightness_jitter * 0.5)
            v = v * scale + shift
        if noise_std > 0.0:
            v = v + torch.randn_like(v) * noise_std
        return {**state, 'vision': v.clamp_(0.0, 1.0)}
    return augment

@torch.no_grad()
def evaluate_allegro_vision(
    model: mujoco.MjModel,
    obj_target_pos: np.ndarray,
    student: AllegroVisionStudentActor,
    device: torch.device,
    *,
    reward_fn: InHandRotateReward,
    mv_renderer: MultiViewHandRenderer | None = None,
    teacher_actor: AllegroHandActor | None = None,
    teacher_obs_norm: WelfordNormalizer | None = None,
    num_episodes: int = 16,
    horizon: int = HORIZON,
    render_path: Path | None = None,
    render_label: str = 'Vision Student (3-Cam)',
    render_accent: tuple[int, int, int] = (23, 190, 207),
) -> dict:
    envs = AllegroCubeEnvs(model, obj_target_pos, num_envs = num_episodes, horizon = horizon, seed = 99_000, reset_noise_scale = 0.0)
    yaws = np.linspace(0.0, 2.0 * math.pi, num_episodes, endpoint = False)
    envs.reset_all(clean = True, yaws = yaws)

    owns_renderer = student.use_vision and not exists(mv_renderer)
    if owns_renderer:
        mv_renderer = MultiViewHandRenderer(model, obj_target_pos, img_size = student.img_size)

    policy = AllegroVisionDeployPolicy(student, num_episodes, device)

    # Passive diagnostic trackers against teacher & ground truth (NEVER enter the student)
    track_teacher = exists(teacher_actor) and exists(teacher_obs_norm)
    t_obs_cache = None
    t_act_cache = teacher_actor.action_history.init_cache(num_episodes, device = device) if track_teacher else None
    priv_mean = teacher_obs_norm.mean[DIM_PROPRIO:].to(device) if exists(teacher_obs_norm) else None
    priv_std = teacher_obs_norm.std[DIM_PROPRIO:].to(device) if exists(teacher_obs_norm) else None

    alive = np.ones(num_episodes, dtype = bool)
    dropped = np.zeros(num_episodes, dtype = bool)
    surv = np.zeros(num_episodes, dtype = np.int64)
    rot_rad = np.zeros(num_episodes, dtype = np.float64)
    ret_acc = np.zeros(num_episodes, dtype = np.float64)
    pos_errs_mm, wz_list, da_sq, act_mse_list, priv_pos_mm_list, priv_wz_err_list = [], [], [], [], [], []
    prev_act = None

    should_render = exists(render_path)
    qpos_hist = np.empty((horizon, num_episodes, model.nq), dtype = np.float64) if should_render else None
    rot_hist = np.empty((horizon, num_episodes), dtype = np.float64) if should_render else None
    ret_hist = np.empty((horizon, num_episodes), dtype = np.float64) if should_render else None
    drop_hist = np.zeros((horizon, num_episodes), dtype = bool) if should_render else None

    try:
        with temp_eval(student):
            for step_idx in range(horizon):
                step_alive = alive.copy()
                if alive.any():
                    proprio_t = as_tensor(envs.states[:, :DIM_PROPRIO], device = device)
                    vision_np = mv_renderer.render_batch(envs.datas) if student.use_vision else None
                    out = policy(proprio_t, vision_np, return_aux = exists(student.aux_priv_head))
                    act_t, pred_priv_norm = out if isinstance(out, tuple) else (out, None)
                    actions = act_t.cpu().numpy()

                    if track_teacher:
                        t_obs = teacher_obs_norm.normalize(as_tensor(envs.states, device = device))
                        t_obs_w, t_obs_cache = teacher_actor.obs_history.step(t_obs, t_obs_cache)
                        t_feat = safe_cat((rearrange(t_obs_w, 'b w d -> b (w d)'), rearrange(teacher_actor.action_history.read(t_act_cache), 'b w d -> b (w d)')), dim = -1)
                        with temp_eval(teacher_actor):
                            t_act = teacher_actor(t_feat).cpu().numpy()
                        act_mse_list.append(float(np.mean((actions[step_alive] - t_act[step_alive]) ** 2)))
                        t_act_cache = teacher_actor.action_history.push(act_t, t_act_cache)

                    if exists(pred_priv_norm) and exists(priv_mean):
                        pred_priv = (pred_priv_norm * priv_std + priv_mean).cpu().numpy()
                        true_priv = envs.states[:, DIM_PROPRIO:]
                        priv_pos_mm_list.append(float(np.mean(np.linalg.norm(pred_priv[step_alive, :3] - true_priv[step_alive, :3], axis = -1) * 1000.0)))
                        priv_wz_err_list.append(float(np.mean(np.abs(pred_priv[step_alive, 14] - true_priv[step_alive, 14]))))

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
                    rot_hist[step_idx], ret_hist[step_idx], drop_hist[step_idx] = rot_rad, ret_acc, dropped
                elif not alive.any():
                    break
    finally:
        envs.close()
        if owns_renderer and exists(mv_renderer):
            mv_renderer.close()

    mean_rot_rad = float(rot_rad.mean())
    mean_revs = mean_rot_rad / (2.0 * math.pi)

    if should_render:
        render_eval_video(
            model, obj_target_pos, qpos_hist, rot_hist, ret_hist, drop_hist, yaws,
            ret_acc = ret_acc, mean_revs = mean_revs, render_path = render_path,
            render_label = render_label, render_accent = render_accent,
            cam_img_size = student.img_size if student.use_vision else None,
        )

    res = dict(
        ev_return = float(ret_acc.mean()),
        ev_rot_rad = mean_rot_rad,
        ev_revs = mean_revs,
        ev_omega_z = float(np.mean(wz_list)) if wz_list else 0.0,
        ev_survival = float(surv.mean() / horizon),
        ev_pos_err_mm = float(np.mean(pos_errs_mm)) if pos_errs_mm else 0.0,
        ev_da_rms = float(math.sqrt(np.mean(da_sq))) if da_sq else 0.0,
    )
    if act_mse_list:
        res['ev_act_mse'] = float(np.mean(act_mse_list))
    if priv_pos_mm_list:
        res['ev_priv_pos_mm'] = float(np.mean(priv_pos_mm_list))
    if priv_wz_err_list:
        res['ev_priv_wz_err'] = float(np.mean(priv_wz_err_list))
    return res

def save_dagger_plot(history: list[dict], teacher_ev: dict, out_path: Path, title: str):
    if len(history) < 2:
        return
    fig, axes = plt.subplots(2, 2, figsize = (11.5, 7.2), dpi = 150)
    steps_k = [h['env_steps'] / 1000.0 for h in history]

    def plot_panel(ax, key, ylabel, plot_title, teacher_key = None, scale = 1.0, color = '#17becf'):
        ax.plot(steps_k, [h[key] * scale for h in history], '-o', ms = 3.2, lw = 2.0, color = color, label = 'Student (No Priv)')
        if exists(teacher_key) and teacher_key in teacher_ev:
            ax.axhline(teacher_ev[teacher_key] * scale, ls = '--', lw = 1.6, color = '#9467bd', label = f'Privileged Teacher ({teacher_ev[teacher_key] * scale:.2f})')
        ax.set(title = plot_title, xlabel = 'DAgger Env Steps (k)', ylabel = ylabel)
        ax.grid(alpha = 0.3)
        ax.legend(fontsize = 8)

    plot_panel(axes[0, 0], 'ev_return', 'Undiscounted Return', 'Episode Return (8s, 6-DoF SE3)', teacher_key = 'ev_return')
    plot_panel(axes[0, 1], 'ev_revs', 'Full Revolutions', 'Net World-Z Object Revolutions (8s)', teacher_key = 'ev_revs')
    plot_panel(axes[1, 0], 'ev_survival', 'Survival %', '3D In-Hand Survival %', teacher_key = 'ev_survival', scale = 100.0)
    axes[1, 0].set_ylim(-5, 105)

    if 'ev_act_mse' in history[-1]:
        ax = axes[1, 1]
        ax.plot(steps_k, [h.get('ev_act_mse', float('nan')) for h in history], '-o', ms = 3.0, lw = 1.8, color = '#ff7f0e', label = 'Held-Out Action MSE')
        if 'ev_priv_pos_mm' in history[-1]:
            ax2 = ax.twinx()
            ax2.plot(steps_k, [h.get('ev_priv_pos_mm', float('nan')) for h in history], '--s', ms = 2.6, lw = 1.5, color = '#2ca02c', label = 'Vision 3D Pos Err (mm)')
            ax2.set_ylabel('3D Pos Err (mm)', color = '#2ca02c')
            ax2.legend(loc = 'upper right', fontsize = 8)
        ax.set(title = 'Imitation MSE & Vision 3D Pose Error', xlabel = 'DAgger Env Steps (k)', ylabel = 'Action MSE')
        ax.grid(alpha = 0.3)
        ax.legend(loc = 'upper left', fontsize = 8)
    else:
        plot_panel(axes[1, 1], 'ev_omega_z', 'rad / s', 'Mean World-Z Angular Velocity', teacher_key = 'ev_omega_z')

    fig.suptitle(title, fontsize = 12, fontweight = 'bold')
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches = 'tight')
    plt.close(fig)

def load_teacher_checkpoint(
    teacher_ckpt: str | Path,
    device: torch.device,
    obs_window: int = 3,
    action_window: int = 2,
) -> tuple[AllegroHandActor, WelfordNormalizer, dict]:
    ckpt = torch.load(teacher_ckpt, map_location = device, weights_only = False)
    dim_hidden = int(ckpt['actor']['net.layers.0.0.weight'].shape[0])
    depth = max(int(k.split('.')[2]) for k in ckpt['actor'] if k.startswith('net.layers.'))

    teacher_actor = AllegroHandActor(obs_window = obs_window, action_window = action_window, dim_hidden = dim_hidden, depth = depth).to(device)
    teacher_actor.load_state_dict(ckpt['actor'])
    teacher_actor.eval().requires_grad_(False)

    teacher_obs_norm = WelfordNormalizer(DIM_OBS).to(device)
    teacher_obs_norm.load_state_dict(ckpt['obs_normalizer'])
    teacher_obs_norm.freeze()
    return teacher_actor, teacher_obs_norm, ckpt

def resolve_teacher_ckpt(teacher_ckpt: str | None, out_dir: str | Path) -> Path:
    if exists(teacher_ckpt):
        path = Path(teacher_ckpt)
        assert path.exists(), f'teacher_ckpt not found: {path}'
        return path
    for name in ('allegro_cotrain_best.pt', 'allegro_supermimic_ppo_best.pt', 'allegro_supermimic_best.pt', 'allegro_ppo_best.pt'):
        cand = Path(out_dir) / name
        if cand.exists():
            return cand
    raise FileNotFoundError('pass --teacher-ckpt=<path.pt> or run a teacher mode with --distill-vision')

def train_vision_dagger(
    teacher_ckpt: str | Path,
    out_dir: str | Path = './results_allegro_se3/vision_dagger',
    seed: int = 42,
    shape: str | None = None,
    obs_window: int = 3,
    action_window: int = 2,
    vis_window: int = 3,
    vision_img_size: int = VISION_IMG_SIZE,
    vision_dim: int = 48,
    vision_depth: int = 2,
    vision_dim_proj: int = 24,
    vision_dim_out: int = 128,
    vision_downsample_factor: int = 8,
    vision_share_params: bool = False,
    vision_view_embed_mode: str = 'film',
    vision_combine_views: str = 'concat',
    vision_pool_weight: float | str | None = None,
    student_dim_hidden: int = 384,
    student_depth: int = 3,
    blind_student: bool = False,
    # DAgger schedule & optimization (via x_ppo.DaggerDistiller)
    dagger_num_envs: int = 16,
    dagger_bc_steps: int = 320,
    dagger_bc_epochs: int = 10,
    dagger_iters: int = 40,
    dagger_rollout_steps: int = 160,
    dagger_epochs: int = 1,
    dagger_batch_size: int = 128,
    dagger_max_samples: int = 25_600,
    dagger_buffer_size: int = 80_000,
    dagger_lr: float = 3.0e-4,
    dagger_lr_end: float = 3.0e-5,
    dagger_weight_decay: float = 1e-4,
    dagger_beta_start: float = 0.75,
    dagger_beta_decay_frac: float = 0.30,
    dagger_student_noise: float = 0.03,
    dagger_aux_priv_weight: float = 0.5,
    dagger_rep_align_weight: float = 0.25,
    dagger_ema_beta: float = 0.985,
    vision_aug_noise: float = 0.015,
    vision_aug_brightness: float = 0.05,
    dagger_eval_every: int = 4,
    save_video: bool = True,
    device: str | None = None,
) -> dict:
    dev = select_device(device)
    torch.manual_seed(seed)
    np.random.seed(seed)

    out_path = Path(out_dir)
    out_path.mkdir(parents = True, exist_ok = True)
    tag = 'blind_dagger' if blind_student else 'vision_dagger'
    label, accent = MODE_META[tag]
    use_vision = not blind_student

    teacher_actor, teacher_obs_norm, teacher_ckpt_data = load_teacher_checkpoint(teacher_ckpt, dev, obs_window = obs_window, action_window = action_window)
    shape = shape or teacher_ckpt_data.get('shape', 'cube')
    shape_tag = f' [{shape}]' if shape != 'cube' else ''

    mj_model, obj_target_pos = build_allegro_cube_model(ensure_allegro_mjcf(), shape = shape)
    reward_fn = InHandRotateReward(obj_target_z = float(obj_target_pos[2])).to(dev)

    teacher_ev = evaluate_allegro(mj_model, obj_target_pos, teacher_actor, teacher_obs_norm, dev, reward_fn = reward_fn)
    print(f'[{tag}{shape_tag} s{seed} | TEACHER] {format_eval(teacher_ev)} | ckpt={teacher_ckpt}', flush = True)

    student_cfg = dict(
        obs_window = obs_window,
        action_window = action_window,
        vis_window = vis_window,
        img_size = vision_img_size,
        num_views = VISION_NUM_VIEWS,
        vision_dim = vision_dim,
        vision_depth = vision_depth,
        vision_dim_proj = vision_dim_proj,
        vision_dim_out = vision_dim_out,
        vision_downsample_factor = vision_downsample_factor,
        vision_share_params = vision_share_params,
        vision_view_embed_mode = vision_view_embed_mode,
        vision_combine_views = vision_combine_views,
        vision_pool_weight = vision_pool_weight,
        dim_hidden = student_dim_hidden,
        depth = student_depth,
        use_vision = use_vision,
        predict_aux_priv = dagger_aux_priv_weight > 0.0,
    )
    student = AllegroVisionStudentActor(**student_cfg).to(dev)
    student.init_proprio_norm_from_teacher(teacher_obs_norm)
    ema_student = EMA(student, beta = dagger_ema_beta, include_online_model = False, update_after_step = 50, update_every = 1).to(dev)

    teacher_hidden_dim = int(teacher_actor.net.layers[-1][0].in_features)
    use_rep_align = dagger_rep_align_weight > 0.0
    rep_proj = Linear(student_dim_hidden, teacher_hidden_dim).to(dev) if (use_rep_align and student_dim_hidden != teacher_hidden_dim) else None

    opt_params = list(student.parameters()) + (list(rep_proj.parameters()) if exists(rep_proj) else [])
    n_vis_params = sum(p.numel() for p in student.vision_encoder.parameters()) if use_vision else 0
    print(
        f'[{tag} s{seed}] VisionSimba views={VISION_NUM_VIEWS if use_vision else 0} '
        f'({vision_img_size}x{vision_img_size}, w={vis_window}, share={vision_share_params}, comb={vision_combine_views}) | '
        f'params={sum(p.numel() for p in student.parameters()):,} (vision={n_vis_params:,}) | dev={dev}',
        flush = True,
    )

    total_grad_steps = (
        max(1, math.ceil((dagger_num_envs * dagger_bc_steps) / dagger_batch_size) * dagger_bc_epochs)
        + dagger_iters * max(1, math.ceil(dagger_max_samples / dagger_batch_size) * dagger_epochs)
    )
    optimizer = AdamW(opt_params, lr = dagger_lr, weight_decay = dagger_weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max = max(1, total_grad_steps), eta_min = dagger_lr_end)
    grad_steps = 0

    def on_train_step():
        nonlocal grad_steps
        grad_steps += 1
        if grad_steps <= total_grad_steps:
            scheduler.step()
        ema_student.update()

    train_envs = AllegroCubeEnvs(mj_model, obj_target_pos, num_envs = dagger_num_envs, horizon = HORIZON, seed = seed, reset_noise_scale = 1.0)
    mv_renderer = MultiViewHandRenderer(mj_model, obj_target_pos, img_size = vision_img_size) if use_vision else None
    dagger_env = AllegroVisionDaggerEnv(train_envs, mv_renderer, teacher_obs_norm, obs_window = obs_window, action_window = action_window, device = dev)

    def student_state_fn(obs, info, step):
        return dict(proprio = obs['proprio'], past_act = obs['past_act'], **({'vision': obs['vision']} if use_vision else {}))

    aux_kw = dict(
        aux_obs_fn = lambda obs, info, step: obs['priv'],
        aux_layer = 'aux_feat',
        aux_loss_fn = lambda feat, target: F.smooth_l1_loss(student.aux_priv_head(feat), target, beta = 0.5, reduction = 'none').mean(dim = -1),
        aux_loss_weight = dagger_aux_priv_weight,
    ) if (dagger_aux_priv_weight > 0.0 and exists(student.aux_priv_head)) else dict()

    rep_kw = dict(
        student_layer = f'net.layers.{student_depth - 1}',
        teacher_layer = f'net.layers.{len(teacher_actor.net.layers) - 2}',
        rep_align_weight = dagger_rep_align_weight,
        rep_align_projector = rep_proj,
    ) if use_rep_align else dict()

    distiller = DaggerDistiller(
        student,
        teacher_actor,
        env = dagger_env,
        optimizer = optimizer,
        student_state_fn = student_state_fn,
        teacher_obs_fn = lambda obs, info, step: obs['teacher_feat'],
        loss_fn = mse_loss,
        buffer_size = dagger_buffer_size,
        buffer_device = 'cpu',
        history_windows = dict(proprio = obs_window, **({'vision': vis_window} if use_vision else {})),
        augment_fn = make_vision_augment_fn(vision_aug_noise, vision_aug_brightness) if use_vision else None,
        on_train_step = on_train_step,
        max_samples = dagger_max_samples,
        batch_size = dagger_batch_size,
        epochs = dagger_epochs,
        max_grad_norm = 1.0,
        action_to_env_fn = lambda a: a.clamp(-1.0, 1.0),
        device = dev,
        **aux_kw,
        **rep_kw,
    )

    t0 = time.perf_counter()
    history: list[dict] = []
    best_return = -float('inf')
    ckpt_path = out_path / f'allegro_{tag}_best.pt'
    last_ckpt_path = out_path / f'allegro_{tag}_last.pt'

    def save_student_ckpt(eval_model: Module, path: Path, extra: dict = dict()):
        torch.save(dict(
            mode = tag, shape = shape, seed = seed, teacher_ckpt = str(teacher_ckpt), teacher_ev = teacher_ev,
            student_cfg = student_cfg, student = eval_model.state_dict(), online_student = student.state_dict(),
            obj_target_pos = obj_target_pos, env_steps = int(distiller.count), grad_steps = int(grad_steps),
            history = history, **extra,
        ), path)

    def write_summary(best_final: dict | None = None) -> dict:
        payload = dict(
            mode = tag, shape = shape, seed = seed, teacher_ckpt = str(teacher_ckpt), teacher_ev = teacher_ev,
            student_cfg = student_cfg, env_steps = int(distiller.count), grad_steps = int(grad_steps),
            total_s = round(time.perf_counter() - t0, 2), history = history,
            **({'best_final': best_final} if exists(best_final) else {}),
        )
        (out_path / f'metrics_{tag}.json').write_text(json.dumps(payload, indent = 2))
        save_dagger_plot(history, teacher_ev, out_path / f'convergence_{tag}.png', title = f'Allegro 6-DoF SE(3){shape_tag} — {label} vs Privileged Teacher (seed {seed})')
        return payload

    def run_eval(it: int, beta: float, stats: dict):
        nonlocal best_return
        eval_model = ema_student.ema_model if grad_steps >= 50 else student
        ev = evaluate_allegro_vision(
            mj_model, obj_target_pos, eval_model, dev,
            reward_fn = reward_fn, mv_renderer = mv_renderer,
            teacher_actor = teacher_actor, teacher_obs_norm = teacher_obs_norm,
        )
        elapsed = time.perf_counter() - t0
        bd = stats.get('loss_breakdown')
        entry = dict(
            iter = int(it), env_steps = int(distiller.count), grad_steps = int(grad_steps),
            beta = round(float(beta), 3),
            train_loss = round(float(stats.get('loss', float('nan'))), 5),
            train_policy = round(float(bd.policy.item()), 5) if (exists(bd) and exists(bd.policy)) else None,
            train_align = round(float(bd.alignment.item()), 5) if (exists(bd) and exists(bd.alignment)) else None,
            train_aux = round(float(bd.aux.item()), 5) if (exists(bd) and exists(bd.aux)) else None,
            elapsed_s = round(elapsed, 2),
            **ev,
        )
        history.append(entry)

        diag = f' | mse {ev["ev_act_mse"]:.4f}' if 'ev_act_mse' in ev else ''
        if 'ev_priv_pos_mm' in ev:
            diag += f' pos {ev["ev_priv_pos_mm"]:4.1f}mm wz_e {ev["ev_priv_wz_err"]:.2f}'
        print(f'[{tag} s{seed} | it {it:2d}/{dagger_iters:2d} b={beta:.2f}] steps {distiller.count:7d} | {format_eval(ev)}{diag} | loss {entry["train_loss"]:.4f} | {elapsed:6.1f}s', flush = True)

        if ev['ev_return'] > best_return:
            best_return = ev['ev_return']
            save_student_ckpt(eval_model, ckpt_path, extra = dict(best = ev))
        save_student_ckpt(eval_model, last_ckpt_path)
        write_summary()
        return ev

    try:
        # Iter 0: teacher-rollout BC warmup, then decay beta -> 0 for pure on-policy student DAgger
        run_eval(0, 1.0, distiller.pretrain(steps = dagger_bc_steps, epochs = dagger_bc_epochs, return_loss_breakdown = True))

        decay_iters = max(1, int(round(dagger_iters * dagger_beta_decay_frac)))
        for it in range(1, dagger_iters + 1):
            beta = max(0.0, dagger_beta_start * (1.0 - it / decay_iters)) if dagger_beta_decay_frac > 0.0 else 0.0
            cur_noise = dagger_student_noise * max(0.0, 1.0 - it / max(1, dagger_iters))
            stats = distiller.step(
                collect_steps = dagger_rollout_steps, epochs = dagger_epochs, sample = False,
                beta = beta, episode_level_beta = True, student_noise = cur_noise, return_loss_breakdown = True,
            )
            if (it % dagger_eval_every == 0) or (it == dagger_iters) or (it == 1):
                run_eval(it, beta, stats)
    finally:
        train_envs.close()
        if exists(mv_renderer):
            mv_renderer.close()

    best_final = None
    if ckpt_path.exists():
        student.load_state_dict(torch.load(ckpt_path, map_location = dev, weights_only = False)['student'])
        best_final = evaluate_allegro_vision(
            mj_model, obj_target_pos, student, dev,
            reward_fn = reward_fn, teacher_actor = teacher_actor, teacher_obs_norm = teacher_obs_norm,
            render_path = (out_path / f'allegro_{tag}.mp4') if save_video else None,
            render_label = f'{label}{shape_tag} ({distiller.count // 1000}k)', render_accent = accent,
        )

    payload = write_summary(best_final = best_final)
    if exists(best_final):
        print(
            f'[DONE {tag} s{seed}] steps={distiller.count:,} | student: {format_eval(best_final)} | '
            f'teacher: ret {teacher_ev["ev_return"]:.1f} revs {teacher_ev["ev_revs"]:+.2f} surv {teacher_ev["ev_survival"]*100:.0f}% | t={payload["total_s"]:.1f}s',
            flush = True,
        )
    return payload

def collect_ar_warmup(
    envs: AllegroCubeEnvs,
    buffer: StreamReplayBuffer,
    num_steps: int,
    *,
    seed: int,
    rho: float = 0.85,
    scale: float = 0.50,
) -> int:
    """Temporally correlated AR(1) exploration warmup to populate rich contact transitions for the WM."""
    ar = np.zeros((envs.num_envs, NUM_JOINTS), dtype = np.float32)
    rng = np.random.default_rng(seed + 1234)
    is_real = np.ones(envs.num_envs, dtype = bool)
    noise_std = math.sqrt(1.0 - rho ** 2)

    for _ in range(num_steps):
        s = envs.states.copy()
        ar = rho * ar + noise_std * rng.normal(0.0, 1.0, ar.shape).astype(np.float32)
        a = np.clip(ar * scale, -1.0, 1.0).astype(np.float32)
        _, ns, nc, term, trunc, _, _ = envs.step(a, auto_reset = True)
        done = term | trunc
        buffer.store_steps(
            state = s, action = a, next_state = ns, contacts = nc,
            terminal = term.astype(np.float32), is_real = is_real, end_episodes = done,
        )
        ar[done] = 0.0

    envs.reset_all()
    return num_steps * envs.num_envs

# unified training entrypoint

def train(
    mode: str = 'cotrain',
    shape: str | None = None,
    out_dir: str | None = None,
    seed: int = 42,
    total_env_steps: int | None = None,
    num_envs: int = 64,
    obs_window: int = 3,
    action_window: int = 2,
    resume_ckpt: str | None = None,
    resume_refill_steps: int = 256,
    fresh_wm: bool = False,
    # world model & imagination
    wm_width: int = 768,
    wm_depth: int = 3,
    num_wm_members: int = 3,
    epistemic_penalty_weight: float | None = None,
    wm_horizon: int | None = None,
    imag_horizon: int | None = None,
    batch_size: int = 256,
    warmup_wm_updates: int = 220,
    wm_weight_decay: float = 2e-2,
    wm_jacobian_reg_weight: float = 0.0,
    wm_replay_ratio: float = 1.0,
    # PPO & co-trained PPO + PCGrad(WM-BPTT)
    ppo_rollout_steps: int = 128,
    ppo_lr: float = 2.0e-4,
    ppo_critic_lr: float = 5e-4,
    ppo_init_std: float | None = None,
    cotrain_max_action_std: float | None = None,
    ppo_epochs: int = 4,
    ppo_minibatch_size: int = 512,
    ppo_entropy_weight: float = 1e-3,
    cotrain_warmup_iters: int = 3,
    cotrain_ar_warmup_steps: int | None = None,
    cotrain_breakout_homotopy: bool | None = None,
    cotrain_wm_updates: int = 16,
    cotrain_bptt_steps: int = 6,
    cotrain_bptt_lr: float = 2.0e-4,
    cotrain_bptt_beta2: float = 0.999,
    cotrain_kl_weight: float | None = None,
    cotrain_pcgrad: bool = True,
    cotrain_polish_return: float | None = 80.0,
    cotrain_polish_revs: float | None = None,
    cotrain_bptt_stop_frac: float | None = 0.62,
    polish_method: str = 'ppo',
    polish_lr: float | None = None,
    polish_std: float | None = None,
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
    # 3-camera VisionSimba student DAgger distillation (via x_ppo.DaggerDistiller)
    distill_vision: bool = False,
    teacher_ckpt: str | None = None,
    blind_student: bool = False,
    vis_window: int = 3,
    vision_img_size: int = VISION_IMG_SIZE,
    vision_share_params: bool = False,
    vision_combine_views: str = 'concat',
    dagger_iters: int = 40,
    dagger_num_envs: int = 16,
    dagger_lr: float = 3.0e-4,
    dagger_aux_priv_weight: float = 0.5,
    dagger_rep_align_weight: float = 0.25,
    # logging & rendering
    eval_every_steps: int = 40_000,
    save_video: bool = True,
    device: str | None = None,
    **dagger_overrides,
):
    assert mode in ('ppo', 'supermimic', 'supermimic_ppo', 'cotrain', 'vision_dagger'), f'unknown mode: {mode}'

    dagger_kwargs = dict(
        seed = seed,
        shape = shape,
        obs_window = obs_window,
        action_window = action_window,
        vis_window = vis_window,
        vision_img_size = vision_img_size,
        vision_share_params = vision_share_params,
        vision_combine_views = vision_combine_views,
        blind_student = blind_student,
        dagger_iters = dagger_iters,
        dagger_num_envs = dagger_num_envs,
        dagger_lr = dagger_lr,
        dagger_aux_priv_weight = dagger_aux_priv_weight,
        dagger_rep_align_weight = dagger_rep_align_weight,
        save_video = save_video,
        device = device,
        **dagger_overrides,
    )

    if mode == 'vision_dagger' or (distill_vision and exists(teacher_ckpt)):
        dagger_out = default_out_dir(shape, out_dir)
        return train_vision_dagger(teacher_ckpt = resolve_teacher_ckpt(teacher_ckpt, dagger_out), out_dir = dagger_out, **dagger_kwargs)

    resolved_shape = shape or 'cube'
    assert resolved_shape in SHAPES, f'unknown shape: {resolved_shape} (expected one of {SHAPES})'
    shape_tag = f' [{resolved_shape}]' if resolved_shape != 'cube' else ''

    preset = SHAPE_PRESETS.get(resolved_shape, SHAPE_PRESETS['sharp' if resolved_shape in SHARP_SHAPES else 'default'])
    total_env_steps = int(default(total_env_steps, preset['total_env_steps']))
    wm_horizon = int(default(wm_horizon, preset['wm_horizon']))
    imag_horizon = int(default(imag_horizon, preset['imag_horizon']))
    epistemic_penalty_weight = float(default(epistemic_penalty_weight, preset['epistemic_penalty_weight']))
    ppo_init_std = float(default(ppo_init_std, preset['ppo_init_std']))
    cotrain_max_action_std = float(default(cotrain_max_action_std, preset['cotrain_max_action_std']))
    cotrain_kl_weight = float(default(cotrain_kl_weight, preset['cotrain_kl_weight']))
    cotrain_ar_warmup_steps = int(default(cotrain_ar_warmup_steps, preset['cotrain_ar_warmup_steps']))
    cotrain_breakout_homotopy = bool(default(cotrain_breakout_homotopy, preset['cotrain_breakout_homotopy']))
    cotrain_polish_revs = default(cotrain_polish_revs, preset['cotrain_polish_revs'])
    polish_lr = float(default(polish_lr, preset['polish_lr']))
    polish_std = float(default(polish_std, preset['polish_std']))
    use_breakout_homotopy = (mode == 'cotrain') and cotrain_breakout_homotopy
    resolved_out_dir = default_out_dir(resolved_shape, out_dir)

    dev = select_device(device)
    torch.manual_seed(seed)
    np.random.seed(seed)

    out_path = Path(resolved_out_dir)
    out_path.mkdir(parents = True, exist_ok = True)

    mj_model, obj_target_pos = build_allegro_cube_model(ensure_allegro_mjcf(), shape = resolved_shape)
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
            jacobian_reg_weight = wm_jacobian_reg_weight,
            jacobian_reg_margin = 1.5,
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

    eval_reward_fn = InHandRotateReward(obj_target_z = float(obj_target_pos[2])).to(dev)
    reward_fn = InHandRotateReward(obj_target_z = float(obj_target_pos[2]), breakout = use_breakout_homotopy).to(dev)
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
    last_video_revs = -float('inf')
    last_live_video_step = -1
    polishing = False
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
    wm_is_fresh = True
    if exists(resume_path):
        rckpt = torch.load(resume_path, map_location = dev, weights_only = False)
        actor.load_state_dict(rckpt['actor'])
        ema_actor.ema_model.load_state_dict(rckpt['actor'] if mode in ('ppo', 'cotrain') else rckpt.get('ema_actor', rckpt['actor']))
        if 'obs_normalizer' in rckpt:
            supermimic.obs_normalizer.load_state_dict(rckpt['obs_normalizer'])
        if 'world_model' in rckpt and mode != 'ppo' and not fresh_wm:
            try:
                world_model.load_state_dict(rckpt['world_model'])
                wm_is_fresh = False
            except RuntimeError as e:
                print(f'[RESUME WARN] world_model shape mismatch ({e}); keeping fresh ensemble.', flush = True)
        elif fresh_wm and mode != 'ppo':
            print(f'[RESUME] fresh_wm=True; keeping freshly initialized world model ensemble.', flush = True)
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
        last_video_revs = best_revs
        polishing = bool(rckpt.get('polishing', False))
        if polishing:
            reward_fn.breakout = False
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
            shape = resolved_shape,
            seed = seed,
            total_steps = int(total_steps),
            elapsed_offset_s = round(elapsed_offset_s + (time.perf_counter() - t0), 2),
            cycle = int(cycle),
            best_return = float(best_return),
            best_revs = float(best_revs),
            polishing = bool(polishing),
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
        nonlocal next_eval_step, best_return, best_revs, last_video_revs, last_live_video_step
        if not force and total_steps < next_eval_step:
            return None
        ev = evaluate_allegro(mj_model, obj_target_pos, eval_actor, supermimic.obs_normalizer, dev, reward_fn = eval_reward_fn)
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
        improved_revs = (ev['ev_survival'] >= 0.70 and ev['ev_revs'] > best_revs)
        new_rev_video = (ev['ev_survival'] >= 0.70 and ev['ev_revs'] > last_video_revs + 0.05)
        periodic_snap = (total_steps > 0 and (last_live_video_step < 0 or total_steps - last_live_video_step >= 250_000))
        if improved_revs:
            best_revs = ev['ev_revs']
            save_ckpt(eval_actor, best_revs_ckpt_path, extra = dict(best_revs_ev = ev))
        if save_video and total_steps > 0 and (new_rev_video or periodic_snap):
            last_live_video_step = total_steps
            if new_rev_video:
                last_video_revs = ev['ev_revs']
            label, accent = MODE_META[mode]
            evaluate_allegro(
                mj_model, obj_target_pos, eval_actor, supermimic.obs_normalizer, dev,
                reward_fn = eval_reward_fn,
                render_path = out_path / f'allegro_{mode}_live.mp4',
                render_label = f'{label}{shape_tag} ({total_steps//1000}k)',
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
        save_run_plot(history, out_path / 'convergence.png', title = f'6-DoF SE(3) Allegro In-Hand Rotation{shape_tag} — {mode} (seed {seed})')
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

        if not resumed:
            supermimic.obs_normalizer.init_stats(as_tensor(train_envs.states, device = dev))
            shared_state_norm.init_stats(as_tensor(train_envs.states, device = dev))

        ar_warmed = False
        if is_cotrain and not polishing:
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
            if not resumed and cotrain_ar_warmup_steps > 0:
                total_steps += collect_ar_warmup(train_envs, buffer, cotrain_ar_warmup_steps, seed = seed)
                samp = buffer.sample(min(8192, total_steps), fields = ('state',), device = dev)['state']
                supermimic.obs_normalizer.update(samp)
                shared_state_norm.update(samp)
                ar_warmed = True

        remaining_steps = max(0, total_env_steps - total_steps)
        num_iters = math.ceil(remaining_steps / (num_envs * ppo_rollout_steps)) if remaining_steps > 0 else 0
        # Run Phase-1 breakout cosine LR over the Phase-1 half-budget; Phase 2 resets via enter_phase.
        phase1_budget = int(total_env_steps * 0.50)
        phase1_lr_iters = (
            max(1, min(num_iters, math.ceil(max(0, phase1_budget - total_steps) / (num_envs * ppo_rollout_steps))))
            if (use_breakout_homotopy and not polishing) else max(1, num_iters)
        )
        progress = total_steps / max(1, total_env_steps) if resumed else 0.0
        ppo_lr_end = ppo_lr * (0.15 if is_cotrain else 0.10)
        start_ppo_lr = cosine_interp(polish_lr, polish_lr * 0.20, progress) if polishing else cosine_interp(ppo_lr, ppo_lr_end, progress)
        start_ppo_std = float(resumed_action_std) if (resumed and exists(resumed_action_std)) else (polish_std if polishing else ppo_init_std)

        def fit_warmup_wm(tag: str = 'warmup'):
            nonlocal wm_loss, wm_is_fresh
            wm_loss = wm_trainer.fit(
                buffer, warmup_wm_updates,
                batch_size = batch_size, horizon = wm_horizon,
                fields = ('state', 'action', 'next_state', 'contacts', 'terminal'),
                sample_kwargs = dict(mixture = recent_mix, fallback_on_empty = True),
            )
            wm_is_fresh = False
            print(f'[cotrain s{seed} | WM ({num_wm_members}x{wm_width}x{wm_depth}) {tag}] steps={total_steps} | loss={wm_loss:.4f} | t={time.perf_counter()-t0:.1f}s', flush = True)

        if is_cotrain and not polishing:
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
                lr = 5e-4 if wm_is_fresh else cosine_interp(5e-4, 8e-5, progress),
                weight_decay = wm_weight_decay,
                lr_end = 8e-5,
                total_steps = (warmup_wm_updates if wm_is_fresh else 0) + phase1_lr_iters * cotrain_wm_updates,
            )
            if ar_warmed and wm_is_fresh:
                fit_warmup_wm('AR warmup')

            bptt_lr_end = cotrain_bptt_lr * 0.20
            cotrain_kw = dict(
                world_model_trainer = wm_trainer,
                world_model_horizon = wm_horizon,
                world_model_updates = cotrain_wm_updates,
                world_model_batch_size = batch_size,
                world_model_replay_fn = sample_wm_replay,
                world_model_replay_ratio = wm_replay_ratio,
                bptt_updates = cotrain_bptt_steps,
                bptt_horizon = imag_horizon,
                bptt_batch_size = batch_size,
                bptt_lr = cosine_interp(cotrain_bptt_lr, bptt_lr_end, progress),
                bptt_lr_end = bptt_lr_end,
                bptt_betas = (0.9, cotrain_bptt_beta2),
                bptt_kl_weight = cotrain_kl_weight,
                bptt_pcgrad = cotrain_pcgrad,
                bptt_warmup_steps = 0 if ar_warmed else max(0, cotrain_warmup_iters - (1 if resumed else 2)),
                bptt_seed_fn = sample_bptt_seed,
                bptt_actor_loss_kwargs = dict(risk_aversion = 0.0),
                on_rollout = lambda r: store_rollout_to_buffer(buffer, r),
            )

        po = supermimic.policy_optimizer(
            method = polish_method if polishing else 'ppo',
            lr = start_ppo_lr,
            lr_end = (polish_lr * 0.20) if polishing else ppo_lr_end,
            total_steps = phase1_lr_iters,
            critic_lr = ppo_critic_lr,
            init_action_std = start_ppo_std,
            min_action_std = 0.04 if is_cotrain else 0.03,
            max_action_std = cotrain_max_action_std if is_cotrain else 0.60,
            action_clip = (-1.0, 1.0),
            per_action_dim = True,
            entropy_weight = 1e-4 if polishing else ppo_entropy_weight,
            epochs = ppo_epochs,
            minibatch_size = ppo_minibatch_size,
            sync_ema_critic = is_cotrain and not polishing,
            **cotrain_kw,
        )

        if not resumed:
            maybe_eval(mode, actor, force = True)
            next_eval_step = ((total_steps // eval_every_steps) + 1) * eval_every_steps

        last_po_std = start_ppo_std
        norm_update_stop_steps = min(total_env_steps * 0.25, 350_000) if use_breakout_homotopy else (total_env_steps * 0.25)
        polish_step_trigger = int(cotrain_bptt_stop_frac * total_env_steps) if (is_cotrain and exists(cotrain_bptt_stop_frac) and 0.0 < cotrain_bptt_stop_frac < 1.0) else None
        for it in range(1, num_iters + 1):
            hit_spike = exists(cotrain_polish_return) and best_return >= cotrain_polish_return
            hit_revs = exists(cotrain_polish_revs) and best_revs >= cotrain_polish_revs
            hit_step = exists(polish_step_trigger) and total_steps >= polish_step_trigger and (best_return >= 25.0 or best_revs >= 0.75)
            if is_cotrain and not polishing and (hit_spike or hit_revs or hit_step):
                polishing = True
                restore_path = None
                if (not hit_spike) and best_revs_ckpt_path.exists() and (hit_revs or best_return < 25.0):
                    restore_path = best_revs_ckpt_path
                elif ckpt_path.exists() and best_return >= 25.0:
                    restore_path = ckpt_path
                if exists(restore_path):
                    best_ck = torch.load(restore_path, map_location = dev, weights_only = False)
                    actor.load_state_dict(best_ck['actor'])
                    if 'critic' in best_ck and not use_breakout_homotopy:
                        critic.load_state_dict(best_ck['critic'])

                # Ground Phase-2 polish on the exact unmodified InHandRotateReward.
                reward_fn.breakout = False
                po.bptt_updates = 0
                po.world_model_trainer = None
                po.on_rollout = None
                po.sync_ema_critic = False
                po.method = polish_method
                po.eps_clip = 0.12 if hit_spike else 0.2
                po.epochs = 3 if hit_spike else ppo_epochs
                po.entropy_weight = 1e-4
                rem_polish_iters = max(1, math.ceil((total_env_steps - total_steps) / (num_envs * ppo_rollout_steps)))
                po.enter_phase(
                    lr = polish_lr,
                    lr_end = polish_lr * 0.20,
                    total_steps = rem_polish_iters,
                    action_std = polish_std,
                    reset_actor_optimizer = True,
                    reset_critic_optimizer = use_breakout_homotopy,
                )
                train_envs.reset_all()
                po.warmup_critic(
                    get_state, step_env, ppo_rollout_steps,
                    num_rollouts = 5 if use_breakout_homotopy else 3,
                    min_rollouts = 3 if use_breakout_homotopy else 2,
                    target_ev = 0.88,
                    verbose = False,
                )
                print(
                    f'[cotrain s{seed} | -> {polish_method.upper()} polish] steps={total_steps:,} | '
                    f'best_ret={best_return:.1f} best_revs={best_revs:+.2f} | lr={polish_lr:.1e} std={polish_std:.2f}',
                    flush = True,
                )
                maybe_eval(polish_method, actor, force = True)

            rollout = po.collect(get_state, step_env, ppo_rollout_steps)

            if it == 1 and not resumed and not ar_warmed:
                flat_s = rearrange(rollout.states, 'b t d -> (b t) d')
                supermimic.obs_normalizer.update(flat_s)
                shared_state_norm.update(flat_s)
                stats = po.update(rollout, critic_only = True)
                if is_cotrain and not polishing:
                    po.sync_target_critic()
                extra = dict(action_std = round(stats.action_std, 4), critic_ev = round(stats.critic_ev, 4), max_abs_log_ratio = round(stats.max_abs_log_ratio, 4))
                maybe_eval(polish_method if polishing else mode, actor, force = (it == num_iters), extra_stats = extra)
                continue

            if total_steps <= norm_update_stop_steps:
                flat_s = rearrange(rollout.states, 'b t d -> (b t) d')
                supermimic.obs_normalizer.update(flat_s)
                shared_state_norm.update(flat_s)

            if is_cotrain and not polishing and wm_is_fresh and it == cotrain_warmup_iters:
                fit_warmup_wm()

            stats = po.update(rollout)
            if stats.wm_loss > 0.0:
                wm_loss = stats.wm_loss
            last_po_std = float(stats.action_std)

            extra = dict(
                action_std = round(stats.action_std, 4),
                critic_ev = round(stats.critic_ev, 4),
                max_abs_log_ratio = round(stats.max_abs_log_ratio, 4),
            )
            if is_cotrain and not polishing and cotrain_bptt_steps > 0 and (ar_warmed or it >= cotrain_warmup_iters):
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
            reward_fn = eval_reward_fn,
            render_path = (out_path / f'allegro_{mode}.mp4') if save_video else None,
            render_label = f'{label}{shape_tag} ({total_steps//1000}k)',
            render_accent = accent,
        )

    save_run_plot(history, out_path / 'convergence.png', title = f'6-DoF SE(3) Allegro In-Hand Rotation{shape_tag} — {mode} (seed {seed})')
    total_elapsed = round(elapsed_offset_s + time.perf_counter() - t0, 2)
    payload = dict(
        mode = mode,
        shape = resolved_shape,
        seed = seed,
        total_env_steps = int(total_steps),
        total_s = total_elapsed,
        best_final = best_final,
        last = history[-1] if history else None,
        history = history,
    )
    (out_path / 'metrics.json').write_text(json.dumps(payload, indent = 2))
    print(f'[DONE {mode} s{seed}] steps={total_steps} | best_ret={best_final["ev_return"]:.1f} | best_revs={best_final["ev_revs"]:+.2f} | surv={best_final["ev_survival"]*100:.0f}% | t={payload["total_s"]:.1f}s', flush = True)

    if distill_vision:
        best_teacher_path = ckpt_path if ckpt_path.exists() else last_ckpt_path
        student_sub = out_path / ('blind_dagger' if blind_student else 'vision_dagger')
        payload['vision_dagger'] = train_vision_dagger(
            teacher_ckpt = best_teacher_path,
            out_dir = student_sub,
            **{**dagger_kwargs, 'shape': resolved_shape},
        )
    return payload

if __name__ == '__main__':
    fire.Fire(train)
