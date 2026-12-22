from __future__ import annotations

import math
from types import SimpleNamespace

from einops import einsum, rearrange, reduce
import mujoco
import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F

from train_microduck_skill import (
    STEP_DT,
    TRUNK_BODY,
    TWO_FEET,
    NUM_JOINTS,
    Task,
    default,
    ensure_microduck_dir,
    exists,
    fall_prob,
    rotate_heading,
    yaw_from_quat
)

# court & ball constants

SOCCER_BALL_RADIUS = 0.035
SOCCER_BALL_MASS = 0.015
SOCCER_BALL_ROLLING_FRIC = 0.004
SOCCER_BALL_RGBA = (1., 0.42, 0.04, 1.)
BALL_PARK_POS = (25., 25., SOCCER_BALL_RADIUS)

PITCH_HALF_X = 0.88
PITCH_HALF_Y = 0.68
GOAL_HALF_Y = 0.40
GOAL_DEPTH = 0.24
GOAL_HEIGHT = 0.28
WALL_HEIGHT = 0.085
WALL_THICK = 0.025
CORNER_BEVEL = 0.14

NUM_COURT_OPPONENTS = 4
DIM_COURT_STATE = 6

FLOOR_RGB1 = (0.16, 0.36, 0.22)
FLOOR_RGB2 = (0.13, 0.30, 0.18)
COLOR_WALL = (0.65, 0.70, 0.75, 1.)
COLOR_LINE = (0.94, 0.96, 0.96, 0.92)
EGO_TARGET_GOAL = (0.08, 0.92, 0.25, 1.)
EGO_OWN_GOAL = (0.12, 0.62, 0.98, 1.)
EGO_TEAMMATE = (0.98, 0.90, 0.08, 1.)
EGO_OPPONENT = (0.95, 0.12, 0.55, 1.)

# helpers

def wrap_angle(angle: float) -> float:
    return ((angle + math.pi) % (2. * math.pi)) - math.pi

def unit_vec(az: float) -> np.ndarray:
    return np.array([math.cos(az), math.sin(az)], dtype = np.float64)

def rand_sign(rng) -> float:
    return 1. if rng.random() < 0.5 else -1.

def _tip_xy(az: float, is_adv: bool, eval_mode: bool, rng) -> np.ndarray:
    ca, sa = math.cos(az), math.sin(az)
    if is_adv:
        return np.array([-sa, ca]) * float(rng.uniform(0.55, 1.))
    if eval_mode:
        return np.array([0.55 * sa, -0.55 * ca])
    return rng.uniform(-1., 1., size = 2)

def add_soccer_court(
    spec: mujoco.MjSpec,
    *,
    num_opponents: int = NUM_COURT_OPPONENTS,
    include_ball: bool = True,
    num_ragdolls: int = 0
):
    """Add walled soccer court, goals, mocap obstacle ducks, and optional ball / dogpile ragdolls."""
    for geom in spec.worldbody.geoms:
        if geom.name == 'floor':
            geom.contype = 1 | 16
            geom.conaffinity = 1 | 4

    for tex in spec.textures:
        if tex.name == 'groundplane':
            tex.rgb1[:] = FLOOR_RGB1
            tex.rgb2[:] = FLOOR_RGB2

    if include_ball:
        ball = spec.worldbody.add_body()
        ball.name = 'soccer_ball'
        ball.pos[:] = [0.18, 0., SOCCER_BALL_RADIUS]
        ball.add_freejoint().name = 'ball_free'

        ball_geom = ball.add_geom()
        ball_geom.name = 'ball_geom'
        ball_geom.type = mujoco.mjtGeom.mjGEOM_SPHERE
        ball_geom.mass = SOCCER_BALL_MASS
        ball_geom.size[:] = [SOCCER_BALL_RADIUS, 0., 0.]
        ball_geom.rgba[:] = SOCCER_BALL_RGBA
        ball_geom.contype = 4
        ball_geom.conaffinity = 8 | 16
        ball_geom.condim = 6
        ball_geom.priority = 1
        ball_geom.friction[:] = [0.35, 0.005, SOCCER_BALL_ROLLING_FRIC]
        ball_geom.solref[:] = [0.006, 0.55]

        ref = mujoco.MjSpec.from_file(str(ensure_microduck_dir() / 'robot_groundcontact.xml'))
        for sensor in list(ref.sensors):
            ref.delete(sensor)
        ref_model = ref.compile()

        foot_meshes = {'sole_left', 'sole_right', 'foot_left', 'foot_right'}
        for i in range(ref_model.ngeom):
            mesh_id = ref_model.geom_dataid[i]
            mesh_name = mujoco.mj_id2name(ref_model, mujoco.mjtObj.mjOBJ_MESH, mesh_id) if mesh_id >= 0 else ''
            if mesh_name not in foot_meshes:
                continue

            body_name = mujoco.mj_id2name(ref_model, mujoco.mjtObj.mjOBJ_BODY, ref_model.geom_bodyid[i]) or ''
            box = spec.body(body_name).add_geom()
            box.name = f'ball_foot_{body_name}_{mesh_name}_{i}'
            box.type = mujoco.mjtGeom.mjGEOM_BOX
            box.pos[:] = ref_model.geom_pos[i]
            box.quat[:] = ref_model.geom_quat[i]
            box.size[:] = ref_model.geom_size[i]
            box.contype = 8
            box.conaffinity = 4
            box.condim = 3
            box.density = 0.
            box.solref[:] = [0.004, 0.40]
            box.rgba[:] = [0., 0., 0., 0.]

    def add_box(
        name: str,
        pos: list[float],
        size: list[float],
        rgba: tuple[float, ...] | list[float],
        *,
        euler_z: float = 0.,
        collide: bool = False,
        solref: tuple[float, float] = (0.008, 0.45)
    ):
        geom = spec.worldbody.add_geom()
        geom.name = name
        geom.type = mujoco.mjtGeom.mjGEOM_BOX
        geom.pos[:] = pos
        geom.size[:] = size
        geom.rgba[:] = rgba
        if abs(euler_z) > 1e-9:
            geom.quat[:] = [math.cos(0.5 * euler_z), 0., 0., math.sin(0.5 * euler_z)]
        geom.contype, geom.conaffinity = (1 | 16, 1 | 4) if collide else (0, 0)
        if collide:
            geom.condim = 1
            geom.solref[:] = solref

    px, py = PITCH_HALF_X, PITCH_HALF_Y
    gy, gd, gh = GOAL_HALF_Y, GOAL_DEPTH, GOAL_HEIGHT
    wh, wt = WALL_HEIGHT, WALL_THICK
    lz, lt = 0.001, 0.009
    invis = (0., 0., 0., 0.)
    rim_h = 0.36
    rim_z = wh + rim_h

    for name, pos, size in (
        ('line_mid',     [ 0.,  0., lz], [lt, py, lz]),
        ('line_top',     [ 0.,  py, lz], [px, lt, lz]),
        ('line_bot',     [ 0., -py, lz], [px, lt, lz]),
        ('line_end_pos', [ px,  0., lz], [lt, py, lz]),
        ('line_end_neg', [-px,  0., lz], [lt, py, lz]),
        ('center_spot',  [ 0.,  0., lz], [0.035, 0.035, lz])
    ):
        add_box(name, pos, size, COLOR_LINE)

    for sy, tag in ((1., 'north'), (-1., 'south')):
        add_box(f'wall_{tag}', [0., sy * (py + wt), 0.5 * wh], [px + wt, wt, 0.5 * wh], COLOR_WALL, collide = True)
        add_box(f'rim_{tag}',  [0., sy * (py + wt), rim_z],    [px + wt, wt, rim_h],    invis,      collide = True)

    wing_h = 0.5 * (py - gy)
    wing_cy = gy + wing_h
    post_r = 0.020
    net_sr = (0.045, 2.5)

    for sgn, tag, gcol in ((1., 'pos', EGO_TARGET_GOAL), (-1., 'neg', EGO_OWN_GOAL)):
        net_col = [*gcol[:3], 0.38]
        for sy, side in ((1., 'n'), (-1., 's')):
            add_box(
                f'wall_end_{tag}_{side}',
                [sgn * (px + wt), sy * wing_cy, 0.5 * wh], [wt, wing_h, 0.5 * wh],
                COLOR_WALL, collide = True
            )
            add_box(
                f'rim_end_{tag}_{side}',
                [sgn * (px + wt), sy * wing_cy, rim_z], [wt, wing_h, rim_h],
                invis, collide = True
            )
            add_box(
                f'goal_{tag}_post_{side}',
                [sgn * (px + post_r), sy * (gy + post_r), 0.5 * gh],
                [post_r, post_r, 0.5 * gh],
                gcol,
                collide = True
            )
            add_box(
                f'goal_{tag}_side_{side}',
                [sgn * (px + 0.5 * gd), sy * (gy + wt), 0.5 * gh],
                [0.5 * gd, wt, 0.5 * gh],
                net_col,
                collide = True,
                solref = net_sr
            )

        add_box(
            f'rim_goal_top_{tag}',
            [sgn * (px + wt), 0., gh + 0.24], [wt, gy + wt, 0.24],
            invis, collide = True
        )
        add_box(
            f'goal_{tag}_crossbar',
            [sgn * (px + post_r), 0., gh + post_r], [post_r, gy + 2. * post_r, post_r],
            gcol, collide = True
        )
        add_box(
            f'goal_{tag}_back',
            [sgn * (px + gd + wt), 0., 0.5 * gh], [wt, gy + wt, 0.5 * gh],
            net_col, collide = True, solref = net_sr
        )

    bev_h = CORNER_BEVEL / math.sqrt(2.) + 0.01
    for sx in (-1., 1.):
        for sy in (-1., 1.):
            tag = f'{"p" if sx > 0 else "n"}{"p" if sy > 0 else "n"}'
            add_box(
                f'wall_corner_{tag}',
                [sx * (px - 0.5 * CORNER_BEVEL), sy * (py - 0.5 * CORNER_BEVEL), 0.5 * wh],
                [wt * 0.8, bev_h, 0.5 * wh],
                COLOR_WALL,
                euler_z = math.pi / 4. if sx * sy > 0 else -math.pi / 4.,
                collide = True
            )

    for oi in range(num_opponents):
        opp = spec.worldbody.add_body()
        opp.name = f'obs_duck_{oi}'
        opp.mocap = True
        opp.pos[:] = [0.50 - 0.30 * oi, 0.40 if oi % 2 == 0 else -0.40, 0.]

        col = EGO_TEAMMATE if oi == num_opponents - 1 else EGO_OPPONENT
        parts = (
            ('feet',  [0.000, 0., 0.024], [0.044, 0.048, 0.024], [0.95, 0.52, 0.12, 1.]),
            ('torso', [0.000, 0., 0.096], [0.044, 0.042, 0.052], col),
            ('head',  [0.010, 0., 0.192], [0.048, 0.040, 0.036], col)
        )
        for part, ppos, psize, prgba in parts:
            geom = opp.add_geom()
            geom.name = f'obs_duck_{oi}_{part}'
            geom.type = mujoco.mjtGeom.mjGEOM_BOX
            geom.pos[:] = ppos
            geom.size[:] = psize
            geom.rgba[:] = prgba
            geom.contype = 1 | 16
            geom.conaffinity = 1 | 4
            geom.condim = 1
            geom.solref[:] = [0.008, 0.45]

    for ri in range(num_ragdolls):
        rag = spec.worldbody.add_body()
        rag.name = f'dogpile_{ri}'
        rag.pos[:] = [20. + 1.5 * ri, 20., 0.08]
        rag.add_freejoint().name = f'dogpile_{ri}_free'

        geom = rag.add_geom()
        geom.name = f'dogpile_{ri}_body'
        geom.type = mujoco.mjtGeom.mjGEOM_CAPSULE
        geom.size[:] = [0.050, 0.062, 0.]
        geom.mass = 0.72
        geom.rgba[:] = EGO_OPPONENT if ri == 0 else EGO_TEAMMATE
        geom.contype = 1
        geom.conaffinity = 1
        geom.condim = 1
        geom.solref[:] = [0.025, 1.]

def resolve_soccer_ball_ids(model: mujoco.MjModel) -> SimpleNamespace:
    ball_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'ball_free')
    return SimpleNamespace(
        qpos_adr = int(model.jnt_qposadr[ball_jnt]),
        dof_adr = int(model.jnt_dofadr[ball_jnt]),
        ball_geom = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'ball_geom')),
        foot_geoms = (
            int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'left_foot_collision')),
            int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'right_foot_collision'))
        ),
        foot_boxes = {
            g for g in range(model.ngeom)
            if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or '').startswith('ball_foot_')
        }
    )

def place_soccer_ball(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    ids: SimpleNamespace,
    bx: float,
    by: float,
    vel_xy: tuple[float, float] = (0., 0.)
):
    bx = float(np.clip(bx, -(PITCH_HALF_X - 0.042), PITCH_HALF_X - 0.042))
    by = float(np.clip(by, -(PITCH_HALF_Y - 0.042), PITCH_HALF_Y - 0.042))
    data.qpos[ids.qpos_adr : ids.qpos_adr + 7] = [bx, by, SOCCER_BALL_RADIUS, 1., 0., 0., 0.]
    data.qvel[ids.dof_adr : ids.dof_adr + 6] = [vel_xy[0], vel_xy[1], 0., 0., 0., 0.]
    mujoco.mj_forward(model, data)

def park_soccer_ball(model: mujoco.MjModel, data: mujoco.MjData, ids: SimpleNamespace):
    data.qpos[ids.qpos_adr : ids.qpos_adr + 7] = [*BALL_PARK_POS, 1., 0., 0., 0.]
    data.qvel[ids.dof_adr : ids.dof_adr + 6] = 0.
    mujoco.mj_forward(model, data)

def foot_ball_contact(ids: SimpleNamespace, data: mujoco.MjData) -> float:
    bg = ids.ball_geom
    for ci in range(data.ncon):
        g1, g2 = int(data.contact[ci].geom1), int(data.contact[ci].geom2)
        if (g1 == bg and g2 in ids.foot_boxes) or (g2 == bg and g1 in ids.foot_boxes):
            return 1.
    return 0.

# perturbations & court obstacle manager

class RandomPush:
    """Applies lateral wrenches, body-check impulses, and joint micro-noise (with optional biomechanical targeting)."""

    def __init__(self, scale: float = 1., adv_prob: float = 0.):
        self.scale = float(scale)
        self.adv_prob = float(np.clip(adv_prob, 0., 1.))
        self.progress = 0.40
        self._state: dict[int, dict] = {}
        self._foot_geoms: tuple[int, int] | None = None

    def on_progress(self, frac: float):
        self.progress = 0.40 + 0.60 * float(np.clip(frac / 0.60, 0., 1.))

    def _resolve_feet(self, model: mujoco.MjModel | None) -> tuple[int, int] | None:
        if exists(self._foot_geoms) or not exists(model):
            return self._foot_geoms
        lf = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'left_foot_collision'))
        rf = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'right_foot_collision'))
        if lf >= 0 and rf >= 0:
            self._foot_geoms = (lf, rf)
        return self._foot_geoms

    def _adversarial_azimuth(self, model: mujoco.MjModel | None, data: mujoco.MjData, rng) -> tuple[float, bool]:
        lean = rearrange(data.xmat[TRUNK_BODY], '(i j) -> i j', i = 3, j = 3)[:2, 2]
        if np.linalg.norm(lean) > 0.055:
            return math.atan2(lean[1], lean[0]) + float(rng.uniform(-0.28, 0.28)), True

        feet = self._resolve_feet(model)
        if exists(feet):
            pl, pr = data.geom_xpos[feet[0]], data.geom_xpos[feet[1]]
            dz = float(pl[2] - pr[2])
            if abs(dz) > 0.004:
                diff = (pl - pr) if dz > 0. else (pr - pl)
                if np.linalg.norm(diff[:2]) > 0.01:
                    return math.atan2(diff[1], diff[0]) + float(rng.uniform(-0.32, 0.32)), True

        vel = data.qvel[:2]
        if np.linalg.norm(vel) > 0.12:
            return math.atan2(vel[1], vel[0]) + rand_sign(rng) * (0.5 * math.pi) + float(rng.uniform(-0.30, 0.30)), True

        return float(rng.uniform(-math.pi, math.pi)), False

    def _sample_azimuth(
        self,
        model: mujoco.MjModel | None,
        data: mujoco.MjData,
        rng,
        eval_az: float,
        eval_mode: bool
    ) -> tuple[float, bool]:
        if eval_mode:
            return eval_az, False
        if self.adv_prob > 0. and rng.random() < self.adv_prob:
            return self._adversarial_azimuth(model, data, rng)
        return float(rng.uniform(-math.pi, math.pi)), False

    def reset(self, data: mujoco.MjData, rng, *, env_idx: int, eval_mode: bool = False):
        data.xfrc_applied[TRUNK_BODY, :] = 0.
        data.qfrc_applied[:] = 0.
        self._state[env_idx] = dict(
            next_force = (65 + (env_idx % 4) * 10) if eval_mode else int(rng.integers(22, 62)),
            force_rem = 0,
            wrench = np.zeros(6, dtype = np.float64),
            next_imp = (115 + (env_idx % 4) * 12) if eval_mode else int(rng.integers(32, 85)),
            num_events = 0
        )

    def step(
        self,
        data: mujoco.MjData,
        sim_step: int,
        rng,
        *,
        env_idx: int,
        eval_mode: bool = False,
        mult: float = 1.,
        model: mujoco.MjModel | None = None
    ):
        if self.scale <= 0. or mult <= 0.:
            data.xfrc_applied[TRUNK_BODY, :] = 0.
            data.qfrc_applied[:] = 0.
            return

        if env_idx not in self._state:
            self.reset(data, rng, env_idx = env_idx, eval_mode = eval_mode)

        state = self._state[env_idx]
        strength = self.scale * mult * (0.85 if eval_mode else self.progress)

        if state['force_rem'] > 0:
            data.xfrc_applied[TRUNK_BODY, :] = state['wrench']
            state['force_rem'] -= 1
            if state['force_rem'] == 0:
                data.xfrc_applied[TRUNK_BODY, :] = 0.
        elif sim_step >= state['next_force']:
            ev = state['num_events']
            az, is_adv = self._sample_azimuth(model, data, rng, (env_idx * 1.15 + ev * 2.1) % (2. * math.pi), eval_mode)
            fm = (0.75 if eval_mode else float(rng.uniform(0.42 if is_adv else 0.30, 1.))) * 1.65 * strength
            fz = 0. if eval_mode else float(rng.uniform(-0.35, 0.35)) * strength
            tx, ty = _tip_xy(az, is_adv, eval_mode, rng) * (0.068 if is_adv else 0.062) * strength
            tz_sign = 1. if (env_idx + ev) % 2 == 0 else -1.
            tz = (0.45 * tz_sign if eval_mode else float(rng.uniform(-1., 1.))) * 0.055 * strength

            state['wrench'] = np.array([*(fm * unit_vec(az)), fz, tx, ty, tz], dtype = np.float64)
            state['force_rem'] = 10 if eval_mode else int(rng.integers(6, 16))
            state['next_force'] = sim_step + (85 if eval_mode else state['force_rem'] + int(rng.integers(24, 65)))
            state['num_events'] += int(eval_mode)
            data.xfrc_applied[TRUNK_BODY, :] = state['wrench']
        else:
            data.xfrc_applied[TRUNK_BODY, :] = 0.

        if state['force_rem'] == 0 and sim_step >= state['next_imp']:
            ev = state['num_events']
            az, is_adv = self._sample_azimuth(model, data, rng, (env_idx * 1.57 + 0.7 + ev * 1.9) % (2. * math.pi), eval_mode)
            vm = (0.78 if eval_mode else float(rng.uniform(0.42 if is_adv else 0.30, 1.))) * 0.34 * strength

            data.qvel[:2] += vm * unit_vec(az)
            data.qvel[3:5] += _tip_xy(az, is_adv, eval_mode, rng) * (1.95 if is_adv else 1.85) * strength
            if not eval_mode:
                data.qvel[5] += float(rng.uniform(-1., 1.)) * 1.80 * strength

            state['next_imp'] = sim_step + (95 if eval_mode else int(rng.integers(45, 95)))
            state['next_force'] = max(state['next_force'], sim_step + 22)
            state['num_events'] += int(eval_mode)

        if eval_mode:
            data.qfrc_applied[6 : 6 + NUM_JOINTS] = 0.
        else:
            data.qvel[6 : 6 + NUM_JOINTS] += rng.normal(0., 0.09 * strength, size = NUM_JOINTS)
            data.qfrc_applied[6 : 6 + NUM_JOINTS] = rng.normal(0., 0.024 * strength, size = NUM_JOINTS)

class ContestedBallPerturb:
    """Applies opponent ball pokes and 50/50 contact body-checks near the ball during training."""

    def __init__(self, scale: float = 0.):
        self.scale = float(scale)
        self.progress = 0.35
        self._cd: dict[int, int] = {}

    def on_progress(self, frac: float):
        self.progress = 0.35 + 0.65 * float(np.clip(frac / 0.65, 0., 1.))

    def reset(self, *, env_idx: int):
        self._cd[env_idx] = 18

    def step(
        self,
        data: mujoco.MjData,
        ids: SimpleNamespace,
        sim_step: int,
        rng,
        *,
        env_idx: int,
        eval_mode: bool = False
    ):
        if eval_mode or self.scale <= 0. or sim_step < self._cd.get(env_idx, 0):
            return

        diff = data.qpos[ids.qpos_adr : ids.qpos_adr + 2] - data.xpos[TRUNK_BODY, :2]
        dist = float(np.linalg.norm(diff))
        if dist > 0.32 or abs(float(data.qpos[ids.qpos_adr])) > PITCH_HALF_X + 1.:
            return

        strength = self.scale * self.progress
        if foot_ball_contact(ids, data) > 0.5 and rng.random() < 0.45:
            az = yaw_from_quat(data.qpos[3:7]) + rand_sign(rng) * float(rng.uniform(0.95, 2.20))
            u = unit_vec(az)
            data.qvel[:2] += float(rng.uniform(0.11, 0.24)) * strength * u
            data.qvel[3:5] += 1.15 * strength * np.array([-u[1], u[0]])
            self._cd[env_idx] = sim_step + int(rng.integers(24, 52))
        elif 0.08 < dist < 0.28 and rng.random() < 0.06:
            poke_az = math.atan2(diff[1], diff[0]) + rand_sign(rng) * float(rng.uniform(0.85, 2.15))
            data.qvel[ids.dof_adr : ids.dof_adr + 2] += float(rng.uniform(0.14, 0.34)) * strength * unit_vec(poke_az)
            self._cd[env_idx] = sim_step + int(rng.integers(28, 60))

class CourtManager:
    """Manages court spawns, patrolling opponent obstacles, wall-hug ball sampling, and contact queries."""

    EVAL_SPAWNS = (
        (-0.45,  0.00,  0.00),
        (-0.35,  0.22, -0.35),
        (-0.40, -0.22,  0.35),
        ( 0.00,  0.00,  0.00)
    )

    def __init__(self, *, patrol_speed: float = 0.12):
        self.patrol_speed = float(patrol_speed)
        self._handles: SimpleNamespace | None = None
        self._obs: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def handles(self, model: mujoco.MjModel) -> SimpleNamespace:
        if not exists(self._handles):
            mocap, ragdolls = [], []
            duck_geoms, wall_geoms, ego_bodies = set(), set(), set()

            for body_id in range(1, model.nbody):
                name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id) or ''
                if name.startswith('obs_duck_') and model.body_mocapid[body_id] >= 0:
                    mocap.append(int(model.body_mocapid[body_id]))
                elif name.startswith('dogpile_'):
                    jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f'{name}_free')
                    if jnt_id >= 0:
                        ragdolls.append((body_id, int(model.jnt_qposadr[jnt_id]), int(model.jnt_dofadr[jnt_id])))
                elif not name.startswith(('ball', 'soccer_ball', 'target')):
                    ego_bodies.add(body_id)

            for geom_id in range(model.ngeom):
                name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ''
                if name.startswith(('obs_duck_', 'dogpile_')):
                    duck_geoms.add(geom_id)
                elif name.startswith(('wall_', 'rim_', 'goal_')):
                    wall_geoms.add(geom_id)

            self._handles = SimpleNamespace(
                mocap = mocap,
                ragdolls = ragdolls,
                duck_g = duck_geoms,
                wall_g = wall_geoms,
                ego_b = ego_bodies
            )
        return self._handles

    def place_duck(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        rng,
        *,
        eval_mode: bool,
        env_idx: int,
        xy_lim: tuple[float, float] = (0.56, 0.40),
        fixed: tuple[float, float, float] | None = None
    ):
        if exists(fixed):
            x0, y0, yaw0 = fixed
        elif eval_mode:
            x0, y0, yaw0 = self.EVAL_SPAWNS[env_idx % len(self.EVAL_SPAWNS)]
        else:
            x0 = float(rng.uniform(-xy_lim[0], xy_lim[0]))
            y0 = float(rng.uniform(-xy_lim[1], xy_lim[1]))
            yaw0 = float(rng.uniform(-math.pi, math.pi))

        data.qpos[0], data.qpos[1] = x0, y0
        q_out = np.zeros(4, dtype = np.float64)
        yaw_quat = np.array([math.cos(0.5 * yaw0), 0., 0., math.sin(0.5 * yaw0)])
        mujoco.mju_mulQuat(q_out, yaw_quat, data.qpos[3:7])
        data.qpos[3:7] = q_out
        mujoco.mj_forward(model, data)

    def reset_opponents(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        rng,
        *,
        env_idx: int,
        eval_mode: bool,
        avoid_xy = (),
        corridor_xy: tuple[float, float] | None = None,
        min_clear: float = 0.27
    ):
        handles = self.handles(model)
        tx, ty = float(data.xpos[TRUNK_BODY, 0]), float(data.xpos[TRUNK_BODY, 1])
        keep = [(tx, ty), *avoid_xy]

        num_opp = len(handles.mocap)
        pos = np.zeros((num_opp, 2), dtype = np.float64)
        vel = np.zeros((num_opp, 2), dtype = np.float64)
        x_lim, y_lim = PITCH_HALF_X - 0.17, PITCH_HALF_Y - 0.17

        for oi, mid in enumerate(handles.mocap):
            placed = False
            if oi == 0 and exists(corridor_xy):
                dx, dy = corridor_xy[0] - tx, corridor_xy[1] - ty
                dist = math.hypot(dx, dy)
                if dist > 0.55:
                    frac = 0.50 if eval_mode else float(rng.uniform(0.38, 0.65))
                    side_sign = 1. if env_idx % 2 == 0 else -1.
                    side_mag = 0.16 if eval_mode else float(rng.uniform(0.14, 0.24)) * float(rng.choice([-1., 1.]))
                    side = side_sign * side_mag
                    cx = float(np.clip(tx + frac * dx - (dy / dist) * side, -x_lim, x_lim))
                    cy = float(np.clip(ty + frac * dy + (dx / dist) * side, -y_lim, y_lim))
                    if all(math.hypot(cx - ax, cy - ay) >= min_clear for ax, ay in keep):
                        pos[oi] = [cx, cy]
                        placed = True

            if not placed:
                for attempt in range(12 if eval_mode else 30):
                    if eval_mode:
                        ang = env_idx * 0.9 + oi * 1.65 + attempt * 0.52
                        rad = 0.42 + 0.14 * (oi % 2)
                        cx = float(np.clip(tx + rad * math.cos(ang), -x_lim, x_lim))
                        cy = float(np.clip(ty + rad * math.sin(ang), -y_lim, y_lim))
                    else:
                        cx = float(rng.uniform(-x_lim, x_lim))
                        cy = float(rng.uniform(-y_lim, y_lim))

                    if all(math.hypot(cx - ax, cy - ay) >= min_clear for ax, ay in keep):
                        pos[oi] = [cx, cy]
                        placed = True
                        break

            if not placed:
                pos[oi] = [0.68 * (1 if oi % 2 == 0 else -1), 0.48 * (1 if oi < 2 else -1)]
            keep.append((float(pos[oi, 0]), float(pos[oi, 1])))

            if self.patrol_speed > 0. and oi % 2 == 1:
                spd = self.patrol_speed * (0.85 if eval_mode else float(rng.uniform(0.5, 1.25)))
                yaw = (env_idx * 1.1 + oi * 1.7) if eval_mode else float(rng.uniform(-math.pi, math.pi))
                vel[oi] = [spd * math.cos(yaw), spd * math.sin(yaw)]
            else:
                yaw = math.atan2(ty - pos[oi, 1], tx - pos[oi, 0])

            data.mocap_pos[mid] = [pos[oi, 0], pos[oi, 1], 0.]
            data.mocap_quat[mid] = [math.cos(0.5 * yaw), 0., 0., math.sin(0.5 * yaw)]

        self._obs[env_idx] = (pos, vel)
        mujoco.mj_forward(model, data)

    def step_opponents(self, model: mujoco.MjModel, data: mujoco.MjData, *, env_idx: int):
        if env_idx not in self._obs:
            return

        pos, vel = self._obs[env_idx]
        x_lim, y_lim = PITCH_HALF_X - 0.16, PITCH_HALF_Y - 0.16

        for oi, mid in enumerate(self.handles(model).mocap):
            vx, vy = float(vel[oi, 0]), float(vel[oi, 1])
            if abs(vx) < 1e-6 and abs(vy) < 1e-6:
                continue

            nx = float(pos[oi, 0]) + vx * STEP_DT
            ny = float(pos[oi, 1]) + vy * STEP_DT
            if abs(nx) > x_lim:
                vel[oi, 0] = -vx
                nx = float(np.clip(nx, -x_lim, x_lim))
            if abs(ny) > y_lim:
                vel[oi, 1] = -vy
                ny = float(np.clip(ny, -y_lim, y_lim))

            pos[oi] = [nx, ny]
            yaw = math.atan2(float(vel[oi, 1]), float(vel[oi, 0]))
            data.mocap_pos[mid] = [nx, ny, 0.]
            data.mocap_quat[mid] = [math.cos(0.5 * yaw), 0., 0., math.sin(0.5 * yaw)]

    def sample_ball(
        self,
        data: mujoco.MjData,
        rng,
        *,
        env_idx: int,
        min_d: float = 0.35,
        max_d: float = 1.25,
        wall_prob: float = 0.
    ) -> tuple[float, float]:
        tx, ty = float(data.xpos[TRUNK_BODY, 0]), float(data.xpos[TRUNK_BODY, 1])
        obs_xy = self._obs[env_idx][0] if env_idx in self._obs else np.zeros((0, 2))
        want_wall = wall_prob > 0. and rng.random() < wall_prob

        for _ in range(48):
            if want_wall:
                u = rng.random()
                sx = float(rng.choice([-1., 1.]))
                sy = float(rng.choice([-1., 1.]))
                if u < 0.45:
                    bx = float(rng.uniform(-(PITCH_HALF_X - 0.16), PITCH_HALF_X - 0.16))
                    by = sy * (PITCH_HALF_Y - float(rng.uniform(0.045, 0.095)))
                elif u < 0.78:
                    bx = sx * (PITCH_HALF_X - float(rng.uniform(0.045, 0.095)))
                    by = sy * float(rng.uniform(0.30, PITCH_HALF_Y - 0.14))
                else:
                    bx = sx * (PITCH_HALF_X - float(rng.uniform(0.11, 0.18)))
                    by = sy * (PITCH_HALF_Y - float(rng.uniform(0.11, 0.18)))
            else:
                bx = float(rng.uniform(-(PITCH_HALF_X - 0.12), PITCH_HALF_X - 0.12))
                by = float(rng.uniform(-(PITCH_HALF_Y - 0.12), PITCH_HALF_Y - 0.12))

            dist_duck = math.hypot(bx - tx, by - ty)
            clear_opps = len(obs_xy) == 0 or min(math.hypot(bx - float(ox), by - float(oy)) for ox, oy in obs_xy) >= 0.19
            if min_d <= dist_duck <= max_d and clear_opps:
                return bx, by

        return float(np.clip(-0.5 * tx, -0.65, 0.65)), float(np.clip(-0.5 * ty, -0.45, 0.45))

    def query(self, model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
        handles = self.handles(model)
        wall_hit = duck_hit = 0.

        for ci in range(data.ncon):
            g1, g2 = int(data.contact[ci].geom1), int(data.contact[ci].geom2)
            b1, b2 = int(model.geom_bodyid[g1]), int(model.geom_bodyid[g2])
            if (b1 in handles.ego_b) == (b2 in handles.ego_b):
                continue
            other = g2 if b1 in handles.ego_b else g1
            duck_hit = max(duck_hit, float(other in handles.duck_g))
            wall_hit = max(wall_hit, float(other in handles.wall_g))

        tx, ty = float(data.xpos[TRUNK_BODY, 0]), float(data.xpos[TRUNK_BODY, 1])
        yaw = yaw_from_quat(data.qpos[3:7])
        wall_clear = min(PITCH_HALF_X - abs(tx), PITCH_HALF_Y - abs(ty))

        min_dist = 2.
        near_rel = np.array([2., 0.], dtype = np.float32)
        obs_pts = [(float(data.mocap_pos[m, 0]), float(data.mocap_pos[m, 1])) for m in handles.mocap]
        obs_pts += [
            (float(data.xpos[b, 0]), float(data.xpos[b, 1]))
            for b, _, _ in handles.ragdolls
            if abs(data.xpos[b, 0]) < 5. and abs(data.xpos[b, 1]) < 5.
        ]

        for ox, oy in obs_pts:
            dist = math.hypot(ox - tx, oy - ty)
            if dist < min_dist:
                min_dist = dist
                near_rel = rotate_heading(np.array([ox - tx, oy - ty, 0.]), yaw)[:2]

        return np.array([wall_hit, duck_hit, wall_clear, min_dist, float(near_rel[0]), float(near_rel[1])], dtype = np.float32)

    @staticmethod
    def penalty(
        court: Tensor,
        *,
        w_duck: float = 3.6,
        w_wall: float = 2.6,
        w_dprox: float = 1.5,
        w_wprox: float = 0.85,
        wall_gate: Tensor | float = 1.
    ) -> Tensor:
        return (
            -w_duck * court[..., 1].clamp(0., 1.)
            - w_wall * wall_gate * court[..., 0].clamp(0., 1.)
            - w_dprox * F.relu(0.21 - court[..., 3]) / 0.21
            - w_wprox * wall_gate * F.relu(0.14 - court[..., 2]) / 0.14
        )

# shared base class for stereo court skills

class CourtTask(Task):
    """Base task for 2-eye stereovision walled-court MicroDuck soccer skills."""

    contact_bodies = TWO_FEET
    extra_contact_names = ('wall_hit', 'duck_hit')
    contact_bin_width = 5
    use_vision = False
    use_stereo_vision = True
    include_ball = True
    horizon = 200
    eval_horizon = 200
    entry_upright_min = 0.80
    imag_horizon = 16
    actor_lr = 2.2e-4
    init_noise = 0.14
    push_scale = 0.85
    adv_push_prob = 0.55
    ball_perturb_scale = 0.
    patrol_speed = 0.10

    def __init__(
        self,
        *,
        push_scale: float | None = None,
        adv_push_prob: float | None = None,
        ball_perturb_scale: float | None = None,
        patrol_speed: float | None = None
    ):
        self._ids: SimpleNamespace | None = None
        self._court = CourtManager(patrol_speed = default(patrol_speed, self.patrol_speed))
        self._push = RandomPush(
            scale = default(push_scale, self.push_scale),
            adv_prob = default(adv_push_prob, self.adv_push_prob)
        )
        self._ball_perturb = ContestedBallPerturb(scale = default(ball_perturb_scale, self.ball_perturb_scale))
        self._env_state: dict[int, dict] = {}
        self._data_to_env: dict[int, int] = {}
        self._eval_stats: dict[int, dict] = {}

    def on_progress(self, frac: float):
        self._push.on_progress(frac)
        self._ball_perturb.on_progress(frac)

    def build_spec(self, spec: mujoco.MjSpec):
        add_soccer_court(spec, num_opponents = NUM_COURT_OPPONENTS, include_ball = self.include_ball)

    def ball_ids(self, model: mujoco.MjModel) -> SimpleNamespace:
        if not exists(self._ids):
            self._ids = resolve_soccer_ball_ids(model)
        return self._ids

    def step_sim(self, model, data, sim_step: int, rng, *, env_idx: int = 0, eval_mode: bool = False):
        self._court.step_opponents(model, data, env_idx = env_idx)
        self._push.step(data, sim_step, rng, env_idx = env_idx, eval_mode = eval_mode, model = model)
        if self.include_ball and self._ball_perturb.scale > 0.:
            self._ball_perturb.step(data, self.ball_ids(model), sim_step, rng, env_idx = env_idx, eval_mode = eval_mode)

    def extract_extra_contacts(self, model, data) -> np.ndarray:
        court = self._court.query(model, data)
        if self.include_ball and 'foot_ball' in self.extra_contact_names:
            return np.array([foot_ball_contact(self.ball_ids(model), data), court[0], court[1]], dtype = np.float32)
        return np.array([court[0], court[1]], dtype = np.float32)

    def is_hit(self, model, data) -> bool:
        return self.include_ball and foot_ball_contact(self.ball_ids(model), data) > 0.5

    def terminate(self, s: Tensor, references = None) -> Tensor:
        return fall_prob(s, min_up = 0.50, min_h = 0.068)

    @staticmethod
    def court_stab(
        c,
        s: Tensor,
        *,
        w_stand: float = 1.6,
        w_up: float = 7.5,
        w_h: float = 50.,
        w_fall: float = 17.,
        w_vz: float = 1.,
        w_ang: float = 0.12
    ) -> tuple[Tensor, Tensor]:
        stand = torch.sigmoid((c.upright - 0.80) * 16.) * torch.sigmoid((c.trunk_h - 0.095) * 65.)
        fall = fall_prob(s, min_up = 0.55, min_h = 0.070)
        ang_xy = c.ang[..., :2]
        ang_xy_sq = einsum(ang_xy, ang_xy, '... d, ... d -> ...')
        leg_pen = reduce((c.leg_q / (1.8 * c.leg_stds)).square(), '... d -> ...', 'mean')
        head_pen = reduce((c.head_q / 0.35).square(), '... d -> ...', 'mean')

        r_stab = (
            w_stand * stand
            - w_up * (1. - c.upright).square()
            - w_h * F.relu(0.102 - c.trunk_h).square()
            - w_fall * fall
            - w_vz * c.vz.square()
            - w_ang * ang_xy_sq
            - 0.25 * leg_pen
            - 0.45 * head_pen
        )
        return stand, r_stab

    def track_court_eval(self, data, court: np.ndarray) -> int | None:
        env_idx = self._data_to_env.get(id(data))
        if exists(env_idx) and env_idx in self._eval_stats:
            self._eval_stats[env_idx]['wall_hits'] += int(court[0] > 0.5)
            self._eval_stats[env_idx]['duck_hits'] += int(court[1] > 0.5)
        return env_idx

    @staticmethod
    def tile_color(alive: bool, good: bool) -> tuple[int, int, int]:
        return (110, 240, 165) if (alive and good) else ((255, 215, 95) if alive else (255, 110, 100))

    def court_eval_base(self, episodes: list[dict]) -> tuple[float, float, float, float, float]:
        surv = float(np.mean([ep['steps'] / self.resolved_eval_horizon for ep in episodes]))
        mean_up = float(np.mean([ep['mean_up'] for ep in episodes]))
        duck_hits = float(np.mean([self._eval_stats.get(i, {}).get('duck_hits', 0) for i in range(len(episodes))]))
        wall_hits = float(np.mean([self._eval_stats.get(i, {}).get('wall_hits', 0) for i in range(len(episodes))]))
        decay = math.exp(-(0.08 * duck_hits + 0.05 * wall_hits))
        return surv, mean_up, duck_hits, wall_hits, decay
