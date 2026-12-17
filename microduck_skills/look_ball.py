from __future__ import annotations

import math
from types import SimpleNamespace

from einops import einsum, rearrange, reduce
import mujoco
import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F

from microduck_skills.court import (
    PITCH_HALF_X,
    PITCH_HALF_Y,
    RandomPush,
    add_soccer_court,
    place_soccer_ball,
    resolve_soccer_ball_ids,
    wrap_angle
)
from train_microduck_skill import (
    HEAD_LOOK_ACTION_SCALE,
    NUM_JOINTS,
    STEP_DT,
    TRUNK_BODY,
    TWO_FEET,
    Task,
    ep_mean,
    exists,
    fall_prob,
    reset_standing,
    rotate_heading,
    smooth_penalty,
    yaw_from_quat
)

# constants

HEAD_GIMBAL_IDX = slice(5, 8)                                     # neck_pitch, head_pitch, head_yaw
HEAD_QPOS_IDX = slice(12, 15)                                     # matching qpos slice
HEAD_YAW_QPOS_IDX = 14
BODY_SMOOTH_IDX = (0, 1, 2, 3, 4, 8, 9, 10, 11, 12, 13)           # legs + head_roll; head aiming moves freely

HEAD_RATE_SCALE = np.array([0.85, 1.6, 4.0], dtype = np.float64)  # rad/s max gimbal slew
HEAD_CTRL_LO = np.array([-0.10, -0.35, -2.70], dtype = np.float64)
HEAD_CTRL_HI = np.array([ 0.75,  1.05,  2.70], dtype = np.float64)

# helpers

def stereo_gaze_angles(
    data: mujoco.MjData,
    cam_ids: np.ndarray,
    ball_pos: np.ndarray
) -> tuple[float, float, float, float]:
    cam_pos = reduce(data.cam_xpos[cam_ids], 'e i -> i', 'mean')
    cam_mats = rearrange(data.cam_xmat[cam_ids], 'e (i j) -> e i j', i = 3, j = 3)
    cam_axes = reduce(cam_mats, 'e i j -> i j', 'mean')
    cam_axes = cam_axes / np.clip(np.linalg.norm(cam_axes, axis = 0, keepdims = True), 1e-6, None)

    rel_ball = ball_pos - cam_pos
    ray = rel_ball / max(1e-6, float(np.linalg.norm(rel_ball)))

    right_c, up_c, back_c = einsum(ray, cam_axes, 'i, i j -> j')
    fwd_c = float(-back_c)

    az_err = math.atan2(float(-right_c), fwd_c)
    el_err = math.atan2(float(up_c), math.hypot(fwd_c, float(right_c)))
    gaze_err = math.acos(float(np.clip(fwd_c, -1., 1.)))

    return az_err, el_err, gaze_err, fwd_c

# task

class LookBallTask(Task):
    """Emergent stereo head-search and ball gaze-lock while keeping body and feet still."""

    name = 'look_ball'
    dim_task_state = 11
    contact_bodies = TWO_FEET
    use_stereo_vision = True
    stereo_render_every = 3
    action_scale = HEAD_LOOK_ACTION_SCALE

    gru_dim = 128
    ppo_ent_coef = 0.0025
    ppo_init_lstd = (-2.05,) * 5 + (-1.50, -1.35, -0.65, -2.05) + (-2.05,) * 5
    ppo_max_lstd = (-1.80,) * 5 + (-1.25, -1.10, -0.45, -1.80) + (-1.80,) * 5
    ppo_ar_rho = (0.,) * 5 + (0.80, 0.80, 0.94, 0.) + (0.,) * 5

    horizon = 180
    eval_horizon = 220
    imag_horizon = 14
    entry_upright_min = 0.85
    cmd_mask = (0., 0., 0., 0.)
    actor_lr = 3.0e-4
    init_noise = 0.18

    FOV_HALF_AZ = math.radians(52.)
    FOV_HALF_EL = math.radians(42.)
    LOCK_ERR_RAD = math.radians(14.)
    LOCK_HOLD_STEPS = 10

    render_grid = (
        (0, 'OUT-LEFT (+85°)'),
        (1, 'OUT-RIGHT (-90°)'),
        (2, 'OVER-SHLDR (+135°)'),
        (3, 'RELOC (+80°->-110°)')
    )

    # (dist, deg, has_reloc, reloc_dist, reloc_deg)

    EVAL_SETUPS = (
        (0.50,   85., False, 0.50,    0.),
        (0.50,  -90., False, 0.50,    0.),
        (0.48,  135., False, 0.48,    0.),
        (0.48,   80., True,  0.50, -110.),
        (0.30,  -75., False, 0.30,    0.),
        (0.55,  115., False, 0.55,    0.),
        (0.48, -135., False, 0.48,    0.),
        (0.48,  -85., True,  0.50,  115.)
    )

    def __init__(self, *, push_scale: float = 0.22):
        self._ball_ids_cache: SimpleNamespace | None = None
        self._cam_ids_cache: np.ndarray | None = None
        self._push = RandomPush(scale = push_scale)
        self._progress = 0.
        self._env_state: dict[int, dict] = {}
        self._eval_stats: dict[int, dict] = {}

    def skill_spec(self):
        spec = super().skill_spec()
        spec.metadata['head_delta_idx'] = [5, 6, 7]
        spec.metadata['head_rate_scale'] = HEAD_RATE_SCALE.tolist()
        return spec

    def apply_action(self, data, low_act, handle, action_scale, *, env_idx: int = 0):
        ctrl = np.clip(handle.home_ctrl + action_scale * low_act, handle.jnt_lo, handle.jnt_hi)
        state = self._env_state.get(id(data))

        if exists(state) and 'head_ctrl' in state:
            lo = np.maximum(handle.jnt_lo[HEAD_GIMBAL_IDX], HEAD_CTRL_LO)
            hi = np.minimum(handle.jnt_hi[HEAD_GIMBAL_IDX], HEAD_CTRL_HI)
            delta = STEP_DT * HEAD_RATE_SCALE * low_act[HEAD_GIMBAL_IDX]
            state['head_ctrl'] = np.clip(state['head_ctrl'] + delta, lo, hi)
            ctrl[HEAD_GIMBAL_IDX] = state['head_ctrl']

        data.ctrl[:NUM_JOINTS] = ctrl

    def on_progress(self, frac: float):
        self._progress = float(np.clip(frac, 0., 1.))
        self._push.on_progress(frac)

    def build_spec(self, spec: mujoco.MjSpec):
        add_soccer_court(spec, num_opponents = 0, include_ball = True)

    def _ball_ids(self, model: mujoco.MjModel) -> SimpleNamespace:
        if not exists(self._ball_ids_cache):
            self._ball_ids_cache = resolve_soccer_ball_ids(model)
        return self._ball_ids_cache

    def _cam_ids(self, model: mujoco.MjModel) -> np.ndarray:
        if not exists(self._cam_ids_cache):
            names = ('stereo_eye_0', 'stereo_eye_1')
            self._cam_ids_cache = np.array(
                [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name) for name in names],
                dtype = np.int64
            )
        return self._cam_ids_cache

    def _spawn_ball(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        origin_xy: tuple[float, float],
        yaw0: float,
        dist: float,
        rel_ang: float,
        vel_xy: tuple[float, float] = (0., 0.)
    ):
        tx, ty = origin_xy
        ang = yaw0 + rel_ang
        bx = float(np.clip(tx + dist * math.cos(ang), -(PITCH_HALF_X - 0.08), PITCH_HALF_X - 0.08))
        by = float(np.clip(ty + dist * math.sin(ang), -(PITCH_HALF_Y - 0.08), PITCH_HALF_Y - 0.08))
        place_soccer_ball(model, data, self._ball_ids(model), bx, by, vel_xy)

    def _sample_ball_polar(self, rng: np.random.Generator) -> tuple[float, float]:
        dist = float(rng.uniform(0.28, 0.62))
        deg = float(rng.uniform(20., 52.)) if rng.random() < 0.15 else float(rng.uniform(54., 146.))
        ang = float(rng.choice([-1., 1.])) * math.radians(deg)
        return dist, ang

    def _sample_reset_setup(self, rng: np.random.Generator, env_idx: int, eval_mode: bool):
        if eval_mode:
            dist0, deg0, reloc_pending, r_dist, r_deg = self.EVAL_SETUPS[env_idx % len(self.EVAL_SETUPS)]
            return (0., 0.), dist0, math.radians(deg0), reloc_pending, 25, (r_dist, math.radians(r_deg))

        origin_xy = (float(rng.uniform(-0.18, 0.18)), float(rng.uniform(-0.14, 0.14)))
        dist0, ang0 = self._sample_ball_polar(rng)
        reloc_pending = rng.random() < 0.45

        if reloc_pending:
            reloc_hold = int(rng.integers(18, 35))
            r_dist, r_ang = self._sample_ball_polar(rng)
            r_ang = -r_ang if r_ang * ang0 > 0. else r_ang
        else:
            reloc_hold, r_dist, r_ang = 0, 0.50, 0.

        return origin_xy, dist0, ang0, reloc_pending, reloc_hold, (r_dist, r_ang)

    def reset_env(self, model, data, rng, *, env_idx: int = 0, eval_mode: bool = False) -> np.ndarray:
        reset_standing(
            model, data, rng,
            eval_mode = eval_mode,
            tilt_noise = 0.06, joint_noise = 0.05, vel_noise = 0.04, ang_noise = 0.25, dz_noise = 0.004
        )

        origin_xy, dist0, ang0, reloc_pending, reloc_hold, reloc_polar = self._sample_reset_setup(rng, env_idx, eval_mode)

        data.qpos[0], data.qpos[1] = origin_xy
        data.ctrl[HEAD_GIMBAL_IDX] = data.qpos[HEAD_QPOS_IDX]
        mujoco.mj_forward(model, data)

        yaw0 = yaw_from_quat(data.qpos[3:7])

        ball_vel = (0., 0.)
        if not eval_mode and self._progress >= 0.30 and rng.random() < 0.15:
            speed = float(rng.uniform(0.05, 0.14))
            tangent = yaw0 + ang0 + float(rng.choice([-1., 1.])) * (0.5 * math.pi)
            ball_vel = (speed * math.cos(tangent), speed * math.sin(tangent))

        self._spawn_ball(model, data, origin_xy, yaw0, dist0, ang0, ball_vel)
        self._push.reset(data, rng, env_idx = env_idx, eval_mode = eval_mode)

        if eval_mode and env_idx == 0:
            self._eval_stats.clear()
            self._env_state = {k: v for k, v in self._env_state.items() if not v['eval_mode']}

        self._env_state[id(data)] = dict(
            env_idx = env_idx,
            eval_mode = eval_mode,
            xy0 = np.array(origin_xy, dtype = np.float64),
            yaw0 = yaw0,
            reloc_pending = reloc_pending,
            reloc_hold = reloc_hold,
            reloc_polar = reloc_polar,
            head_ctrl = data.qpos[HEAD_QPOS_IDX].copy(),
            last_t = -1.,
            spawn_step = 0,
            step_count = 0,
            lock_streak = 0,
            locked_steps = 0,
            target_locked = False
        )

        if eval_mode:
            self._eval_stats[env_idx] = dict(
                targets = 1 + int(reloc_pending),
                locks = 0,
                lock_times = [],
                err_sum = 0.,
                steps = 0,
                gaze_deg = 90.,
                head_yaw_deg = 0.,
                body_yaw_deg = 0.,
                max_body_yaw_deg = 0.,
                in_fov = False
            )

        return np.zeros(4, dtype = np.float32)

    def step_sim(self, model, data, sim_step: int, rng, *, env_idx: int = 0, eval_mode: bool = False):
        if not eval_mode:
            self._push.step(data, sim_step, rng, env_idx = env_idx, eval_mode = False, mult = 0.7)

        state = self._env_state.get(id(data))
        if not exists(state):
            return

        state['step_count'] = sim_step + 1

        # relocate only after the duck has actively locked onto the current ball

        max_step = (self.resolved_eval_horizon if eval_mode else self.horizon) - 35
        ready_to_reloc = (
            state['reloc_pending']
            and state['target_locked']
            and state['locked_steps'] >= state['reloc_hold']
            and sim_step < max_step
        )

        if ready_to_reloc:
            origin_xy = (float(state['xy0'][0]), float(state['xy0'][1]))
            self._spawn_ball(model, data, origin_xy, state['yaw0'], *state['reloc_polar'])
            state.update(reloc_pending = False, spawn_step = sim_step + 1, lock_streak = 0, locked_steps = 0, target_locked = False)

    def _record_step(self, state: dict, gaze_err: float, head_yaw: float, trunk_yaw_err: float, in_fov: bool):
        newly_locked = False

        if in_fov and gaze_err < self.LOCK_ERR_RAD:
            state['lock_streak'] += 1
            if not state['target_locked'] and state['lock_streak'] >= self.LOCK_HOLD_STEPS:
                state['target_locked'] = True
                newly_locked = True
        else:
            state['lock_streak'] = 0

        if state['target_locked']:
            state['locked_steps'] += 1

        env_idx = state['env_idx']
        if not (state['eval_mode'] and env_idx in self._eval_stats):
            return

        eval_stat = self._eval_stats[env_idx]
        eval_stat['steps'] += 1
        eval_stat['err_sum'] += gaze_err
        eval_stat['gaze_deg'] = math.degrees(gaze_err)
        eval_stat['head_yaw_deg'] = math.degrees(head_yaw)
        eval_stat['body_yaw_deg'] = math.degrees(trunk_yaw_err)
        eval_stat['max_body_yaw_deg'] = max(eval_stat['max_body_yaw_deg'], abs(eval_stat['body_yaw_deg']))
        eval_stat['in_fov'] = in_fov

        if newly_locked:
            eval_stat['locks'] += 1
            elapsed = max(0, state['step_count'] - state['spawn_step'] - self.LOCK_HOLD_STEPS + 1)
            eval_stat['lock_times'].append(elapsed * STEP_DT)

    def extract_task_state(self, model, data) -> np.ndarray:
        state = self._env_state.get(id(data))
        if not exists(state):
            return np.zeros(self.dim_task_state, dtype = np.float32)

        trunk_pos = data.xpos[TRUNK_BODY]
        yaw = yaw_from_quat(data.qpos[3:7])
        drift = rotate_heading(trunk_pos[:2] - state['xy0'], state['yaw0'])
        trunk_yaw_err = wrap_angle(yaw - state['yaw0'])

        ball_ids = self._ball_ids(model)
        ball_pos = data.qpos[ball_ids.qpos_adr : ball_ids.qpos_adr + 3]

        az_err, el_err, gaze_err, fwd_c = stereo_gaze_angles(data, self._cam_ids(model), ball_pos)
        in_fov = fwd_c > 0. and abs(az_err) < self.FOV_HALF_AZ and abs(el_err) < self.FOV_HALF_EL

        rel_ball = rotate_heading(ball_pos - trunk_pos, yaw)
        ball_dist = math.hypot(float(rel_ball[0]), float(rel_ball[1]))
        ball_bearing = math.atan2(float(rel_ball[1]), float(rel_ball[0]))
        ball_bearing0 = wrap_angle(
            math.atan2(float(ball_pos[1] - state['xy0'][1]), float(ball_pos[0] - state['xy0'][0])) - state['yaw0']
        )
        head_yaw = float(data.qpos[HEAD_YAW_QPOS_IDX])

        if data.time > state['last_t'] + 1e-9:
            state['last_t'] = float(data.time)
            if state['step_count'] > 0:
                self._record_step(state, gaze_err, head_yaw, trunk_yaw_err, in_fov)

        return np.array([
            drift[0], drift[1], trunk_yaw_err,
            az_err, el_err, gaze_err, fwd_c, float(in_fov),
            ball_bearing0 - head_yaw, ball_bearing, ball_dist
        ], dtype = np.float32)

    def terminate(self, s: Tensor, references = None) -> Tensor:
        return fall_prob(s, min_up = 0.55, min_h = 0.072)

    def reward(self, c, s, *, actions = None, past_actions = None, **_) -> Tensor:
        ts = c.ts
        drift_xy, trunk_yaw_err, gaze_err = ts[..., :2], ts[..., 2], ts[..., 5]
        in_fov = ts[..., 7].clamp(0., 1.)

        stand = torch.sigmoid((c.upright - 0.85) * 18.) * torch.sigmoid((c.trunk_h - 0.094) * 80.)
        fall = fall_prob(s, min_up = 0.55, min_h = 0.072)

        dq_head_sq = reduce(c.dq[..., 5:9].square(), '... d -> ...', 'mean')
        gaze_sq = gaze_err.square()

        # 1. look at the ball: pure 3d stereo gaze lock (zero dense shaping, zero scripted search)

        r_look = in_fov * (
            12.
            + 18. * torch.exp(-gaze_sq / 0.06)
            + 8. * torch.exp(-gaze_sq / 0.015) * torch.exp(-dq_head_sq / 0.35)
        )

        # 2. keep body and feet still (head aiming joints 5, 6, 7 unpenalized)

        drift_sq = einsum(drift_xy, drift_xy, '... d, ... d -> ...')
        ang_xy = c.ang[..., :2]
        ang_xy_sq = einsum(ang_xy, ang_xy, '... d, ... d -> ...')
        ang_z_sq = c.ang[..., 2].square()

        foot_vxy = rearrange(c.foot_vxy, '... (f xy) -> ... f xy', f = 2)
        foot_spd_sq = einsum(foot_vxy, foot_vxy, '... f xy, ... f xy -> ...')
        foot_lift_sq = reduce(F.relu(c.foot_z - 0.006).square(), '... f -> ...', 'sum')
        foot_tilt_sq = reduce((1. - c.foot_flat).square(), '... f -> ...', 'sum')

        still = stand * torch.exp(-trunk_yaw_err.square() / 0.03) * torch.exp(-drift_sq / 0.002)

        body_dq = c.dq[..., BODY_SMOOTH_IDX]
        body_act = actions[..., BODY_SMOOTH_IDX] if exists(actions) else None
        body_past = past_actions[..., BODY_SMOOTH_IDX] if exists(past_actions) else None

        r_still = (
            -120. * drift_sq
            - 25. * trunk_yaw_err.square()
            - 30. * foot_lift_sq
            - 4. * foot_spd_sq
            - 5. * (c.vxy_sq + c.vz.square())
            - 1.8 * ang_z_sq
            - 4. * c.head_q[..., 3].square()
            + smooth_penalty(body_dq, body_act, body_past, w_dq = 0.01, w_da = 0.8, w_d2a = 0.4, w_act = 0.004)
        )

        # 3. stay balanced and upright

        r_balance = (
            2. * stand
            - 25. * (1. - c.upright)
            - 60. * F.relu(0.105 - c.trunk_h).square()
            - 12. * foot_tilt_sq
            - 4.8 * ang_xy_sq
            - 80. * fall
        )

        return (still * r_look + r_still + r_balance) * 0.20

    def format_tile(self, env_idx: int, label: str, data, stats: dict):
        eval_stat = self._eval_stats.get(
            env_idx,
            dict(gaze_deg = 90., head_yaw_deg = 0., body_yaw_deg = 0., locks = 0, targets = 1, in_fov = False)
        )
        locked = eval_stat['in_fov'] and eval_stat['gaze_deg'] < math.degrees(self.LOCK_ERR_RAD)
        alive = bool(stats['alive'][env_idx])
        color = (110, 240, 165) if (alive and locked) else ((255, 215, 95) if alive else (255, 110, 100))
        text = (
            f'{label} [g={eval_stat["gaze_deg"]:.0f}° hy={eval_stat["head_yaw_deg"]:+.0f}° '
            f'by={eval_stat["body_yaw_deg"]:+.0f}° {eval_stat["locks"]}/{eval_stat["targets"]}]'
        )
        return text, color

    def is_converged(self, metrics: dict) -> bool:
        return (
            float(metrics.get('lock_rate', 0.)) >= 0.90
            and float(metrics.get('mean_gaze_err_deg', 999.)) <= 24.
            and float(metrics.get('max_body_yaw_deg', 999.)) <= 10.
            and float(metrics.get('max_xy_drift_cm', 999.)) <= 5.
            and float(metrics.get('surv_frac', 0.)) >= 0.98
            and float(metrics.get('mean_upright', 0.)) >= 0.98
        )

    def make_eval_metrics(self, episodes: list[dict], _ = None) -> dict:
        stats = [self._eval_stats.get(i, {}) for i in range(len(episodes))]
        surv_frac = float(np.mean([ep['steps'] / self.resolved_eval_horizon for ep in episodes]))
        mean_upright = float(np.mean([ep['mean_up'] for ep in episodes]))
        max_xy_cm = ep_mean(episodes, 'max_xy_drift') * 100.

        lock_rate = sum(s.get('locks', 0) for s in stats) / max(1, sum(s.get('targets', 1) for s in stats))
        mean_err_deg = math.degrees(sum(s.get('err_sum', 0.) for s in stats) / max(1, sum(s.get('steps', 0) for s in stats)))
        lock_times = [t for s in stats for t in s.get('lock_times', [])]
        time_to_lock = float(np.mean(lock_times)) if lock_times else float(self.resolved_eval_horizon * STEP_DT)
        max_body_yaw = float(np.mean([s.get('max_body_yaw_deg', 0.) for s in stats]))

        primary_score = (
            (lock_rate + 0.65 * max(0., 1. - mean_err_deg / 65.))
            * surv_frac
            * mean_upright
            * math.exp(-max_body_yaw / 20.)
            * math.exp(-max_xy_cm / 12.)
        )

        return dict(
            lock_rate = round(lock_rate, 3),
            mean_gaze_err_deg = round(mean_err_deg, 1),
            time_to_lock_s = round(time_to_lock, 2),
            max_body_yaw_deg = round(max_body_yaw, 1),
            max_xy_drift_cm = round(max_xy_cm, 1),
            surv_frac = round(surv_frac, 3),
            mean_upright = round(mean_upright, 3),
            primary_score = round(primary_score, 3)
        )
