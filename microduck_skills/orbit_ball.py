from __future__ import annotations

import math

from einops import reduce
import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F

from microduck_skills.court import (
    DIM_COURT_STATE,
    PITCH_HALF_X,
    PITCH_HALF_Y,
    CourtManager,
    CourtTask,
    place_soccer_ball,
    wrap_angle
)
from train_microduck_skill import (
    STEP_DT,
    TRUNK_BODY,
    alternating_stride,
    default,
    exists,
    reset_standing,
    rotate_heading,
    smooth_penalty,
    yaw_from_quat
)

# constants

ORBIT_POS_SCALE = 0.80
ORBIT_RADIUS = 0.28

# task

class CourtOrbitBallTask(CourtTask):
    name = 'orbit_ball'
    dim_task_state = 7 + DIM_COURT_STATE
    cmd_mask = (1., 1., 1., 0.)
    push_scale = 0.65

    render_grid = (
        (0, 'ORBIT CCW'),
        (1, 'ORBIT CW'),
        (2, 'CCW -> CW'),
        (3, 'CW -> CCW')
    )

    EVAL_SETUPS = (
        ((-0.20,  0.00,  0.00), 0.28,  0.00,  1.,  -1),
        ((-0.20,  0.00,  0.00), 0.28,  0.00, -1.,  -1),
        ((-0.15, -0.05,  0.10), 0.32,  0.08,  1., 100),
        ((-0.15,  0.05, -0.10), 0.32, -0.08, -1., 100)
    )

    def _compute_cmd(self, model, data, state: dict, rng, *, eval_mode: bool) -> np.ndarray:
        ids = self.ball_ids(model)
        ball_pos = data.qpos[ids.qpos_adr : ids.qpos_adr + 3]
        rel = rotate_heading(ball_pos - data.xpos[TRUNK_BODY], yaw_from_quat(data.qpos[3:7]))
        bx, by = float(rel[0]), float(rel[1])

        if not eval_mode:
            bx += float(rng.normal(0., 0.03))
            by += float(rng.normal(0., 0.03))

        return np.array([
            float(np.clip(bx / ORBIT_POS_SCALE, -1., 1.)),
            float(np.clip(by / ORBIT_POS_SCALE, -1., 1.)),
            float(state['dir']),
            0.
        ], dtype = np.float32)

    def reset_env(self, model, data, rng, *, env_idx: int = 0, eval_mode: bool = False) -> np.ndarray:
        reset_standing(
            model, data, rng,
            eval_mode = eval_mode,
            tilt_noise = 0.16, joint_noise = 0.13, vel_noise = 0.14, ang_noise = 0.85, dz_noise = 0.008
        )
        ids = self.ball_ids(model)

        if eval_mode:
            fixed, dist, lat, orbit_dir, flip = self.EVAL_SETUPS[env_idx % len(self.EVAL_SETUPS)]
            self._court.place_duck(model, data, rng, eval_mode = True, env_idx = env_idx, fixed = fixed)
            rel_ang = math.atan2(lat, dist)
        else:
            xy_lim = (0.48, 0.32) if rng.random() < 0.25 else (0.34, 0.22)
            self._court.place_duck(model, data, rng, eval_mode = False, env_idx = env_idx, xy_lim = xy_lim)
            dist = float(rng.uniform(0.22, 0.44))
            rel_ang = float(rng.uniform(-math.radians(50.), math.radians(50.)))
            orbit_dir = float(rng.choice([-1., 1.]))
            flip = int(rng.integers(85, 130)) if rng.random() < 0.45 else -1

        tx, ty = float(data.xpos[TRUNK_BODY, 0]), float(data.xpos[TRUNK_BODY, 1])
        yaw0 = yaw_from_quat(data.qpos[3:7])
        bx = float(np.clip(tx + dist * math.cos(yaw0 + rel_ang), -(PITCH_HALF_X - 0.18), PITCH_HALF_X - 0.18))
        by = float(np.clip(ty + dist * math.sin(yaw0 + rel_ang), -(PITCH_HALF_Y - 0.18), PITCH_HALF_Y - 0.18))
        place_soccer_ball(model, data, ids, bx, by)

        self._court.reset_opponents(
            model, data, rng,
            env_idx = env_idx, eval_mode = eval_mode, avoid_xy = ((bx, by),), min_clear = 0.34
        )
        self._push.reset(data, rng, env_idx = env_idx, eval_mode = eval_mode)

        bxy = data.qpos[ids.qpos_adr : ids.qpos_adr + 2].copy()
        dxy = data.xpos[TRUNK_BODY, :2] - bxy
        state = dict(dir = orbit_dir, flip = flip, prev_phi = math.atan2(float(dxy[1]), float(dxy[0])), bxy0 = bxy)
        self._env_state[env_idx] = state
        self._data_to_env[id(data)] = env_idx

        if eval_mode:
            self._eval_stats[env_idx] = dict(orbit_rad = 0., err_sum = 0., steps = 0, wall_hits = 0, duck_hits = 0)

        return self._compute_cmd(model, data, state, rng, eval_mode = eval_mode)

    def step_sim(self, model, data, sim_step: int, rng, *, env_idx: int = 0, eval_mode: bool = False):
        super().step_sim(model, data, sim_step, rng, env_idx = env_idx, eval_mode = eval_mode)
        state = self._env_state.get(env_idx)
        if exists(state) and state['flip'] == sim_step:
            state['dir'] = -state['dir']

    def update_cmd(self, model, data, cmd, sim_step, rng, *, env_idx: int = 0, eval_mode: bool = False) -> np.ndarray:
        state = self._env_state.get(env_idx)
        return self._compute_cmd(model, data, state, rng, eval_mode = eval_mode) if exists(state) else cmd

    def extract_task_state(self, model, data) -> np.ndarray:
        court = self._court.query(model, data)
        env_idx = self.track_court_eval(data, court)
        state = self._env_state.get(default(env_idx, 0))
        ids = self.ball_ids(model)

        yaw = yaw_from_quat(data.qpos[3:7])
        bpos = data.qpos[ids.qpos_adr : ids.qpos_adr + 3]
        tpos = data.xpos[TRUNK_BODY]
        rel = rotate_heading(bpos - tpos, yaw)
        bx, by = float(rel[0]), float(rel[1])

        dist = math.hypot(bx, by)
        bearing = math.atan2(by, bx)
        phi = math.atan2(float(tpos[1] - bpos[1]), float(tpos[0] - bpos[0]))

        dphi = wrap_angle(phi - state['prev_phi']) if exists(state) else 0.
        ball_disp = float(np.linalg.norm(bpos[:2] - state['bxy0'])) if exists(state) else 0.
        orbit_dir = float(state['dir']) if exists(state) else 1.

        if exists(state):
            state['prev_phi'] = phi
            if exists(env_idx) and env_idx in self._eval_stats:
                eval_stat = self._eval_stats[env_idx]
                eval_stat['orbit_rad'] += dphi * orbit_dir
                eval_stat['err_sum'] += abs(bearing)
                eval_stat['steps'] += 1

        feat = np.array([bx, by, dist, bearing, dphi / STEP_DT, ball_disp, orbit_dir], dtype = np.float32)
        return np.concatenate([feat, court])

    def reward(self, c, s, *, actions = None, past_actions = None, **_) -> Tensor:
        ts = c.ts
        ball_dist = ts[..., 2]
        bearing = ts[..., 3]
        omega = ts[..., 4]
        ball_disp = ts[..., 5]
        orbit_dir = ts[..., 6]
        court = ts[..., 7 : 7 + DIM_COURT_STATE]

        stand, r_stab = self.court_stab(c, s)
        r_orbit = (
            5.5 * torch.exp(-bearing.square() / 0.09)
            + 2. * torch.cos(bearing)
            + 4.5 * torch.exp(-(ball_dist - ORBIT_RADIUS).square() / 0.018)
            + 6.5 * torch.exp(-(omega - orbit_dir * 0.90).square() / 0.40)
            + 3. * torch.tanh((omega * orbit_dir) / 0.80)
            - 3. * F.relu(ball_disp - 0.08).clamp(max = 0.6)
        )

        clear, stride = alternating_stride(c.foot_z, clear_h = 0.020, w_sustained = 2.8, w_min = 1.8, w_sym = 1.5)
        foot_tilt_sq = reduce((1. - c.foot_flat).square(), '... f -> ...', 'sum')
        r_feet = stand * stride - 2.6 * foot_tilt_sq - 2.4 * clear[..., 0] * clear[..., 1]

        r_smooth = smooth_penalty(c.dq, actions, past_actions, w_dq = 0.015, w_da = 1.4, w_d2a = 0.7, w_act = 0.015)
        return (stand * r_orbit + CourtManager.penalty(court) + r_feet + r_stab + r_smooth) * 0.25

    def format_tile(self, env_idx: int, label: str, data, stats: dict):
        eval_stat = self._eval_stats.get(
            env_idx,
            dict(orbit_rad = 0., err_sum = 0., steps = 1, duck_hits = 0, wall_hits = 0)
        )
        orbit_deg = math.degrees(eval_stat['orbit_rad'])
        eye_deg = math.degrees(eval_stat['err_sum'] / max(1, eval_stat['steps']))
        text = f'{label} [orb={orbit_deg:+.0f}° eye={eye_deg:.0f}°]'
        return text, self.tile_color(bool(stats['alive'][env_idx]), eval_stat['duck_hits'] == 0)

    def make_eval_metrics(self, episodes: list[dict], _ = None) -> dict:
        surv, mean_up, duck_hits, wall_hits, decay = self.court_eval_base(episodes)
        stats = [self._eval_stats.get(i, {}) for i in range(len(episodes))]

        mean_orbit = float(np.mean([math.degrees(s.get('orbit_rad', 0.)) for s in stats]))
        mean_eye = float(np.mean([math.degrees(s.get('err_sum', 0.) / max(1, s.get('steps', 1))) for s in stats]))
        score = (max(0., mean_orbit / 120.) + 0.5 * max(0., 1. - mean_eye / 40.)) * surv * mean_up * decay

        return dict(
            mean_orbit_deg = round(mean_orbit, 1),
            mean_eye_err_deg = round(mean_eye, 1),
            duck_hit_steps = round(duck_hits, 1),
            wall_hit_steps = round(wall_hits, 1),
            surv_frac = round(surv, 3),
            mean_upright = round(mean_up, 3),
            primary_score = round(score, 3)
        )
