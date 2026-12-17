from __future__ import annotations

import math

from einops import reduce
import numpy as np
import torch
from torch import Tensor

from microduck_skills.court import (
    DIM_COURT_STATE,
    CourtManager,
    CourtTask,
    park_soccer_ball,
    place_soccer_ball,
    wrap_angle
)
from train_microduck_skill import (
    TRUNK_BODY,
    alternating_stride,
    default,
    ep_mean,
    exists,
    reset_standing,
    rotate_heading,
    smooth_penalty,
    xy_stay_reward,
    yaw_from_quat
)

# task

class CourtFaceBallTask(CourtTask):
    name = 'face_ball'
    dim_task_state = 6 + DIM_COURT_STATE
    horizon = 240
    eval_horizon = 240
    cmd_mask = (1., 1., 1., 0.)
    imag_horizon = 14

    render_grid = (
        (0, 'BEHIND 175°'),
        (1, 'LEFT +100°'),
        (2, 'RIGHT -110°'),
        (3, 'BLINK +155°')
    )

    EVAL_SCHED = (
        [(25, 'spawn', 0.62,  175.), (120, 'hide', 0., 0.), (145, 'spawn', 0.62,  -90.)],
        [(28, 'spawn', 0.62,  100.), (135, 'spawn', 0.62, -165.)],
        [(25, 'spawn', 0.62, -110.), (135, 'spawn', 0.62,  130.)],
        [(20, 'spawn', 0.60,   65.), ( 95, 'hide', 0., 0.), (125, 'spawn', 0.62,  155.)]
    )

    def _compute_cmd(self, model, data, state: dict, rng, *, eval_mode: bool) -> np.ndarray:
        if not state['present']:
            return np.zeros(4, dtype = np.float32)

        ids = self.ball_ids(model)
        ball_pos = data.qpos[ids.qpos_adr : ids.qpos_adr + 3]
        rel = rotate_heading(ball_pos - data.xpos[TRUNK_BODY], yaw_from_quat(data.qpos[3:7]))
        bearing = math.atan2(float(rel[1]), float(rel[0]))

        if not eval_mode:
            bearing = wrap_angle(bearing + float(rng.normal(0., 0.045)))

        return np.array([math.cos(bearing), math.sin(bearing), 1., 0.], dtype = np.float32)

    def _sample_train_events(self, rng) -> dict[int, tuple[str, float, float]]:
        events: dict[int, tuple[str, float, float]] = {}
        t = int(rng.integers(14, 42))

        while t < self.horizon - 20:
            u = rng.random()
            if u < 0.45:
                ang = float(rng.choice([-1., 1.]) * rng.uniform(math.radians(105.), math.pi))
            elif u < 0.82:
                ang = float(rng.choice([-1., 1.]) * rng.uniform(math.radians(35.), math.radians(105.)))
            else:
                ang = float(rng.uniform(-math.radians(35.), math.radians(35.)))

            events[t] = ('spawn', float(rng.uniform(0.36, 1.15)), ang)
            t_next = t + int(rng.integers(64, 100))
            if t_next >= self.horizon - 20:
                break

            if rng.random() < 0.45:
                events[t_next] = ('hide', 0., 0.)
                t = t_next + int(rng.integers(16, 32))
            else:
                t = t_next

        return events

    def reset_env(self, model, data, rng, *, env_idx: int = 0, eval_mode: bool = False) -> np.ndarray:
        reset_standing(
            model, data, rng,
            eval_mode = eval_mode,
            tilt_noise = 0.22, joint_noise = 0.16, vel_noise = 0.18, ang_noise = 1.25, dz_noise = 0.010
        )
        fixed = (0., 0., 0.) if (eval_mode and env_idx < 4) else None
        self._court.place_duck(model, data, rng, eval_mode = eval_mode, env_idx = env_idx, xy_lim = (0.50, 0.36), fixed = fixed)
        self._court.reset_opponents(model, data, rng, env_idx = env_idx, eval_mode = eval_mode, min_clear = 0.28)
        self._push.reset(data, rng, env_idx = env_idx, eval_mode = eval_mode)
        park_soccer_ball(model, data, self.ball_ids(model))

        if eval_mode:
            sched = self.EVAL_SCHED[env_idx % len(self.EVAL_SCHED)]
            events = {int(t): (act, dist, math.radians(deg)) for t, act, dist, deg in sched}
        else:
            events = self._sample_train_events(rng)

        self._env_state[env_idx] = dict(
            present = False,
            xy0 = data.xpos[TRUNK_BODY, :2].copy(),
            events = events,
            locked = False
        )
        self._data_to_env[id(data)] = env_idx

        if eval_mode:
            self._eval_stats[env_idx] = dict(
                targets = 0, locks = 0, active = 0, err_sum = 0., err_deg = 0.,
                present = False, wall_hits = 0, duck_hits = 0
            )

        return np.zeros(4, dtype = np.float32)

    def step_sim(self, model, data, sim_step: int, rng, *, env_idx: int = 0, eval_mode: bool = False):
        super().step_sim(model, data, sim_step, rng, env_idx = env_idx, eval_mode = eval_mode)
        state = self._env_state.get(env_idx)
        event = state['events'].get(sim_step) if exists(state) else None
        if not exists(event):
            return

        ids = self.ball_ids(model)
        action, dist, rel_ang = event

        if action == 'hide':
            park_soccer_ball(model, data, ids)
            state['present'] = False
            state['locked'] = False
            return

        if not eval_mode and rng.random() < 0.30:
            bx, by = self._court.sample_ball(data, rng, env_idx = env_idx, min_d = 0.32, wall_prob = 1.)
        else:
            tx, ty = float(data.xpos[TRUNK_BODY, 0]), float(data.xpos[TRUNK_BODY, 1])
            ang = yaw_from_quat(data.qpos[3:7]) + rel_ang
            bx = tx + dist * math.cos(ang)
            by = ty + dist * math.sin(ang)

        place_soccer_ball(model, data, ids, bx, by)
        state['present'] = True
        state['locked'] = False
        if env_idx in self._eval_stats:
            self._eval_stats[env_idx]['targets'] += 1

    def update_cmd(self, model, data, cmd, sim_step, rng, *, env_idx: int = 0, eval_mode: bool = False) -> np.ndarray:
        state = self._env_state.get(env_idx)
        return self._compute_cmd(model, data, state, rng, eval_mode = eval_mode) if exists(state) else cmd

    def extract_task_state(self, model, data) -> np.ndarray:
        court = self._court.query(model, data)
        env_idx = self.track_court_eval(data, court)
        state = self._env_state.get(default(env_idx, 0))

        if not exists(state):
            return np.concatenate([np.zeros(6, dtype = np.float32), court])

        yaw = yaw_from_quat(data.qpos[3:7])
        drift = rotate_heading(data.xpos[TRUNK_BODY, :2] - state['xy0'], yaw)

        if not state['present']:
            if exists(env_idx) and env_idx in self._eval_stats:
                self._eval_stats[env_idx]['present'] = False
                self._eval_stats[env_idx]['err_deg'] = 0.
            return np.concatenate([np.array([drift[0], drift[1], 1., 0., 0., 0.], dtype = np.float32), court])

        ids = self.ball_ids(model)
        ball_pos = data.qpos[ids.qpos_adr : ids.qpos_adr + 3]
        rel = rotate_heading(ball_pos - data.xpos[TRUNK_BODY], yaw)
        bearing = math.atan2(float(rel[1]), float(rel[0]))

        if exists(env_idx) and env_idx in self._eval_stats:
            eval_stat = self._eval_stats[env_idx]
            eval_stat['present'] = True
            eval_stat['active'] += 1
            eval_stat['err_sum'] += abs(bearing)
            eval_stat['err_deg'] = math.degrees(bearing)
            if not state['locked'] and abs(bearing) < math.radians(15.):
                state['locked'] = True
                eval_stat['locks'] += 1

        feat = np.array([drift[0], drift[1], math.cos(bearing), math.sin(bearing), bearing, 1.], dtype = np.float32)
        return np.concatenate([feat, court])

    def reward(self, c, s, *, actions = None, past_actions = None, **_) -> Tensor:
        ts = c.ts
        cos_b = ts[..., 2].clamp(-1., 1.)
        bearing = ts[..., 4]
        present = ts[..., 5].clamp(0., 1.)
        court = ts[..., 6 : 6 + DIM_COURT_STATE]

        stand, r_stab = self.court_stab(c, s, w_up = 7., w_h = 48., w_fall = 16., w_vz = 1.2)
        wz = c.ang[..., 2]
        cmd_wz = (2.8 * bearing).clamp(-2.2, 2.2)
        err_sq = bearing.square()

        r_active = present * (
            5. * torch.exp(-err_sq / 0.25)
            + 4.5 * torch.exp(-err_sq / 0.025)
            + 2. * cos_b
            + 5.5 * torch.exp(-(wz - cmd_wz).square() / 0.45)
            + 2.2 * torch.exp(-err_sq / 0.04) * torch.exp(-wz.square() / 0.14)
        )
        r_idle = (1. - present) * (
            6.5 * torch.exp(-wz.square() / 0.10)
            + 3.5 * torch.exp(-c.vxy_sq / 0.008)
        )

        clear, stride = alternating_stride(c.foot_z, clear_h = 0.022, w_sustained = 3.2, w_min = 2., w_sym = 1.8)
        foot_tilt_sq = reduce((1. - c.foot_flat).square(), '... f -> ...', 'sum')
        r_feet = (
            stand * present * torch.sigmoid((bearing.abs() - 0.14) * 14.) * stride
            - 2.8 * foot_tilt_sq
            - 2.5 * clear[..., 0] * clear[..., 1]
        )

        r_stay, _ = xy_stay_reward(
            ts, stand,
            sig_tight = 0.012, sig_wide = 0.08, w_tight = 2.5, w_wide = 1.5, w_pen = 3., pen_scale = 0.08
        )
        r_avoid = CourtManager.penalty(court, w_duck = 3.4, w_wall = 2.6, w_dprox = 1.3, w_wprox = 0.8)
        r_smooth = smooth_penalty(c.dq, actions, past_actions, w_dq = 0.015, w_da = 1.4, w_d2a = 0.7, w_act = 0.015)

        return (stand * (r_active + r_idle) + r_avoid + r_feet + r_stay + r_stab - 1.8 * c.vxy_sq + r_smooth) * 0.25

    def format_tile(self, env_idx: int, label: str, data, stats: dict):
        eval_stat = self._eval_stats.get(
            env_idx,
            dict(err_deg = 0., present = False, locks = 0, targets = 0, duck_hits = 0, wall_hits = 0)
        )
        status = f'err={eval_stat["err_deg"]:+.0f}°' if eval_stat['present'] else 'WAIT'
        text = f'{label} [{status} l={eval_stat["locks"]}/{eval_stat["targets"]}]'
        return text, self.tile_color(bool(stats['alive'][env_idx]), abs(eval_stat['err_deg']) < 15.)

    def make_eval_metrics(self, episodes: list[dict], _ = None) -> dict:
        surv, mean_up, duck_hits, wall_hits, decay = self.court_eval_base(episodes)
        drift = ep_mean(episodes, 'max_xy_drift')

        stats = [self._eval_stats.get(i, {}) for i in range(len(episodes))]
        lock_rate = sum(s.get('locks', 0) for s in stats) / max(1, sum(s.get('targets', 0) for s in stats))
        mean_err = math.degrees(sum(s.get('err_sum', 0.) for s in stats) / max(1, sum(s.get('active', 0) for s in stats)))
        score = (lock_rate + 0.5 * max(0., 1. - mean_err / 60.)) * surv * mean_up * math.exp(-drift / 0.40) * decay

        return dict(
            lock_rate = round(lock_rate, 3),
            mean_err_deg = round(mean_err, 1),
            duck_hit_steps = round(duck_hits, 1),
            wall_hit_steps = round(wall_hits, 1),
            surv_frac = round(surv, 3),
            mean_upright = round(mean_up, 3),
            primary_score = round(score, 3)
        )
