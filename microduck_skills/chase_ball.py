from __future__ import annotations

import math

from einops import reduce
import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F

from microduck_skills.court import (
    DIM_COURT_STATE,
    CourtManager,
    CourtTask,
    foot_ball_contact,
    park_soccer_ball,
    place_soccer_ball
)
from train_microduck_skill import (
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

CHASE_POS_SCALE = 1.50

# task

class CourtChaseBallTask(CourtTask):
    name = 'chase_ball'
    dim_task_state = 9 + DIM_COURT_STATE
    extra_contact_names = ('foot_ball', 'wall_hit', 'duck_hit')
    horizon = 220
    eval_horizon = 220
    cmd_mask = (1., 1., 1., 0.)
    push_scale = 0.80
    adv_push_prob = 0.60
    ball_perturb_scale = 0.55
    patrol_speed = 0.12

    render_grid = (
        (0, 'TRAFFIC LANE'),
        (1, 'WALL-HUG BALL'),
        (2, 'CORNER BALL'),
        (3, 'BEHIND IN COURT')
    )

    # (duck_pose, ball_xy, ball_vel, spawn_delay)

    EVAL_SETUPS = (
        ((-0.55, 0.00, 0.00), ( 0.45, 0.050), (0., 0.),  0),
        ((-0.35, 0.10, 0.40), ( 0.20, 0.625), (0., 0.),  0),
        ((-0.20, 0.00, 0.45), ( 0.72, 0.520), (0., 0.),  0),
        (( 0.25, 0.00, 0.00), (-0.50, 0.120), (0., 0.), 10)
    )

    def _compute_cmd(self, model, data, state: dict, rng, *, eval_mode: bool) -> np.ndarray:
        if not state['present']:
            return np.zeros(4, dtype = np.float32)

        ids = self.ball_ids(model)
        ball_pos = data.qpos[ids.qpos_adr : ids.qpos_adr + 3]
        rel = rotate_heading(ball_pos - data.xpos[TRUNK_BODY], yaw_from_quat(data.qpos[3:7]))
        bx, by = float(rel[0]), float(rel[1])

        if not eval_mode:
            bx += float(rng.normal(0., 0.045))
            by += float(rng.normal(0., 0.045))

        return np.array([
            float(np.clip(bx / CHASE_POS_SCALE, -1., 1.)),
            float(np.clip(by / CHASE_POS_SCALE, -1., 1.)),
            1.,
            0.
        ], dtype = np.float32)

    def reset_env(self, model, data, rng, *, env_idx: int = 0, eval_mode: bool = False) -> np.ndarray:
        reset_standing(
            model, data, rng,
            eval_mode = eval_mode,
            tilt_noise = 0.22, joint_noise = 0.16, vel_noise = 0.20, ang_noise = 1.20, dz_noise = 0.010
        )
        ids = self.ball_ids(model)

        if eval_mode:
            fixed, ball_xy, ball_vel, delay = self.EVAL_SETUPS[env_idx % len(self.EVAL_SETUPS)]
            self._court.place_duck(model, data, rng, eval_mode = True, env_idx = env_idx, fixed = fixed)
        else:
            self._court.place_duck(model, data, rng, eval_mode = False, env_idx = env_idx)
            ball_xy = self._court.sample_ball(data, rng, env_idx = env_idx, min_d = 0.38, wall_prob = 0.38)
            ball_vel = (
                (float(rng.uniform(-0.14, 0.14)), float(rng.uniform(-0.14, 0.14)))
                if rng.random() < 0.30 else (0., 0.)
            )
            delay = int(rng.integers(8, 26)) if rng.random() < 0.22 else 0

        self._court.reset_opponents(
            model, data, rng,
            env_idx = env_idx, eval_mode = eval_mode, avoid_xy = (ball_xy,), corridor_xy = ball_xy
        )
        self._push.reset(data, rng, env_idx = env_idx, eval_mode = eval_mode)
        self._ball_perturb.reset(env_idx = env_idx)

        state = dict(
            present = delay == 0,
            spawn_at = delay,
            init_ball = (ball_xy, ball_vel),
            caught = 0,
            respawn_at = -1
        )
        if delay == 0:
            place_soccer_ball(model, data, ids, ball_xy[0], ball_xy[1], ball_vel)
        else:
            park_soccer_ball(model, data, ids)

        self._env_state[env_idx] = state
        self._data_to_env[id(data)] = env_idx

        if eval_mode:
            self._eval_stats[env_idx] = dict(arrivals = 0, min_dist = 2., cur_dist = 1., wall_hits = 0, duck_hits = 0)

        return self._compute_cmd(model, data, state, rng, eval_mode = eval_mode)

    def step_sim(self, model, data, sim_step: int, rng, *, env_idx: int = 0, eval_mode: bool = False):
        super().step_sim(model, data, sim_step, rng, env_idx = env_idx, eval_mode = eval_mode)
        state = self._env_state.get(env_idx)
        if not exists(state):
            return

        ids = self.ball_ids(model)
        if not state['present'] and state['spawn_at'] > 0 and sim_step == state['spawn_at']:
            (bx, by), bv = state['init_ball']
            place_soccer_ball(model, data, ids, bx, by, bv)
            state['present'] = True
            state['spawn_at'] = -1
        elif not state['present'] and state['respawn_at'] == sim_step:
            bx, by = self._court.sample_ball(data, rng, env_idx = env_idx, wall_prob = 0.38)
            place_soccer_ball(model, data, ids, bx, by)
            state.update(present = True, respawn_at = -1, caught = 0)
        elif state['present']:
            dist = float(np.linalg.norm(data.qpos[ids.qpos_adr : ids.qpos_adr + 2] - data.xpos[TRUNK_BODY, :2]))
            reached = dist < 0.21 or foot_ball_contact(ids, data) > 0.5
            state['caught'] = (state['caught'] + 1) if reached else 0

            if state['caught'] >= 8:
                if env_idx in self._eval_stats:
                    self._eval_stats[env_idx]['arrivals'] += 1
                state['caught'] = 0

                if not eval_mode and rng.random() < 0.28:
                    park_soccer_ball(model, data, ids)
                    state['present'] = False
                    state['respawn_at'] = sim_step + int(rng.integers(10, 22))
                else:
                    bx, by = self._court.sample_ball(data, rng, env_idx = env_idx, wall_prob = 0.38)
                    place_soccer_ball(model, data, ids, bx, by)

    def update_cmd(self, model, data, cmd, sim_step, rng, *, env_idx: int = 0, eval_mode: bool = False) -> np.ndarray:
        state = self._env_state.get(env_idx)
        return self._compute_cmd(model, data, state, rng, eval_mode = eval_mode) if exists(state) else cmd

    def extract_task_state(self, model, data) -> np.ndarray:
        court = self._court.query(model, data)
        env_idx = self.track_court_eval(data, court)
        state = self._env_state.get(default(env_idx, 0))

        if not exists(state) or not state['present']:
            return np.concatenate([np.zeros(9, dtype = np.float32), court])

        ids = self.ball_ids(model)
        yaw = yaw_from_quat(data.qpos[3:7])
        rel = rotate_heading(data.qpos[ids.qpos_adr : ids.qpos_adr + 3] - data.xpos[TRUNK_BODY], yaw)
        bvel = rotate_heading(data.qvel[ids.dof_adr : ids.dof_adr + 3], yaw)
        bx, by = float(rel[0]), float(rel[1])
        dist = math.hypot(bx, by)
        bearing = math.atan2(by, bx)

        if exists(env_idx) and env_idx in self._eval_stats:
            eval_stat = self._eval_stats[env_idx]
            eval_stat['cur_dist'] = dist
            eval_stat['min_dist'] = min(eval_stat['min_dist'], dist)

        ball_feat = np.array([
            bx, by, dist, math.cos(bearing), math.sin(bearing), bearing,
            float(bvel[0]), float(bvel[1]), 1.
        ], dtype = np.float32)
        return np.concatenate([ball_feat, court])

    def reward(self, c, s, *, actions = None, past_actions = None, **_) -> Tensor:
        ts = c.ts
        ball_dist = ts[..., 2].clamp(min = 0.)
        cos_b = ts[..., 3].clamp(-1., 1.)
        sin_b = ts[..., 4].clamp(-1., 1.)
        bearing = ts[..., 5]
        present = ts[..., 8].clamp(0., 1.)
        court = ts[..., 9 : 9 + DIM_COURT_STATE]

        stand, r_stab = self.court_stab(c, s, w_stand = 1.8, w_up = 8.5, w_h = 52., w_fall = 19., w_ang = 0.15)

        v_to = (c.vx * cos_b + c.vy * sin_b).clamp(-0.30, 0.50)
        cmd_wz = (2.6 * bearing).clamp(-2.2, 2.2)
        aligned = torch.sigmoid((cos_b - 0.35) * 6.)

        r_chase = present * (
            6.8 * F.relu(v_to) / 0.28
            + 3.2 * aligned * torch.tanh(c.vx / 0.34)
            - 2.2 * (1. - aligned) * F.relu(c.vx)
            + 4.5 * torch.exp(-ball_dist / 0.40)
            + 4.5 * torch.exp(-ball_dist / 0.14)
            + 4.4 * torch.exp(-(c.ang[..., 2] - cmd_wz).square() / 0.55)
            + 2. * cos_b
        )
        r_idle = (1. - present) * (
            5.5 * torch.exp(-c.vxy_sq / 0.01)
            + 4.5 * torch.exp(-c.ang[..., 2].square() / 0.12)
        )

        wall_gate = 1. - 0.60 * present * torch.sigmoid((0.26 - ball_dist) * 16.)
        r_avoid = CourtManager.penalty(court, w_duck = 5.4, w_wall = 3., w_dprox = 2.3, w_wprox = 1., wall_gate = wall_gate)

        clear, stride = alternating_stride(c.foot_z, clear_h = 0.024, w_sustained = 3., w_min = 2., w_sym = 1.8)
        foot_tilt_sq = reduce((1. - c.foot_flat).square(), '... f -> ...', 'sum')
        r_feet = stand * present * stride - 2.8 * foot_tilt_sq - 2.5 * clear[..., 0] * clear[..., 1]

        r_smooth = smooth_penalty(c.dq, actions, past_actions, w_dq = 0.015, w_da = 1.35, w_d2a = 0.65, w_act = 0.015)
        return (stand * (r_chase + r_idle) + r_avoid + r_feet + r_stab + r_smooth) * 0.25

    def format_tile(self, env_idx: int, label: str, data, stats: dict):
        eval_stat = self._eval_stats.get(env_idx, dict(cur_dist = 1., arrivals = 0, duck_hits = 0, wall_hits = 0))
        text = f'{label} [d={eval_stat["cur_dist"]:.2f}m arr={eval_stat["arrivals"]} {eval_stat["duck_hits"]}d/{eval_stat["wall_hits"]}w]'
        good = eval_stat['arrivals'] > 0 and eval_stat['duck_hits'] == 0
        return text, self.tile_color(bool(stats['alive'][env_idx]), good)

    def make_eval_metrics(self, episodes: list[dict], _ = None) -> dict:
        surv, mean_up, duck_hits, wall_hits, decay = self.court_eval_base(episodes)
        arrivals = float(np.mean([self._eval_stats.get(i, {}).get('arrivals', 0) for i in range(len(episodes))]))
        min_dist = float(np.mean([self._eval_stats.get(i, {}).get('min_dist', 1.) for i in range(len(episodes))]))
        score = (arrivals + 0.5 * math.exp(-min_dist / 0.35)) * surv * mean_up * decay

        return dict(
            mean_arrivals = round(arrivals, 2),
            mean_min_dist_m = round(min_dist, 3),
            duck_hit_steps = round(duck_hits, 1),
            wall_hit_steps = round(wall_hits, 1),
            surv_frac = round(surv, 3),
            mean_upright = round(mean_up, 3),
            primary_score = round(score, 3)
        )
