from __future__ import annotations

import math

from einops import einsum, rearrange, reduce
import numpy as np
import torch
from torch import Tensor

from microduck_skills.court import (
    DIM_COURT_STATE,
    PITCH_HALF_X,
    PITCH_HALF_Y,
    CourtManager,
    CourtTask
)
from train_microduck_skill import (
    TRUNK_BODY,
    alternating_stride,
    exists,
    reset_standing,
    smooth_penalty,
    yaw_from_quat
)

# constants

SPRINT_VX_MIN = 0.12
SPRINT_VX_MAX = 0.42
SPRINT_WZ_SCALE = 2.2

# task

class CourtSprintTask(CourtTask):
    name = 'sprint'
    dim_task_state = DIM_COURT_STATE
    include_ball = False
    cmd_mask = (1., 0., 1., 0.)
    actor_lr = 2.4e-4
    push_scale = 0.90
    patrol_speed = 0.12

    render_grid = (
        (0, 'SPRINT + TRAFFIC'),
        (1, 'CUT-L + COURT'),
        (2, 'CUT-R + COURT'),
        (3, 'CURVE-L + TRAFFIC')
    )

    EVAL_CMDS = (
        (1.0,  0.0),
        (0.4,  1.0),
        (0.4, -1.0),
        (0.8,  0.7),
        (0.8, -0.7),
        (1.0,  0.0),
        (0.5,  0.9),
        (0.5, -0.9)
    )

    def reset_env(self, model, data, rng, *, env_idx: int = 0, eval_mode: bool = False) -> np.ndarray:
        reset_standing(
            model, data, rng,
            eval_mode = eval_mode,
            tilt_noise = 0.22, joint_noise = 0.16, vel_noise = 0.20, ang_noise = 1.25, dz_noise = 0.010
        )
        self._court.place_duck(model, data, rng, eval_mode = eval_mode, env_idx = env_idx, xy_lim = (0.52, 0.38))

        yaw0 = yaw_from_quat(data.qpos[3:7])
        tx, ty = float(data.xpos[TRUNK_BODY, 0]), float(data.xpos[TRUNK_BODY, 1])
        ahead = (
            float(np.clip(tx + 0.65 * math.cos(yaw0), -(PITCH_HALF_X - 0.18), PITCH_HALF_X - 0.18)),
            float(np.clip(ty + 0.65 * math.sin(yaw0), -(PITCH_HALF_Y - 0.18), PITCH_HALF_Y - 0.18))
        )
        self._court.reset_opponents(model, data, rng, env_idx = env_idx, eval_mode = eval_mode, corridor_xy = ahead)
        self._push.reset(data, rng, env_idx = env_idx, eval_mode = eval_mode)
        self._data_to_env[id(data)] = env_idx

        if eval_mode:
            vx_n, wz_n = self.EVAL_CMDS[env_idx % len(self.EVAL_CMDS)]
            self._eval_stats[env_idx] = dict(
                wall_hits = 0, duck_hits = 0, dist_m = 0., prev_xy = data.xpos[TRUNK_BODY, :2].copy()
            )
        else:
            u = rng.random()
            if u < 0.30:
                vx_n, wz_n = float(rng.uniform(0.75, 1.)), 0.
            elif u < 0.75:
                vx_n, wz_n = float(rng.uniform(0.35, 1.)), float(rng.uniform(-1., 1.))
            else:
                vx_n = float(rng.uniform(0.10, 0.50))
                wz_n = float(rng.choice([-1., 1.]) * rng.uniform(0.65, 1.))

        return np.array([vx_n, 0., wz_n, 0.], dtype = np.float32)

    def extract_task_state(self, model, data) -> np.ndarray:
        court = self._court.query(model, data)
        env_idx = self.track_court_eval(data, court)

        if exists(env_idx) and env_idx in self._eval_stats:
            xy = data.xpos[TRUNK_BODY, :2]
            eval_stat = self._eval_stats[env_idx]
            eval_stat['dist_m'] += float(np.linalg.norm(xy - eval_stat['prev_xy']))
            eval_stat['prev_xy'] = xy.copy()

        return court

    def reward(self, c, s, *, actions = None, past_actions = None, **_) -> Tensor:
        vx_n = c.cmd[..., 0].clamp(0., 1.)
        wz_n = c.cmd[..., 2].clamp(-1., 1.)
        cmd_x = SPRINT_VX_MIN + (SPRINT_VX_MAX - SPRINT_VX_MIN) * vx_n
        cmd_w = wz_n * SPRINT_WZ_SCALE
        court = c.ts[..., :DIM_COURT_STATE]

        stand, r_stab = self.court_stab(c, s, w_up = 7., w_h = 48., w_fall = 16.)
        clear_gate = torch.sigmoid((court[..., 3] - 0.24) * 16.) * torch.sigmoid((court[..., 2] - 0.18) * 16.)
        wz = c.ang[..., 2]

        r_vx = (0.35 + 0.65 * clear_gate) * (
            6.2 * torch.exp(-(c.vx - cmd_x).square() / 0.04)
            + 2.8 * torch.tanh(c.vx / 0.35)
        )
        r_wz = (0.35 + 0.65 * clear_gate) * (
            5.5 * torch.exp(-(wz - cmd_w).square() / 0.50)
            + 1.6 * torch.tanh(wz * cmd_w.sign() / 1.2) * (wz_n.abs() > 0.15).float()
        )

        clear, stride = alternating_stride(c.foot_z, clear_h = 0.024, w_sustained = 3., w_min = 2., w_sym = 1.8)
        foot_vxy = rearrange(c.foot_vxy, '... (f xy) -> ... f xy', f = 2)
        foot_spd_sq = einsum(foot_vxy, foot_vxy, '... f xy, ... f xy -> ... f')
        foot_tilt_sq = reduce((1. - c.foot_flat).square(), '... f -> ...', 'sum')
        stance_slip = einsum(1. - clear, foot_spd_sq, '... f, ... f -> ...')

        r_feet = stand * stride - 3. * foot_tilt_sq - 2.5 * clear[..., 0] * clear[..., 1] - 0.4 * stance_slip
        r_avoid = CourtManager.penalty(court, w_duck = 4., w_wall = 3., w_dprox = 1.8, w_wprox = 1.1)
        r_smooth = smooth_penalty(c.dq, actions, past_actions, w_dq = 0.015, w_da = 1.4, w_d2a = 0.7, w_act = 0.015)

        return (stand * (r_vx + r_wz) + r_avoid + r_feet + r_stab + r_smooth) * 0.25

    def format_tile(self, env_idx: int, label: str, data, stats: dict):
        eval_stat = self._eval_stats.get(env_idx, dict(dist_m = 0., duck_hits = 0, wall_hits = 0))
        text = f'{label} [{eval_stat["dist_m"]:.2f}m {eval_stat["duck_hits"]}d/{eval_stat["wall_hits"]}w]'
        good = eval_stat['duck_hits'] == 0 and eval_stat['wall_hits'] == 0
        return text, self.tile_color(bool(stats['alive'][env_idx]), good)

    def make_eval_metrics(self, episodes: list[dict], _ = None) -> dict:
        surv, mean_up, duck_hits, wall_hits, decay = self.court_eval_base(episodes)
        dist = float(np.mean([self._eval_stats.get(i, {}).get('dist_m', 0.) for i in range(len(episodes))]))
        return dict(
            mean_path_m = round(dist, 3),
            duck_hit_steps = round(duck_hits, 1),
            wall_hit_steps = round(wall_hits, 1),
            surv_frac = round(surv, 3),
            mean_upright = round(mean_up, 3),
            primary_score = round(dist * surv * mean_up * decay, 3)
        )
