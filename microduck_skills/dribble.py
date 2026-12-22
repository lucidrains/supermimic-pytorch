from __future__ import annotations

import math

from einops import einsum, reduce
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
    foot_ball_contact,
    place_soccer_ball
)
from train_microduck_skill import (
    TRUNK_BODY,
    reset_standing,
    rotate_heading,
    smooth_penalty,
    yaw_from_quat
)

# constants

DRIBBLE_DX_SCALE = 0.70
DRIBBLE_DY_SCALE = 0.50

# task

class CourtDribbleTask(CourtTask):
    name = 'dribble'
    dim_task_state = 11 + DIM_COURT_STATE
    extra_contact_names = ('foot_ball', 'wall_hit', 'duck_hit')
    horizon = 160
    eval_horizon = 160
    cmd_mask = (1., 1., 0., 0.)
    push_scale = 0.95
    adv_push_prob = 0.65
    ball_perturb_scale = 0.65

    render_grid = (
        (0, 'FRONT TRAFFIC'),
        (1, 'WALL-SIDE DRIB'),
        (2, 'LEFT +35°'),
        (3, 'RIGHT -35°')
    )

    EVAL_SETUPS = (
        ((-0.55,  0.00, 0.00), (0.30,  0.00)),
        ((-0.35,  0.50, 0.10), (0.28,  0.11)),
        ((-0.45, -0.15, 0.00), (0.32,  0.20)),
        ((-0.45,  0.15, 0.00), (0.32, -0.20))
    )

    def reset_env(self, model, data, rng, *, env_idx: int = 0, eval_mode: bool = False) -> np.ndarray:
        reset_standing(
            model, data, rng,
            eval_mode = eval_mode,
            tilt_noise = 0.20, joint_noise = 0.15, vel_noise = 0.18, ang_noise = 1.10, dz_noise = 0.008
        )
        ids = self.ball_ids(model)

        if eval_mode:
            fixed, (dx, dy) = self.EVAL_SETUPS[env_idx % len(self.EVAL_SETUPS)]
            self._court.place_duck(model, data, rng, eval_mode = True, env_idx = env_idx, fixed = fixed)
        elif rng.random() < 0.32:
            sy = float(rng.choice([-1., 1.]))
            fixed = (
                float(rng.uniform(-0.52, 0.22)),
                sy * (PITCH_HALF_Y - float(rng.uniform(0.14, 0.22))),
                float(rng.uniform(-0.28, 0.28))
            )
            self._court.place_duck(model, data, rng, eval_mode = False, env_idx = env_idx, fixed = fixed)
            dx = float(rng.uniform(0.16, 0.40))
            dy = sy * float(rng.uniform(0.02, 0.14))
        else:
            self._court.place_duck(model, data, rng, eval_mode = False, env_idx = env_idx, xy_lim = (0.42, 0.32))
            dx = float(rng.uniform(0.16, 0.46))
            dy = float(rng.uniform(-0.26, 0.26))

        tx, ty = float(data.xpos[TRUNK_BODY, 0]), float(data.xpos[TRUNK_BODY, 1])
        yaw0 = yaw_from_quat(data.qpos[3:7])
        cy, sy = math.cos(yaw0), math.sin(yaw0)

        bx = float(np.clip(tx + cy * dx - sy * dy, -(PITCH_HALF_X - 0.05), PITCH_HALF_X - 0.05))
        by = float(np.clip(ty + sy * dx + cy * dy, -(PITCH_HALF_Y - 0.05), PITCH_HALF_Y - 0.05))
        place_soccer_ball(model, data, ids, bx, by)

        aim_yaw = math.atan2(by - ty, bx - tx)
        ahead = (
            float(np.clip(bx + 0.35 * math.cos(aim_yaw), -(PITCH_HALF_X - 0.20), PITCH_HALF_X - 0.20)),
            float(np.clip(by + 0.35 * math.sin(aim_yaw), -(PITCH_HALF_Y - 0.20), PITCH_HALF_Y - 0.20))
        )
        self._court.reset_opponents(
            model, data, rng,
            env_idx = env_idx, eval_mode = eval_mode, avoid_xy = ((bx, by),), corridor_xy = ahead
        )
        self._push.reset(data, rng, env_idx = env_idx, eval_mode = eval_mode)
        self._ball_perturb.reset(env_idx = env_idx)

        rel = rotate_heading(np.array([bx - tx, by - ty, 0.]), yaw0)
        self._data_to_env[id(data)] = env_idx
        self._env_state[env_idx] = dict(bx0 = bx, by0 = by, aim_yaw = aim_yaw)

        if eval_mode:
            self._eval_stats[env_idx] = dict(max_prog = 0., touched = False, wall_hits = 0, duck_hits = 0)

        return np.array([
            float(np.clip(rel[0] / DRIBBLE_DX_SCALE, -1., 1.)),
            float(np.clip(rel[1] / DRIBBLE_DY_SCALE, -1., 1.)),
            0.,
            0.
        ], dtype = np.float32)

    def extract_task_state(self, model, data) -> np.ndarray:
        ids = self.ball_ids(model)
        tpos = data.xpos[TRUNK_BODY]
        bpos = data.qpos[ids.qpos_adr : ids.qpos_adr + 3]
        bvel = data.qvel[ids.dof_adr : ids.dof_adr + 3]
        yaw = yaw_from_quat(data.qpos[3:7])

        rel_h = rotate_heading(bpos - tpos, yaw)
        vel_h = rotate_heading(bvel, yaw)

        env_idx = self._data_to_env.get(id(data), 0)
        state = self._env_state.get(env_idx, dict(bx0 = float(bpos[0]), by0 = float(bpos[1]), aim_yaw = yaw))
        ca, sa = math.cos(state['aim_yaw']), math.sin(state['aim_yaw'])
        dbx, dby = float(bpos[0] - state['bx0']), float(bpos[1] - state['by0'])

        bx_prog = ca * dbx + sa * dby
        by_lat = -sa * dbx + ca * dby
        bvx_aim = ca * float(bvel[0]) + sa * float(bvel[1])
        fd_l, fd_r = (float(np.linalg.norm(data.geom_xpos[g] - bpos)) for g in ids.foot_geoms)

        court = self._court.query(model, data)
        self.track_court_eval(data, court)

        if env_idx in self._eval_stats:
            eval_stat = self._eval_stats[env_idx]
            eval_stat['max_prog'] = max(eval_stat['max_prog'], bx_prog)
            eval_stat['touched'] = eval_stat['touched'] or (foot_ball_contact(ids, data) > 0.5) or (bx_prog > 0.08)

        ball_feat = np.array([*rel_h, *vel_h, bx_prog, by_lat, bvx_aim, fd_l, fd_r], dtype = np.float32)
        return np.concatenate([ball_feat, court])

    def reward(self, c, s, *, actions = None, past_actions = None, **_) -> Tensor:
        ts = c.ts
        ball_rel = ts[..., :2]
        bx_prog = ts[..., 6]
        by_lat = ts[..., 7]
        bvx_aim = ts[..., 8]
        min_fd = reduce(ts[..., 9:11], '... f -> ...', 'min')
        court = ts[..., 11 : 11 + DIM_COURT_STATE]

        stand, r_stab = self.court_stab(c, s, w_stand = 1.8, w_up = 7.5, w_h = 52., w_fall = 17., w_vz = 0., w_ang = 0.10)

        ball_dist = (einsum(ball_rel, ball_rel, '... d, ... d -> ...') + 1e-6).sqrt()
        v_to = (c.vx * ball_rel[..., 0] / ball_dist + c.vy * ball_rel[..., 1] / ball_dist).clamp(-0.25, 0.45)
        straight = torch.exp(-(by_lat / 0.40).square())
        cmd_wz = (2.4 * torch.atan2(ball_rel[..., 1], ball_rel[..., 0].clamp(min = 0.05))).clamp(-2., 2.)

        r_chase = stand * (
            3.2 * torch.exp(-ball_dist / 0.28)
            + 3.2 * torch.exp(-min_fd / 0.14)
            + 4.2 * F.relu(v_to) / 0.25
            + 2.2 * F.relu(ball_rel[..., 0] / ball_dist)
            + 2.6 * torch.exp(-(c.ang[..., 2] - cmd_wz).square() / 0.65)
        )
        r_drib = stand * (
            10.5 * F.relu(bx_prog).clamp(max = 1.4) * (0.45 + 0.55 * straight)
            + 6.8 * F.relu(bvx_aim).clamp(max = 2.5) * (0.45 + 0.55 * straight)
            - 0.6 * F.relu(-bx_prog).clamp(max = 0.8)
        )

        wall_gate = 1. - 0.78 * torch.sigmoid((0.28 - ball_dist) * 16.)
        r_avoid = CourtManager.penalty(court, w_duck = 3.6, w_wall = 2.6, w_dprox = 1.5, w_wprox = 0.85, wall_gate = wall_gate)
        r_smooth = smooth_penalty(c.dq, actions, past_actions, w_dq = 0.015, w_da = 1.3, w_d2a = 0.65, w_act = 0.015)

        return (r_chase + r_drib + r_avoid + r_stab + r_smooth) * 0.25

    def format_tile(self, env_idx: int, label: str, data, stats: dict):
        eval_stat = self._eval_stats.get(env_idx, dict(max_prog = 0., duck_hits = 0, wall_hits = 0))
        text = f'{label} [p={eval_stat["max_prog"]:.2f}m {eval_stat["duck_hits"]}d/{eval_stat["wall_hits"]}w]'
        return text, self.tile_color(bool(stats['alive'][env_idx]), eval_stat['duck_hits'] == 0)

    def make_eval_metrics(self, episodes: list[dict], _ = None) -> dict:
        surv, mean_up, duck_hits, wall_hits, decay = self.court_eval_base(episodes)
        full_ep = [ep['steps'] >= self.resolved_eval_horizon for ep in episodes]

        progs = [max(0., self._eval_stats.get(i, {}).get('max_prog', 0.)) if full_ep[i] else 0. for i in range(len(episodes))]
        touches = [1. if (full_ep[i] and self._eval_stats.get(i, {}).get('touched')) else 0. for i in range(len(episodes))]
        mean_prog = float(np.mean(progs))
        touch_rate = float(np.mean(touches))

        return dict(
            touch_rate = round(touch_rate, 3),
            mean_dribble_m = round(mean_prog, 3),
            duck_hit_steps = round(duck_hits, 1),
            wall_hit_steps = round(wall_hits, 1),
            surv_frac = round(surv, 3),
            mean_upright = round(mean_up, 3),
            primary_score = round((mean_prog + 0.55 * touch_rate) * surv * mean_up * decay, 3)
        )
