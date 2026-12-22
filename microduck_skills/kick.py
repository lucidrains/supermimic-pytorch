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

KICK_DX_SCALE = 0.28
KICK_DY_SCALE = 0.14

# task

class CourtKickTask(CourtTask):
    name = 'kick'
    dim_task_state = 11 + DIM_COURT_STATE
    extra_contact_names = ('foot_ball', 'wall_hit', 'duck_hit')
    horizon = 130
    eval_horizon = 130
    cmd_mask = (1., 1., 0., 0.)
    push_scale = 0.65
    adv_push_prob = 0.60
    ball_perturb_scale = 0.55

    render_grid = (
        (0, 'NEAR-L'),
        (1, 'NEAR-R'),
        (2, 'FAR-L + PUSH'),
        (3, 'WALL-SIDE')
    )

    EVAL_SETUPS = (
        ((-0.35,  0.00, 0.00), (0.14,  0.045), 0.18),
        ((-0.35,  0.00, 0.00), (0.14, -0.045), 0.15),
        ((-0.45, -0.10, 0.10), (0.21,  0.055), 0.20),
        ((-0.25,  0.48, 0.00), (0.16,  0.040), 0.14)
    )

    def reset_env(self, model, data, rng, *, env_idx: int = 0, eval_mode: bool = False) -> np.ndarray:
        reset_standing(
            model, data, rng,
            eval_mode = eval_mode,
            tilt_noise = 0.18, joint_noise = 0.14, vel_noise = 0.16, ang_noise = 0.95, dz_noise = 0.008
        )
        ids = self.ball_ids(model)

        if eval_mode:
            fixed, (dx, dy), init_vx = self.EVAL_SETUPS[env_idx % len(self.EVAL_SETUPS)]
            self._court.place_duck(model, data, rng, eval_mode = True, env_idx = env_idx, fixed = fixed)
            ball_vel = (0., 0.)
        else:
            fixed = None
            if rng.random() < 0.22:
                sy_wall = float(rng.choice([-1., 1.]))
                fixed = (
                    float(rng.uniform(-0.48, 0.25)),
                    sy_wall * (PITCH_HALF_Y - float(rng.uniform(0.15, 0.23))),
                    float(rng.uniform(-0.35, 0.35))
                )
            self._court.place_duck(model, data, rng, eval_mode = False, env_idx = env_idx, xy_lim = (0.48, 0.34), fixed = fixed)
            dx = float(rng.uniform(0.08, 0.24))
            dy = float(rng.uniform(-0.10, 0.10))
            init_vx = float(rng.uniform(0.10, 0.30)) if rng.random() < 0.55 else 0.
            ball_vel = (
                (float(rng.uniform(-0.10, 0.12)), float(rng.uniform(-0.10, 0.10)))
                if rng.random() < 0.25 else (0., 0.)
            )

        yaw0 = yaw_from_quat(data.qpos[3:7])
        cy, sy = math.cos(yaw0), math.sin(yaw0)
        data.qvel[0] += init_vx * cy
        data.qvel[1] += init_vx * sy

        tx, ty = float(data.xpos[TRUNK_BODY, 0]), float(data.xpos[TRUNK_BODY, 1])
        bx = float(np.clip(tx + cy * dx - sy * dy, -(PITCH_HALF_X - 0.05), PITCH_HALF_X - 0.05))
        by = float(np.clip(ty + sy * dx + cy * dy, -(PITCH_HALF_Y - 0.05), PITCH_HALF_Y - 0.05))
        place_soccer_ball(model, data, ids, bx, by, ball_vel)

        ahead = (
            float(np.clip(bx + 0.52 * cy, -(PITCH_HALF_X - 0.18), PITCH_HALF_X - 0.18)),
            float(np.clip(by + 0.52 * sy, -(PITCH_HALF_Y - 0.18), PITCH_HALF_Y - 0.18))
        )
        self._court.reset_opponents(
            model, data, rng,
            env_idx = env_idx, eval_mode = eval_mode, avoid_xy = ((bx, by),), corridor_xy = ahead, min_clear = 0.28
        )
        self._push.reset(data, rng, env_idx = env_idx, eval_mode = eval_mode)
        self._ball_perturb.reset(env_idx = env_idx)

        rel = rotate_heading(np.array([bx - tx, by - ty, 0.]), yaw0)
        self._data_to_env[id(data)] = env_idx
        self._env_state[env_idx] = dict(bx0 = bx, by0 = by, yaw0 = yaw0)

        if eval_mode:
            self._eval_stats[env_idx] = dict(max_prog = 0., peak_vx = 0., kicked = False, wall_hits = 0, duck_hits = 0)

        return np.array([
            float(np.clip(rel[0] / KICK_DX_SCALE, -1., 1.)),
            float(np.clip(rel[1] / KICK_DY_SCALE, -1., 1.)),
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
        state = self._env_state.get(env_idx, dict(bx0 = float(bpos[0]), by0 = float(bpos[1]), yaw0 = yaw))
        c0, s0 = math.cos(state['yaw0']), math.sin(state['yaw0'])
        dbx, dby = float(bpos[0] - state['bx0']), float(bpos[1] - state['by0'])

        bx_prog = c0 * dbx + s0 * dby
        by_lat = -s0 * dbx + c0 * dby
        bvx_aim = c0 * float(bvel[0]) + s0 * float(bvel[1])
        fd_l, fd_r = (float(np.linalg.norm(data.geom_xpos[g] - bpos)) for g in ids.foot_geoms)

        court = self._court.query(model, data)
        self.track_court_eval(data, court)

        if env_idx in self._eval_stats:
            eval_stat = self._eval_stats[env_idx]
            eval_stat['max_prog'] = max(eval_stat['max_prog'], bx_prog)
            eval_stat['peak_vx'] = max(eval_stat['peak_vx'], bvx_aim)
            eval_stat['kicked'] = eval_stat['kicked'] or (foot_ball_contact(ids, data) > 0.5) or (bx_prog > 0.08)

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

        stand, r_stab = self.court_stab(c, s, w_stand = 2.4, w_up = 10., w_h = 64., w_fall = 22., w_vz = 0., w_ang = 0.14)
        not_kicked = torch.sigmoid((0.08 - bx_prog) * 18.)
        kicked = torch.sigmoid((bx_prog - 0.15) * 12.)
        straight = torch.exp(-(by_lat / 0.35).square())

        ball_dist = (einsum(ball_rel, ball_rel, '... d, ... d -> ...') + 1e-6).sqrt()
        v_to = (c.vx * ball_rel[..., 0] / ball_dist + c.vy * ball_rel[..., 1] / ball_dist).clamp(-0.2, 0.38)
        ang_xy = c.ang[..., :2]
        ang_xy_sq = einsum(ang_xy, ang_xy, '... d, ... d -> ...')
        foot_flat_mean = reduce(c.foot_flat, '... f -> ...', 'mean')

        r_approach = stand * not_kicked * (3.6 * torch.exp(-min_fd.square() / 0.04) + 2.6 * F.relu(v_to) / 0.20)
        r_kick = stand * (
            12. * F.relu(bx_prog).clamp(max = 1.6) * (0.45 + 0.55 * straight)
            + 8.5 * F.relu(bvx_aim).clamp(max = 3.5) * (0.45 + 0.55 * straight)
            - 0.8 * F.relu(-bx_prog).clamp(max = 0.8)
        )
        r_post = stand * kicked * (
            2.2 * torch.exp(-c.vxy_sq / 0.035)
            + 1.4 * foot_flat_mean
            + torch.exp(-ang_xy_sq / 0.50)
        )
        r_avoid = CourtManager.penalty(
            court,
            w_duck = 3.6, w_wall = 2.4, w_dprox = 1.4, w_wprox = 0.75,
            wall_gate = 1. - 0.70 * not_kicked
        )
        r_smooth = smooth_penalty(c.dq, actions, past_actions, w_dq = 0.015, w_da = 1.25, w_d2a = 0.65, w_act = 0.02)

        return (r_approach + r_kick + r_post + r_avoid + r_stab + r_smooth) * 0.25

    def format_tile(self, env_idx: int, label: str, data, stats: dict):
        eval_stat = self._eval_stats.get(env_idx, dict(max_prog = 0., peak_vx = 0., duck_hits = 0, wall_hits = 0))
        text = f'{label} [d={eval_stat["max_prog"]:.2f}m v={eval_stat["peak_vx"]:.1f} {eval_stat["duck_hits"]}d/{eval_stat["wall_hits"]}w]'
        return text, self.tile_color(bool(stats['alive'][env_idx]), eval_stat['duck_hits'] == 0)

    def make_eval_metrics(self, episodes: list[dict], _ = None) -> dict:
        surv, mean_up, duck_hits, wall_hits, decay = self.court_eval_base(episodes)
        full_ep = [ep['steps'] >= self.resolved_eval_horizon for ep in episodes]

        dists = [max(0., self._eval_stats.get(i, {}).get('max_prog', 0.)) if full_ep[i] else 0. for i in range(len(episodes))]
        vxs = [max(0., self._eval_stats.get(i, {}).get('peak_vx', 0.)) if full_ep[i] else 0. for i in range(len(episodes))]
        kicks = [
            1. if (full_ep[i] and (self._eval_stats.get(i, {}).get('kicked') or episodes[i]['hits'] > 0) and dists[i] > 0.15) else 0.
            for i in range(len(episodes))
        ]

        kick_rate = float(np.mean(kicks))
        mean_dist = float(np.mean(dists))
        mean_vx = float(np.mean(vxs))
        score = (mean_dist + 0.35 * mean_vx + 0.50 * kick_rate) * surv * mean_up * decay

        return dict(
            kick_rate = round(kick_rate, 3),
            mean_kick_dist_m = round(mean_dist, 3),
            mean_peak_vx = round(mean_vx, 3),
            duck_hit_steps = round(duck_hits, 1),
            wall_hit_steps = round(wall_hits, 1),
            surv_frac = round(surv, 3),
            mean_upright = round(mean_up, 3),
            primary_score = round(score, 3)
        )
