from __future__ import annotations

from einops import reduce
import numpy as np
import torch
from torch import Tensor

from microduck_skills.court import DIM_COURT_STATE, CourtManager, CourtTask
from train_microduck_skill import (
    STEP_DT,
    alternating_stride,
    reset_standing,
    rotate_heading,
    smooth_penalty,
    yaw_from_quat
)

# constants

STRAFE_VX_SCALE = 0.14
STRAFE_VY_SCALE = 0.24
STRAFE_WZ_SCALE = 0.80

# task

class CourtStrafeTask(CourtTask):
    name = 'strafe'
    dim_task_state = DIM_COURT_STATE
    include_ball = False
    cmd_mask = (1., 1., 1., 0.)
    actor_lr = 2.4e-4
    push_scale = 0.90

    render_grid = (
        (0, 'STRAFE-L'),
        (1, 'STRAFE-R'),
        (2, 'L->R FLIP'),
        (3, 'R->L FLIP')
    )

    EVAL_CMDS = (
        ( 0.0,  1.0, 0.0),
        ( 0.0, -1.0, 0.0),
        ( 0.0,  1.0, 0.0),
        ( 0.0, -1.0, 0.0),
        ( 0.6,  0.8, 0.0),
        ( 0.6, -0.8, 0.0),
        (-0.5,  0.8, 0.0),
        (-0.5, -0.8, 0.0)
    )

    def reset_env(self, model, data, rng, *, env_idx: int = 0, eval_mode: bool = False) -> np.ndarray:
        reset_standing(
            model, data, rng,
            eval_mode = eval_mode,
            tilt_noise = 0.20, joint_noise = 0.15, vel_noise = 0.18, ang_noise = 1.15, dz_noise = 0.008
        )
        fixed = (-0.52, 0., 0.) if (eval_mode and env_idx < 4) else None
        self._court.place_duck(model, data, rng, eval_mode = eval_mode, env_idx = env_idx, xy_lim = (0.54, 0.32), fixed = fixed)
        self._court.reset_opponents(model, data, rng, env_idx = env_idx, eval_mode = eval_mode)
        self._push.reset(data, rng, env_idx = env_idx, eval_mode = eval_mode)
        self._data_to_env[id(data)] = env_idx

        if eval_mode:
            vx_n, vy_n, wz_n = self.EVAL_CMDS[env_idx % len(self.EVAL_CMDS)]
            flip = 100 if (env_idx % len(self.EVAL_CMDS)) in (2, 3) else -1
            self._eval_stats[env_idx] = dict(lat = 0., wall_hits = 0, duck_hits = 0)
        else:
            u = rng.random()
            if u < 0.55:
                vx_n = float(rng.uniform(-0.25, 0.30))
                vy_n = float(rng.choice([-1., 1.]) * rng.uniform(0.55, 1.))
                wz_n = float(rng.uniform(-0.25, 0.25))
            elif u < 0.85:
                vx_n = float(rng.uniform(-0.65, 0.85))
                vy_n = float(rng.uniform(-1., 1.))
                wz_n = float(rng.uniform(-0.65, 0.65))
            else:
                vx_n = vy_n = wz_n = 0.
            flip = int(rng.integers(75, 130)) if rng.random() < 0.45 else -1

        self._env_state[env_idx] = dict(flip = flip)
        return np.array([vx_n, vy_n, wz_n, 0.], dtype = np.float32)

    def update_cmd(self, model, data, cmd: np.ndarray, sim_step: int, rng, *, env_idx: int = 0, eval_mode: bool = False) -> np.ndarray:
        if self._env_state.get(env_idx, {}).get('flip', -1) == sim_step:
            cmd = cmd.copy()
            cmd[1] = -cmd[1]

        if eval_mode and env_idx in self._eval_stats:
            vel_h = rotate_heading(data.qvel[:3], yaw_from_quat(data.qpos[3:7]))
            self._eval_stats[env_idx]['lat'] += float(vel_h[1]) * (1. if cmd[1] >= 0. else -1.) * STEP_DT

        return cmd

    def extract_task_state(self, model, data) -> np.ndarray:
        court = self._court.query(model, data)
        self.track_court_eval(data, court)
        return court

    def reward(self, c, s, *, actions = None, past_actions = None, **_) -> Tensor:
        cmd_x = c.cmd[..., 0].clamp(-1., 1.) * STRAFE_VX_SCALE
        cmd_y = c.cmd[..., 1].clamp(-1., 1.) * STRAFE_VY_SCALE
        cmd_w = c.cmd[..., 2].clamp(-1., 1.) * STRAFE_WZ_SCALE
        court = c.ts[..., :DIM_COURT_STATE]

        stand, r_stab = self.court_stab(c, s, w_up = 7., w_h = 48., w_fall = 16., w_vz = 1.2)
        clear_gate = torch.sigmoid((court[..., 3] - 0.22) * 16.) * torch.sigmoid((court[..., 2] - 0.16) * 16.)

        r_vy = (0.35 + 0.65 * clear_gate) * (
            7.5 * torch.exp(-(c.vy - cmd_y).square() / 0.020)
            + 2.5 * torch.tanh((c.vy * cmd_y.sign()) / 0.20) * (cmd_y.abs() > 0.04).float()
        )
        r_vx = 3.8 * torch.exp(-(c.vx - cmd_x).square() / 0.020)
        r_wz = 4.2 * torch.exp(-(c.ang[..., 2] - cmd_w).square() / 0.28)

        moving = torch.sigmoid((cmd_x.abs() + cmd_y.abs() + 0.3 * cmd_w.abs() - 0.04) * 20.)
        clear, stride = alternating_stride(c.foot_z, clear_h = 0.020, w_sustained = 3., w_min = 2., w_sym = 1.8)
        foot_tilt_sq = reduce((1. - c.foot_flat).square(), '... f -> ...', 'sum')

        r_feet = stand * moving * stride - 2.8 * foot_tilt_sq - 2.4 * clear[..., 0] * clear[..., 1]
        r_avoid = CourtManager.penalty(court, w_duck = 3.8, w_wall = 2.8, w_dprox = 1.6, w_wprox = 1.)
        r_smooth = smooth_penalty(c.dq, actions, past_actions, w_dq = 0.015, w_da = 1.4, w_d2a = 0.7, w_act = 0.015)

        return (stand * (r_vy + r_vx + r_wz) + r_avoid + r_feet + r_stab + r_smooth) * 0.25

    def format_tile(self, env_idx: int, label: str, data, stats: dict):
        eval_stat = self._eval_stats.get(env_idx, dict(lat = 0., duck_hits = 0, wall_hits = 0))
        text = f'{label} [lat={eval_stat["lat"]:.2f}m {eval_stat["duck_hits"]}d/{eval_stat["wall_hits"]}w]'
        return text, self.tile_color(bool(stats['alive'][env_idx]), eval_stat['duck_hits'] == 0)

    def make_eval_metrics(self, episodes: list[dict], _ = None) -> dict:
        surv, mean_up, duck_hits, wall_hits, decay = self.court_eval_base(episodes)
        lat = float(np.mean([self._eval_stats.get(i, {}).get('lat', 0.) for i in range(len(episodes))]))
        return dict(
            mean_strafe_m = round(lat, 3),
            duck_hit_steps = round(duck_hits, 1),
            wall_hit_steps = round(wall_hits, 1),
            surv_frac = round(surv, 3),
            mean_upright = round(mean_up, 3),
            primary_score = round(max(0., lat) * surv * mean_up * decay, 3)
        )
