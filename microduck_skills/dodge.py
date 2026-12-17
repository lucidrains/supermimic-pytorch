from __future__ import annotations

import math

from einops import einsum, reduce
import mujoco
import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F

from train_microduck_skill import (
    DIM_CMD,
    DIM_CORE_STATE,
    THROW_INTERVAL,
    BallTask,
    ball_hit_and_min_d,
    ball_threat,
    fall_prob,
    launch_ball,
    reset_standing,
    smooth_penalty
)

# task

class DodgeTask(BallTask):
    name = 'dodge'
    extra_contact_names = ('ball_hit', 'ball_near')
    contact_bin_width = 8
    policy_updates = 4
    entry_upright_min = 0.80
    cmd_mask = (0., 0., 0., 0.)

    render_grid = (
        (0, 'FRONT (0°)'),
        (4, 'BEHIND (180°)'),
        (2, 'LEFT (90°)'),
        (5, 'RIGHT-BACK (225°)')
    )

    def format_tile(self, env_idx: int, label: str, data, stats: dict) -> tuple[str, tuple[int, int, int]]:
        alive = bool(stats['alive'][env_idx])
        status = 'CLEAN' if alive else ('HIT' if stats['hits'][env_idx] else 'FELL')
        color = (110, 240, 165) if alive else (255, 110, 100)
        return f'{label} [{status}]', color

    def reset_env(self, model, data, rng, *, env_idx: int = 0, eval_mode: bool = False) -> np.ndarray:
        reset_standing(model, data, rng, eval_mode = eval_mode, tilt_noise = 0.08, joint_noise = 0.08)
        mujoco.mj_forward(model, data)
        az = (2. * math.pi * env_idx / 8.) if eval_mode else None
        launch_ball(model, data, self._get_ball(model), rng, az = az)
        return np.zeros(DIM_CMD, dtype = np.float32)

    def step_sim(self, model, data, sim_step: int, rng, *, env_idx: int = 0, eval_mode: bool = False):
        if sim_step > 0 and sim_step % THROW_INTERVAL == 0:
            eval_angles = (0., math.pi, 0.5 * math.pi, 4. * math.pi / 3.)
            az = eval_angles[(sim_step // THROW_INTERVAL) % 4] if eval_mode else None
            launch_ball(model, data, self._get_ball(model), rng, az = az)

    def is_discontinuity(self, step_idx: int) -> bool:
        return step_idx > 0 and step_idx % THROW_INTERVAL == 0

    def extract_extra_contacts(self, model, data) -> np.ndarray:
        hit, min_d = ball_hit_and_min_d(model, data, self._get_ball(model))
        return np.array([hit, 1. if min_d < 0.16 else 0.], dtype = np.float32)

    def reward(self, c, s, *, actions = None, past_actions = None, **_) -> Tensor:
        min_d = c.ts[..., 6].clamp(min = 0.)
        hit = c.ts[..., 9].clamp(0., 1.)
        threat, miss_d, v_perp = ball_threat(c.ts[..., 0:2], c.ts[..., 3:5], c.lin_xy, min_d)

        stand = torch.sigmoid((c.upright - 0.84) * 18.) * torch.sigmoid((c.trunk_h - 0.095) * 65.)
        up_ok = torch.sigmoid((c.upright - 0.92) * 22.)
        fall = fall_prob(s, min_up = 0.45, min_h = 0.060)

        in_danger = threat * (1. - (miss_d / 0.24).clamp(0., 1.))
        calm = 1. - in_danger

        ang_sq = einsum(c.ang, c.ang, '... d, ... d -> ...')
        dq_sq_mean = reduce(c.dq.square(), '... d -> ...', 'mean')
        foot_flat_mean = reduce(c.foot_flat, '... f -> ...', 'mean')
        head_pen = reduce((c.head_q / 0.25).square(), '... d -> ...', 'mean')
        leg_pen = reduce((c.leg_q / c.leg_stds).square(), '... d -> ...', 'mean')
        xy_drift = c.ts[..., 10:12]
        xy_drift_sq = einsum(xy_drift, xy_drift, '... d, ... d -> ...')

        r_bal = (
            6. * stand
            + 2. * stand * up_ok
            + 1.2 * stand * foot_flat_mean
            + stand * calm * (2. * torch.exp(-c.vxy_sq / 0.006) + 1.2 * torch.exp(-dq_sq_mean / 0.35))
            + 0.8 * stand * torch.exp(-ang_sq / 0.5)
            - 16. * (1. - c.upright).square()
            - 60. * F.relu(0.102 - c.trunk_h).square()
            - 22. * fall
            - 2.2 * head_pen
            - 0.12 * ang_sq
            - 3.8 * calm * c.vxy_sq
            - 0.6 * calm * xy_drift_sq
            - 0.35 * (0.25 + 0.75 * calm) * leg_pen
        )
        r_dodge = (
            -28. * hit
            - 6. * threat * F.relu(0.26 - min_d).square() / (0.26 ** 2)
            + stand * up_ok * threat * (8. * (miss_d / 0.26).clamp(0., 1.) + 2.5 * ((min_d - 0.08) / 0.22).clamp(0., 1.))
            + stand * up_ok * in_danger * 4.5 * (v_perp / 0.22).clamp(0., 1.)
        )
        r_smooth = smooth_penalty(
            c.dq, actions, past_actions,
            w_dq = 0.04 + 0.12 * calm,
            w_da = 1.4 + 1.2 * calm,
            w_d2a = 0.8,
            w_act = 0.03 + 0.18 * calm
        )
        return (r_dodge + r_bal + r_smooth) * 0.25

    def terminate(self, s: Tensor, references = None) -> Tensor:
        ball_hit = s[..., DIM_CORE_STATE + DIM_CMD + 9].clamp(0., 1.)
        return torch.maximum(fall_prob(s, min_up = 0.45, min_h = 0.060), ball_hit)

    def is_converged(self, metrics: dict) -> bool:
        return float(metrics.get('clean_dodge_rate', 0.)) >= 0.875 and float(metrics.get('mean_upright', 0.)) >= 0.95

    def make_eval_metrics(self, episodes: list[dict], _ = None) -> dict:
        clean = sum(1 for ep in episodes if ep['hits'] == 0 and ep['steps'] >= self.horizon) / max(1, len(episodes))
        surv = float(np.mean([ep['steps'] / self.horizon for ep in episodes]))
        mean_up = float(np.mean([ep['mean_up'] for ep in episodes]))
        return dict(
            clean_dodge_rate = round(clean, 3),
            hit_steps = int(sum(ep['hits'] for ep in episodes)),
            throws_per_ep = self.horizon // THROW_INTERVAL,
            surv_frac = round(surv, 3),
            mean_upright = round(mean_up, 3),
            primary_score = round((0.65 * clean + 0.35 * surv) * mean_up, 3)
        )
