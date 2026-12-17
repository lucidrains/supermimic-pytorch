from __future__ import annotations

import math

from einops import einsum, reduce
import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F

from train_microduck_skill import (
    SPIN_WZ_SCALE,
    Task,
    alternating_stride,
    extract_xy_heading,
    fall_prob,
    reset_standing,
    smooth_penalty,
    xy_stay_reward
)

# task

class SpinTask(Task):
    name = 'spin'
    dim_task_state = 2
    horizon = 300
    imag_horizon = 20
    entry_upright_min = 0.80
    cmd_mask = (1., 0., 0., 0.)

    EVAL_CMDS = (1., -1., 0.6, -0.6)

    render_grid = (
        (0, 'CCW (+1.0)'),
        (1, 'CW (-1.0)'),
        (2, 'CCW (+0.6)'),
        (3, 'CW (-0.6)')
    )

    def format_tile(self, env_idx: int, label: str, data, stats: dict) -> tuple[str, tuple[int, int, int]]:
        turns = stats['yaw_accum'][env_idx] / (2. * math.pi)
        drift_cm = stats['xy_drift'][env_idx] * 100.
        color = (110, 240, 165) if stats['alive'][env_idx] else (255, 110, 100)
        return f'{label} [{turns:.2f}t d={drift_cm:.0f}cm]', color

    def reset_env(self, model, data, rng, *, env_idx: int = 0, eval_mode: bool = False) -> np.ndarray:
        reset_standing(model, data, rng, eval_mode = eval_mode)

        if eval_mode:
            wz = self.EVAL_CMDS[env_idx % len(self.EVAL_CMDS)]
        elif rng.random() < 0.20:
            wz = 0.
        else:
            wz = float(rng.choice([-1., 1.]) * rng.uniform(0.45, 1.))

        return np.array([wz, 0., 0., 0.], dtype = np.float32)

    def extract_task_state(self, model, data) -> np.ndarray:
        return extract_xy_heading(data)

    def reward(self, c, s, *, actions = None, past_actions = None, **_) -> Tensor:
        target_wz = c.cmd[..., 0].clamp(-1., 1.) * SPIN_WZ_SCALE
        spinning = (target_wz.abs() / 0.35).clamp(0., 1.)
        still = 1. - spinning
        wz = c.ang[..., 2]

        r_stay, xy_sq = xy_stay_reward(
            c.ts, c.stand,
            sig_tight = 0.0025, sig_wide = 0.02, w_tight = 3.5, w_wide = 1.5, w_pen = 3.5, pen_scale = 0.06
        )
        on_spot = torch.exp(-xy_sq / 0.015)

        ang_xy = c.ang[..., :2]
        ang_xy_sq = einsum(ang_xy, ang_xy, '... d, ... d -> ...')
        leg_pen = reduce((c.leg_q / (1.5 * c.leg_stds)).square(), '... d -> ...', 'mean')
        head_pen = reduce((c.head_q / 0.35).square(), '... d -> ...', 'mean')
        foot_tilt_sq = reduce((1. - c.foot_flat).square(), '... f -> ...', 'sum')

        r_yaw = c.stand * (
            spinning * (0.35 + 0.65 * on_spot) * (
                5.5 * torch.exp(-(wz - target_wz).square() / 0.65)
                + 2.5 * torch.tanh(wz * target_wz.sign() / 1.5)
            )
            + still * (4. * torch.exp(-wz.square() / 0.08) + 2. * torch.exp(-c.vxy_sq / 0.008))
        )
        r_place = (
            c.stand
            - 6. * (1. - c.upright).square()
            - 45. * F.relu(0.105 - c.trunk_h).square()
            - 4. * c.fall
            - 6. * c.vxy_sq
            - 1.5 * c.vz.square()
            - 0.15 * ang_xy_sq
            - 0.25 * leg_pen
            - 0.50 * head_pen
        )

        clear, stride = alternating_stride(c.foot_z, clear_h = 0.020, w_sustained = 3.5, w_min = 2.5, w_sym = 2.)
        r_step = c.stand * spinning * stride - 4. * foot_tilt_sq - 3. * clear[..., 0] * clear[..., 1]
        r_smooth = smooth_penalty(c.dq, actions, past_actions, w_dq = 0.025 + 0.05 * still, w_da = 3., w_d2a = 1.5)
        return (r_yaw + r_stay + r_place + r_step + r_smooth) * 0.25

    def terminate(self, s: Tensor, references = None) -> Tensor:
        return fall_prob(s)

    def is_converged(self, metrics: dict) -> bool:
        return (
            float(metrics.get('mean_turns', 0.)) >= 1.50
            and float(metrics.get('surv_frac', 0.)) >= 1.
            and float(metrics.get('mean_upright', 0.)) >= 0.97
            and float(metrics.get('max_xy_drift_cm', 999.)) <= 8.
        )

    def make_eval_metrics(self, episodes: list[dict], _ = None) -> dict:
        turns = float(np.mean([ep['yaw_turns'] for ep in episodes]))
        surv = float(np.mean([ep['steps'] / self.horizon for ep in episodes]))
        mean_up = float(np.mean([ep['mean_up'] for ep in episodes]))
        xy_drift = float(np.mean([ep['xy_drift'] for ep in episodes]))
        max_xy = float(np.mean([ep['max_xy_drift'] for ep in episodes]))
        score = turns * surv * mean_up * math.exp(-3. * max_xy) - 1.5 * xy_drift

        return dict(
            mean_turns = round(turns, 2),
            mean_xy_drift_cm = round(xy_drift * 100., 1),
            max_xy_drift_cm = round(max_xy * 100., 1),
            surv_frac = round(surv, 3),
            mean_upright = round(mean_up, 3),
            primary_score = round(score, 3)
        )
