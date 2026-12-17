from __future__ import annotations

from einops import einsum, rearrange, reduce
import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F

from train_microduck_skill import (
    GAIT_VX_SCALE,
    GAIT_VY_SCALE,
    GAIT_WZ_SCALE,
    Task,
    alternating_stride,
    fall_prob,
    reset_standing,
    smooth_penalty
)

# task

class GaitTask(Task):
    name = 'gait'
    horizon = 350
    entry_upright_min = 0.80
    cmd_mask = (1., 1., 1., 0.)
    imag_horizon = 20

    def reset_env(self, model, data, rng, *, env_idx: int = 0, eval_mode: bool = False) -> np.ndarray:
        reset_standing(
            model, data, rng,
            eval_mode = eval_mode,
            tilt_noise = 0.12, joint_noise = 0.12, vel_noise = 0.08, ang_noise = 0.6, dz_noise = 0.008
        )

        if eval_mode:
            vx_n, vy_n, wz_n = 0.85, 0., 0.
        elif rng.random() < 0.12:
            vx_n, vy_n, wz_n = 0., 0., 0.
        else:
            vx_n = float(rng.uniform(0.55, 1.)) if rng.random() > 0.25 else 0.85
            vy_n = float(rng.uniform(-0.4, 0.4)) if rng.random() < 0.25 else 0.
            wz_n = float(rng.uniform(-0.65, 0.65)) if rng.random() < 0.45 else 0.

        return np.array([vx_n, vy_n, wz_n, 0.], dtype = np.float32)

    def reward(self, c, s, *, actions = None, past_actions = None, **_) -> Tensor:
        cmd_x = c.cmd[..., 0].clamp(-0.3, 1.) * GAIT_VX_SCALE
        cmd_y = c.cmd[..., 1].clamp(-1., 1.) * GAIT_VY_SCALE
        cmd_w = c.cmd[..., 2].clamp(-1., 1.) * GAIT_WZ_SCALE
        moving = ((cmd_x.abs() + cmd_y.abs() + 0.14 * cmd_w.abs()) / 0.10).clamp(0., 1.)
        still = 1. - moving

        ang_sq = einsum(c.ang, c.ang, '... d, ... d -> ...')
        leg_pen = reduce((c.leg_q / (1.5 * c.leg_stds)).square(), '... d -> ...', 'mean')
        head_pen = reduce((c.head_q / 0.30).square(), '... d -> ...', 'mean')

        r_vel = c.stand * (
            moving * (
                5. * (torch.exp(-(c.vx - cmd_x).square() / 0.025) - torch.exp(-cmd_x.square() / 0.025))
                + 2.2 * torch.tanh(c.vx / 0.4) * torch.sign(cmd_x + 1e-4)
            )
            + still * (2.5 * torch.exp(-c.vxy_sq / 0.008) + torch.exp(-c.ang[..., 2].square() / 0.25))
        )
        r_stab = (
            0.8 * c.stand
            - 5. * (1. - c.upright).square()
            - 40. * F.relu(0.105 - c.trunk_h).square()
            - 3.5 * c.fall
            - 2.5 * (c.ang[..., 2] - cmd_w).square()
            - 2. * (c.vy - cmd_y).square()
            - c.vz.square()
            - 0.10 * ang_sq
            - 0.30 * leg_pen
            - 0.60 * head_pen
        )

        clear, stride = alternating_stride(c.foot_z, clear_h = 0.025)
        foot_vxy = rearrange(c.foot_vxy, '... (f xy) -> ... f xy', f = 2)
        foot_spd_sq = einsum(foot_vxy, foot_vxy, '... f xy, ... f xy -> ... f')
        foot_tilt_sq = reduce((1. - c.foot_flat).square(), '... f -> ...', 'sum')
        stance_slip = einsum(1. - clear, foot_spd_sq, '... f, ... f -> ...')

        r_feet = (
            c.stand * moving * stride
            - 4.5 * foot_tilt_sq
            - 3. * clear[..., 0] * clear[..., 1]
            - 0.8 * stance_slip
        )
        r_smooth = smooth_penalty(c.dq, actions, past_actions, w_dq = 0.025 + 0.05 * still)
        return (r_vel + r_stab + r_feet + r_smooth) * 0.25

    def terminate(self, s: Tensor, references = None) -> Tensor:
        return fall_prob(s)

    def make_eval_metrics(self, episodes: list[dict], _ = None) -> dict:
        mean_x = float(np.mean([ep['x_disp'] for ep in episodes]))
        mean_up = float(np.mean([ep['mean_up'] for ep in episodes]))
        surv = float(np.mean([ep['steps'] / self.horizon for ep in episodes]))
        return dict(
            mean_x_m = round(mean_x, 3),
            surv_frac = round(surv, 3),
            mean_upright = round(mean_up, 3),
            primary_score = round(mean_x * surv * mean_up, 3)
        )
