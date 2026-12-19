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
    STEP_DT,
    TRUNK_BODY,
    WORLD_UP,
    Task,
    alternating_stride,
    ep_mean,
    fall_prob,
    reset_standing,
    rotate_heading,
    smooth_penalty,
    yaw_from_quat
)

# constants

ALIVE_UPRIGHT_MIN = 0.35
ALIVE_HEIGHT_MIN = 0.055

# helpers

def is_fallen(data) -> bool:
    rot = rearrange(data.xmat[TRUNK_BODY], '(i j) -> i j', i = 3)
    upright = float((rot.T @ WORLD_UP)[2])
    trunk_h = float(data.xpos[TRUNK_BODY, 2])
    return upright < ALIVE_UPRIGHT_MIN or trunk_h < ALIVE_HEIGHT_MIN

def gait_reward(
    c,
    cmd_x: Tensor,
    cmd_y: Tensor,
    cmd_w: Tensor,
    *,
    actions = None,
    past_actions = None
) -> Tensor:
    moving = ((cmd_x.abs() + cmd_y.abs() + 0.14 * cmd_w.abs()) / 0.10).clamp(0., 1.)
    still = 1. - moving

    vx_dir = torch.tanh(cmd_x / 0.03)
    vx_prog = torch.minimum(c.vx * vx_dir, cmd_x.abs() + 0.02)

    ang_sq = einsum(c.ang, c.ang, '... d, ... d -> ...')
    leg_pen = reduce((c.leg_q / (1.5 * c.leg_stds)).square(), '... d -> ...', 'mean')
    head_pen = reduce((c.head_q / 0.30).square(), '... d -> ...', 'mean')

    r_vel = c.stand * (
        moving * (
            5. * (torch.exp(-(c.vx - cmd_x).square() / 0.025) - torch.exp(-cmd_x.square() / 0.025))
            + 2.2 * torch.tanh(vx_prog / 0.4) * vx_dir.abs()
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

# task

class GaitTask(Task):
    name = 'gait'
    horizon = 350
    entry_upright_min = 0.80
    cmd_mask = (1., 1., 1., 0.)
    imag_horizon = 20

    BIDIR_FLIP_STEP = 175
    BIDIR_EVAL_CMDS = (
        ( 0.85, 0., 0.),
        (-0.85, 0., 0.),
        ( 0.85, 0., 0.),
        (-0.85, 0., 0.)
    )
    BIDIR_RENDER_GRID = (
        (0, 'FWD (+0.85)'),
        (1, 'BACK (-0.85)'),
        (2, 'FWD->BACK'),
        (3, 'BACK->FWD')
    )

    def __init__(self, *, bidirectional: bool = False):
        self.bidirectional = bool(bidirectional)
        self._eval_stats: dict[int, dict] = {}
        self._env_flip: dict[int, int] = {}

        if self.bidirectional:
            self.render_grid = self.BIDIR_RENDER_GRID

    def reset_env(self, model, data, rng, *, env_idx: int = 0, eval_mode: bool = False) -> np.ndarray:
        reset_standing(
            model, data, rng,
            eval_mode = eval_mode,
            tilt_noise = 0.12, joint_noise = 0.12, vel_noise = 0.08, ang_noise = 0.6, dz_noise = 0.008
        )

        flip_step = -1

        if eval_mode:
            if self.bidirectional:
                mode = env_idx % len(self.BIDIR_EVAL_CMDS)
                vx_n, vy_n, wz_n = self.BIDIR_EVAL_CMDS[mode]
                flip_step = self.BIDIR_FLIP_STEP if mode in (2, 3) else -1
                self._eval_stats[env_idx] = dict(fwd_m = 0., back_m = 0., aligned_m = 0., done = False)
            else:
                vx_n, vy_n, wz_n = 0.85, 0., 0.
        elif rng.random() < 0.12:
            vx_n = vy_n = wz_n = 0.
        else:
            vx_lo = 0.45 if self.bidirectional else 0.55
            vx_mag = float(rng.uniform(vx_lo, 1.)) if rng.random() > 0.25 else 0.85
            vx_sgn = float(rng.choice([-1., 1.])) if self.bidirectional else 1.

            vx_n = vx_sgn * vx_mag
            vy_n = float(rng.uniform(-0.4, 0.4)) if rng.random() < 0.25 else 0.
            wz_n = float(rng.uniform(-0.65, 0.65)) if rng.random() < 0.45 else 0.

            if self.bidirectional and rng.random() < 0.35:
                flip_step = self.BIDIR_FLIP_STEP

        self._env_flip[env_idx] = flip_step
        return np.array([vx_n, vy_n, wz_n, 0.], dtype = np.float32)

    def update_cmd(self, model, data, cmd: np.ndarray, sim_step: int, rng, *, env_idx: int = 0, eval_mode: bool = False) -> np.ndarray:
        if not self.bidirectional:
            return cmd

        if self._env_flip.get(env_idx, -1) == sim_step:
            cmd = cmd.copy()
            cmd[0] = -cmd[0]

        if not eval_mode or env_idx not in self._eval_stats:
            return cmd

        stat = self._eval_stats[env_idx]
        if stat['done']:
            return cmd

        if is_fallen(data):
            stat['done'] = True
            return cmd

        dx = float(rotate_heading(data.qvel[:3], yaw_from_quat(data.qpos[3:7]))[0]) * STEP_DT

        if cmd[0] > 0.05:
            stat['fwd_m'] += dx
            stat['aligned_m'] += dx
        elif cmd[0] < -0.05:
            stat['back_m'] -= dx
            stat['aligned_m'] -= dx

        return cmd

    def is_discontinuity(self, step_idx: int) -> bool:
        return self.bidirectional and step_idx == (self.BIDIR_FLIP_STEP - 1)

    def reward(self, c, s, *, actions = None, past_actions = None, **_) -> Tensor:
        cmd_x = c.cmd[..., 0].clamp(-1., 1.) * GAIT_VX_SCALE
        cmd_y = c.cmd[..., 1].clamp(-1., 1.) * GAIT_VY_SCALE
        cmd_w = c.cmd[..., 2].clamp(-1., 1.) * GAIT_WZ_SCALE
        return gait_reward(c, cmd_x, cmd_y, cmd_w, actions = actions, past_actions = past_actions)

    def terminate(self, s: Tensor, references = None) -> Tensor:
        return fall_prob(s)

    def format_tile(self, env_idx: int, label: str, data, stats: dict) -> tuple[str, tuple[int, int, int]]:
        if not self.bidirectional:
            return super().format_tile(env_idx, label, data, stats)

        stat = self._eval_stats.get(env_idx, dict(fwd_m = 0., back_m = 0.))
        color = (110, 240, 165) if stats['alive'][env_idx] else (255, 110, 100)
        return f'{label} [f={stat["fwd_m"]:.2f}m b={stat["back_m"]:.2f}m]', color

    def make_eval_metrics(self, episodes: list[dict], _ = None) -> dict:
        mean_x = ep_mean(episodes, 'x_disp')
        mean_up = ep_mean(episodes, 'mean_up')
        surv = ep_mean(episodes, 'steps') / self.horizon

        if not self.bidirectional:
            return dict(
                mean_x_m = round(mean_x, 3),
                surv_frac = round(surv, 3),
                mean_upright = round(mean_up, 3),
                primary_score = round(mean_x * surv * mean_up, 3)
            )

        num_episodes = len(episodes)
        empty = dict(fwd_m = 0., back_m = 0., aligned_m = 0.)
        stats = [self._eval_stats.get(i, empty) for i in range(num_episodes)]

        fwd_eps = [stats[i]['fwd_m'] for i in range(num_episodes) if (i % len(self.BIDIR_EVAL_CMDS)) == 0]
        back_eps = [stats[i]['back_m'] for i in range(num_episodes) if (i % len(self.BIDIR_EVAL_CMDS)) == 1]

        mean_fwd = float(np.mean(fwd_eps)) if fwd_eps else float(np.mean([s['fwd_m'] for s in stats]))
        mean_back = float(np.mean(back_eps)) if back_eps else float(np.mean([s['back_m'] for s in stats]))
        mean_aligned = float(np.mean([s['aligned_m'] for s in stats]))

        return dict(
            mean_fwd_m = round(mean_fwd, 3),
            mean_back_m = round(mean_back, 3),
            mean_aligned_m = round(mean_aligned, 3),
            surv_frac = round(surv, 3),
            mean_upright = round(mean_up, 3),
            primary_score = round(min(max(0., mean_fwd), max(0., mean_back)) * surv * mean_up, 3)
        )
