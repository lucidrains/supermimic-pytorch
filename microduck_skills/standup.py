from __future__ import annotations

from einops import einsum, reduce
import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F

from train_microduck_skill import (
    DIM_CMD,
    EIGHT_BODIES,
    SIT_Z,
    STAND_HEAD_Z,
    STAND_Z,
    Task,
    build_pose_bank,
    ep_mean,
    exists,
    extract_xy_heading,
    reset_pose,
    smooth_penalty,
    xy_stay_reward
)

# helpers

def gaussian(x: Tensor, sigma: float) -> Tensor:
    return (-(x / sigma).square()).exp()

# task

class StandUpTask(Task):
    name = 'standup'
    dim_task_state = 2
    contact_bodies = EIGHT_BODIES

    horizon = 160
    eval_horizon = 250
    imag_horizon = 20
    cmd_mask = (0., 0., 0., 0.)

    warmup_steps = 480
    collect_steps = 32
    wm_updates = 32
    policy_updates = 3
    critic_updates = 6

    ema_decay = 0.98
    actor_lr = 1.2e-4
    init_noise = 0.12
    wm_jacobian_reg = 0.1
    per_env_noise_scale = True
    use_mppi = True
    use_empowerment = True

    EVAL_POSES = ('sitting', 'prone', 'side', 'supine')

    render_grid = (
        (0, 'SITTING'),
        (1, 'PRONE'),
        (2, 'SIDE'),
        (3, 'SUPINE')
    )

    def __init__(self, *, use_empowerment: bool = True):
        self.use_empowerment = bool(use_empowerment)
        self.stage = 0.
        self._bank: dict[str, list[np.ndarray]] | None = None

    def on_progress(self, frac: float):
        self.stage = min(1., frac / 0.4)

    def reset_env(self, model, data, rng, *, env_idx: int = 0, eval_mode: bool = False) -> np.ndarray:
        if not exists(self._bank):
            self._bank = build_pose_bank(model, full = True)

        if eval_mode:
            pose = self.EVAL_POSES[env_idx % 4]
            qpos = self._bank[pose][(env_idx // 4) % len(self._bank[pose])]
        else:
            slots = ('standing',) * 3 + ('rewind',) * 3 + ('crouch',) * 2 + ('sitting',) * 2
            if env_idx < len(slots):
                pose = slots[env_idx]
            else:
                u = rng.random()
                if u < 0.45 - 0.10 * self.stage:
                    pose = 'prone'
                elif u < 0.75 - 0.05 * self.stage:
                    pose = 'side'
                else:
                    pose = 'supine'
            qpos = self._bank[pose][int(rng.integers(0, len(self._bank[pose])))]

        reset_pose(model, data, qpos, rng, eval_mode = eval_mode)
        return np.zeros(DIM_CMD, dtype = np.float32)

    def extract_task_state(self, model, data) -> np.ndarray:
        return extract_xy_heading(data)

    def should_early_terminate(self, env_idx: int, next_state: np.ndarray, *, eval_mode: bool = False) -> bool:
        return (not eval_mode) and env_idx < 3 and (float(-next_state[2]) < 0.70 or float(next_state[37]) < 0.082)

    def reward(self, c, s, *, actions = None, past_actions = None, **_) -> Tensor:
        up = c.upright.clamp(-0.9995, 0.9995)
        tilt = torch.acos(up)

        head_g = torch.sigmoid((c.head_z - 0.14) * 35.)
        lift_g = F.relu(up).square() * head_g
        stand_g = torch.sigmoid((up - 0.88) * 20.) * torch.sigmoid((c.trunk_h - 0.095) * 80.)

        leg_mse = reduce(c.leg_q.square(), '... d -> ...', 'mean')
        head_mse = reduce(c.head_q.square(), '... d -> ...', 'mean')
        dq_mse = reduce(c.dq.square(), '... d -> ...', 'mean')
        foot_flat_sq = reduce(c.foot_flat.square(), '... f -> ...', 'mean')
        ang_xy = c.ang[..., :2]
        ang_xy_sq = einsum(ang_xy, ang_xy, '... d, ... d -> ...')
        ang_sq = einsum(c.ang, c.ang, '... d, ... d -> ...')

        hg = ((c.trunk_h - SIT_Z) / (STAND_Z - SIT_Z)).clamp(0., 1.)
        dz = c.trunk_h - STAND_Z
        dh = c.head_z - STAND_HEAD_Z

        dense = (
            2.5 * up
            - 4. * (1. - up).square()
            + 2.5 * (hg * hg * (3. - 2. * hg)) * head_g * gaussian(tilt, 0.45)
            + 4. * gaussian(dh, 0.055)
            + 2. * gaussian(dh, 0.025)
            - 18. * (dh * dh + 1e-6).sqrt()
            + lift_g * (1.5 * gaussian(dz, 0.04) + 1.5 * gaussian(dz, 0.015))
            - 18. * (dz * dz + 1e-6).sqrt()
            + lift_g * (1.8 * (-leg_mse / 0.25).exp() + (-head_mse / 0.25).exp() + 2.5 * foot_flat_sq)
            + 1.2 * F.relu(c.vz) * torch.sigmoid((0.105 - c.trunk_h) * 80.)
            + 4. * gaussian(dz, 0.045) * gaussian(dh, 0.065) * gaussian(tilt, 0.50) * (-leg_mse / 0.2025).exp()
            + stand_g * (1.5 * (-(c.vxy_sq + c.vz.square()) / 0.15).exp() + (-ang_xy_sq).exp())
            - 0.04 * ang_sq
            - 0.01 * dq_mse
        ) * 0.10

        h_bonus = 0.6 * (c.trunk_h / STAND_Z).clamp(0., 1.) + 1.4 * (c.head_z / STAND_HEAD_Z).clamp(0., 1.)
        foot_lift_sq = reduce(F.relu(c.foot_z - 0.005).square(), '... f -> ...', 'sum')

        overshoot = (
            -20. * F.relu(c.trunk_h - 0.120).square()
            - 10. * F.relu(c.head_z - 0.235).square()
            - stand_g * (0.35 * c.vz.square() + 8. * foot_lift_sq + 1.60 * c.vxy_sq + 0.25 * c.ang[..., 2].square())
            - 0.55 * c.vxy_sq
        )

        r_stay, _ = xy_stay_reward(
            c.ts, 0.15 + 0.85 * stand_g,
            sig_tight = 0.025, sig_wide = 0.20, w_tight = 1.60, w_wide = 0.70, w_pen = 0.65, pen_scale = 0.35
        )
        r_smooth = smooth_penalty(c.dq, actions, past_actions, w_dq = 0., w_da = 0.21, w_d2a = 0.10, w_act = 0.0005)
        return 1.2 * h_bonus + 0.50 * dense + overshoot + r_stay + r_smooth

    def is_converged(self, metrics: dict) -> bool:
        return (
            float(metrics.get('standup_rate', 0.)) >= 1.
            and float(metrics.get('end_upright', 0.)) >= 0.94
            and float(metrics.get('end_h_cm', 0.)) >= 10.8
            and float(metrics.get('end_head_cm', 0.)) >= 20.5
            and float(metrics.get('mean_xy_drift_cm', 999.)) <= 18.
        )

    def make_eval_metrics(self, episodes: list[dict], _ = None) -> dict:
        ok = [1. if (ep['end_up'] >= 0.90 and ep['end_h'] >= 0.098 and ep['end_hd'] >= 0.195) else 0. for ep in episodes]
        rate = float(np.mean(ok))

        end_h = ep_mean(episodes, 'end_h')
        end_hd = ep_mean(episodes, 'end_hd')
        peak_h = ep_mean(episodes, 'peak_h')
        end_up = ep_mean(episodes, 'end_up')
        xy_drift = ep_mean(episodes, 'xy_drift')
        max_xy = ep_mean(episodes, 'max_xy_drift')

        per_pose = {
            f'stand_{pose}': round(float(np.mean([ok[i] for i in range(len(ok)) if i % 4 == pi])), 2)
            for pi, pose in enumerate(self.EVAL_POSES)
            if any(i % 4 == pi for i in range(len(ok)))
        }
        score = (
            3. * rate
            + 0.5 * end_up
            + 0.4 * min(1., end_h / 0.115)
            - 2. * max(0., peak_h - 0.125)
            - 1.8 * xy_drift
            - 0.5 * max_xy
        )
        return dict(
            standup_rate = round(rate, 3),
            end_h_cm = round(end_h * 100., 1),
            end_head_cm = round(end_hd * 100., 1),
            peak_h_cm = round(peak_h * 100., 1),
            end_upright = round(end_up, 3),
            mean_xy_drift_cm = round(xy_drift * 100., 1),
            max_xy_drift_cm = round(max_xy * 100., 1),
            **per_pose,
            primary_score = round(score, 3)
        )
