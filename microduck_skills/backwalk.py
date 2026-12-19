from __future__ import annotations

import math

import mujoco
import numpy as np
from torch import Tensor

from microduck_skills.gait import gait_reward, is_fallen
from train_microduck_skill import (
    GAIT_VX_SCALE,
    GAIT_VY_SCALE,
    GAIT_WZ_SCALE,
    STEP_DT,
    Task,
    ep_mean,
    exists,
    fall_prob,
    reset_standing,
    rotate_heading,
    yaw_from_quat
)

# helpers

def geom_id(model: mujoco.MjModel, name: str) -> int:
    return int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name))

def empty_eval_stat(
    back_m: float = 0.,
    *,
    is_still: bool = False,
    steps: int = 0,
    flat_sum: float = 0.
) -> dict:
    return dict(
        back_m = back_m,
        vx_err = 0.,
        wz_err = 0.,
        steps = steps,
        flat_sum = flat_sum,
        left_steps = 0,
        right_steps = 0,
        prev_contacts = (True, True),
        is_still = is_still,
        done = False
    )

# task

class BackwalkTask(Task):
    name = 'backwalk'
    horizon = 350
    entry_upright_min = 0.80
    cmd_mask = (1., 1., 1., 0.)
    imag_horizon = 20

    EVAL_CMDS = (
        (-0.85, 0.,  0.00),
        (-0.55, 0.,  0.00),
        (-0.75, 0.,  0.55),
        (-0.75, 0., -0.55),
        (-0.85, 0.,  0.00),
        ( 0.00, 0.,  0.00),
        (-0.75, 0.,  0.55),
        (-0.75, 0., -0.55)
    )

    render_grid = (
        (0, 'BACK (-0.85)'),
        (1, 'SLOW (-0.55)'),
        (2, 'CURVE-L'),
        (3, 'CURVE-R')
    )

    def __init__(self):
        self._eval_stats: dict[int, dict] = {}
        self._foot_handles: tuple[int, int, int] | None = None

    def _handles(self, model: mujoco.MjModel) -> tuple[int, int, int]:
        if not exists(self._foot_handles):
            self._foot_handles = (
                geom_id(model, 'floor'),
                geom_id(model, 'left_foot_collision'),
                geom_id(model, 'right_foot_collision')
            )
        return self._foot_handles

    def _foot_contacts(self, model: mujoco.MjModel, data: mujoco.MjData) -> tuple[bool, bool]:
        floor_geom, left_geom, right_geom = self._handles(model)
        left_contact = right_contact = False

        for ci in range(data.ncon):
            g1, g2 = int(data.contact[ci].geom1), int(data.contact[ci].geom2)
            if floor_geom not in (g1, g2):
                continue

            other = g2 if g1 == floor_geom else g1
            left_contact |= (other == left_geom)
            right_contact |= (other == right_geom)

        return left_contact, right_contact

    def reset_env(self, model, data, rng, *, env_idx: int = 0, eval_mode: bool = False) -> np.ndarray:
        reset_standing(
            model, data, rng,
            eval_mode = eval_mode,
            tilt_noise = 0.12, joint_noise = 0.12, vel_noise = 0.08, ang_noise = 0.6, dz_noise = 0.008
        )

        if eval_mode:
            vx_n, vy_n, wz_n = self.EVAL_CMDS[env_idx % len(self.EVAL_CMDS)]
            is_still = abs(vx_n) < 0.05 and abs(vy_n) < 0.05 and abs(wz_n) < 0.05
            self._eval_stats[env_idx] = empty_eval_stat(is_still = is_still)
        elif rng.random() < 0.15:
            vx_n = vy_n = wz_n = 0.
        else:
            vx_n = float(rng.uniform(-1., -0.45)) if rng.random() > 0.25 else -0.85
            vy_n = float(rng.uniform(-0.4, 0.4)) if rng.random() < 0.25 else 0.
            wz_n = float(rng.uniform(-0.65, 0.65)) if rng.random() < 0.45 else 0.

        return np.array([vx_n, vy_n, wz_n, 0.], dtype = np.float32)

    def update_cmd(self, model, data, cmd: np.ndarray, sim_step: int, rng, *, env_idx: int = 0, eval_mode: bool = False) -> np.ndarray:
        if not eval_mode or env_idx not in self._eval_stats:
            return cmd

        stat = self._eval_stats[env_idx]
        if stat['done']:
            return cmd

        if is_fallen(data):
            stat['done'] = True
            return cmd

        vx = float(rotate_heading(data.qvel[:3], yaw_from_quat(data.qpos[3:7]))[0])
        wz = float(data.qvel[5])

        stat['back_m'] -= vx * STEP_DT
        stat['vx_err'] += abs(vx - float(cmd[0]) * GAIT_VX_SCALE)
        stat['wz_err'] += abs(wz - float(cmd[2]) * GAIT_WZ_SCALE)
        stat['steps'] += 1

        _, left_geom, right_geom = self._handles(model)
        flat_left = max(0., float(data.geom_xmat[left_geom, 6]))
        flat_right = max(0., float(data.geom_xmat[right_geom, 6]))
        stat['flat_sum'] += 0.5 * (flat_left + flat_right)

        left_contact, right_contact = self._foot_contacts(model, data)
        prev_left, prev_right = stat['prev_contacts']

        stat['left_steps'] += int(left_contact and not prev_left)
        stat['right_steps'] += int(right_contact and not prev_right)
        stat['prev_contacts'] = (left_contact, right_contact)
        return cmd

    def reward(self, c, s, *, actions = None, past_actions = None, **_) -> Tensor:
        cmd_x = c.cmd[..., 0].clamp(-1., 0.) * GAIT_VX_SCALE
        cmd_y = c.cmd[..., 1].clamp(-1., 1.) * GAIT_VY_SCALE
        cmd_w = c.cmd[..., 2].clamp(-1., 1.) * GAIT_WZ_SCALE
        return gait_reward(c, cmd_x, cmd_y, cmd_w, actions = actions, past_actions = past_actions)

    def terminate(self, s: Tensor, references = None) -> Tensor:
        return fall_prob(s)

    def format_tile(self, env_idx: int, label: str, data, stats: dict) -> tuple[str, tuple[int, int, int]]:
        stat = self._eval_stats.get(env_idx, empty_eval_stat())
        color = (110, 240, 165) if stats['alive'][env_idx] else (255, 110, 100)
        return f'{label} [b={stat["back_m"]:.2f}m L{stat["left_steps"]}/R{stat["right_steps"]}]', color

    def is_converged(self, metrics: dict) -> bool:
        return (
            float(metrics.get('mean_back_m', 0.)) >= 0.75
            and float(metrics.get('vx_err', 999.)) <= 0.045
            and float(metrics.get('wz_err', 999.)) <= 0.25
            and float(metrics.get('surv_frac', 0.)) >= 1.
            and float(metrics.get('mean_upright', 0.)) >= 0.98
            and float(metrics.get('mean_flat', 0.)) >= 0.92
            and float(metrics.get('min_foot_steps', 0.)) >= 10.
        )

    def make_eval_metrics(self, episodes: list[dict], _ = None) -> dict:
        num_episodes = len(episodes)
        mean_x = ep_mean(episodes, 'x_disp')
        mean_up = ep_mean(episodes, 'mean_up')
        surv = ep_mean(episodes, 'steps') / self.horizon

        stats = [
            self._eval_stats.get(i, empty_eval_stat(back_m = -episodes[i]['x_disp'], steps = 1, flat_sum = 1.))
            for i in range(num_episodes)
        ]
        walk = [s for s in stats if not s['is_still']] or stats

        mean_back = float(np.mean([s['back_m'] for s in walk]))
        straight_idx = [i for i in range(num_episodes) if (i % len(self.EVAL_CMDS)) in (0, 1, 4)]
        straight_back = float(np.mean([-episodes[i]['x_disp'] for i in straight_idx])) if straight_idx else mean_back

        mean_vx_err = float(np.mean([s['vx_err'] / max(1, s['steps']) for s in stats]))
        mean_wz_err = float(np.mean([s['wz_err'] / max(1, s['steps']) for s in stats]))
        mean_flat = float(np.mean([s['flat_sum'] / max(1, s['steps']) for s in stats]))

        left_steps = float(np.mean([s['left_steps'] for s in walk]))
        right_steps = float(np.mean([s['right_steps'] for s in walk]))
        min_steps = float(np.mean([min(s['left_steps'], s['right_steps']) for s in walk]))

        track = math.exp(-mean_vx_err / 0.08) * math.exp(-mean_wz_err / 0.60)
        score = min(1.15, max(0., mean_back)) * surv * mean_up * mean_flat * track

        return dict(
            mean_back_m = round(mean_back, 3),
            straight_back_m = round(straight_back, 3),
            mean_x_m = round(mean_x, 3),
            vx_err = round(mean_vx_err, 3),
            wz_err = round(mean_wz_err, 3),
            surv_frac = round(surv, 3),
            mean_upright = round(mean_up, 3),
            mean_flat = round(mean_flat, 3),
            left_steps = round(left_steps, 1),
            right_steps = round(right_steps, 1),
            min_foot_steps = round(min_steps, 1),
            primary_score = round(score, 3)
        )
