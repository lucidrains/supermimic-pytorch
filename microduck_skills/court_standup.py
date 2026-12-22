from __future__ import annotations

import math

from einops import einsum, reduce
import mujoco
import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F

from microduck_skills.court import (
    DIM_COURT_STATE,
    GOAL_HALF_Y,
    NUM_COURT_OPPONENTS,
    PITCH_HALF_X,
    PITCH_HALF_Y,
    CourtManager,
    RandomPush,
    add_soccer_court
)
from microduck_skills.standup import StandUpTask
from train_microduck_skill import (
    DIM_CMD,
    NUM_JOINTS,
    TRUNK_BODY,
    build_pose_bank,
    ep_mean,
    euler_to_quat,
    exists,
    reset_pose,
    rotate_heading,
    yaw_from_quat
)

# task

class CourtStandUpTask(StandUpTask):
    """Walled-court standup under wall pins, corners, dogpile ragdolls, stumbles, and shoves."""

    name = 'court_standup'
    dim_task_state = 2 + DIM_COURT_STATE
    extra_contact_names = ('wall_hit', 'duck_hit')
    use_vision = False
    use_stereo_vision = False
    horizon = 160
    eval_horizon = 200
    use_empowerment = False
    actor_lr = 1.8e-4
    init_noise = 0.14

    render_grid = (
        (0, 'WALL-PIN PRONE'),
        (1, 'CORNER SIDE'),
        (2, 'DOGPILE SUPINE'),
        (3, 'GOALPOST TUMBLE')
    )

    EVAL_COURT_SETUPS = (
        ('prone',  0.,                 PITCH_HALF_Y - 0.105, math.pi / 2., ( 0.00, -0.12), 0, False),
        ('side',   PITCH_HALF_X - 0.175, PITCH_HALF_Y - 0.175, 0.78,       (-0.10, -0.10), 0, False),
        ('supine', 0.,                 0.,                   0.00,         ( 0.00,  0.00), 2, False),
        ('prone',  PITCH_HALF_X - 0.115, GOAL_HALF_Y - 0.04, 0.25,         (-0.12, -0.04), 0, True)
    )

    def __init__(self, *, push_scale: float = 0.45, adv_push_prob: float = 0.50):
        super().__init__(use_empowerment = False)
        self._court = CourtManager(patrol_speed = 0.)
        self._push = RandomPush(scale = push_scale, adv_prob = adv_push_prob)
        self._push.progress = 0.25
        self._tumble = 0.35
        self._xy0: dict[int, np.ndarray] = {}
        self._data_to_env: dict[int, int] = {}

    def on_progress(self, frac: float):
        super().on_progress(frac)
        self._push.progress = 0.25 + 0.75 * float(np.clip(frac / 0.65, 0., 1.))
        self._tumble = 0.35 + 0.65 * float(np.clip(frac / 0.55, 0., 1.))

    def should_early_terminate(self, env_idx: int, next_state: np.ndarray, *, eval_mode: bool = False) -> bool:
        return False

    def build_spec(self, spec: mujoco.MjSpec):
        add_soccer_court(spec, num_opponents = NUM_COURT_OPPONENTS, include_ball = False, num_ragdolls = 2)

    def _place_ragdolls(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        rng,
        tx: float,
        ty: float,
        *,
        eval_mode: bool,
        num_active: int = 0
    ) -> list[tuple[float, float]]:
        placed = []
        eval_ragdolls = (
            ( 0.185,  0.05,  1.48,  0.20,  0.6, -0.05, -0.02),
            (-0.195, -0.06, -1.48, -0.25, -2.2,  0.04,  0.02)
        )

        for ri, (_, qa, da) in enumerate(self._court.handles(model).ragdolls):
            if ri >= num_active:
                data.qpos[qa : qa + 7] = [20. + 1.5 * ri, 20., 0.08, 1., 0., 0., 0.]
                data.qvel[da : da + 6] = 0.
                continue

            if eval_mode:
                ox, oy, roll, pitch, yaw, vx, vy = eval_ragdolls[ri % 2]
            else:
                ang = float(rng.uniform(-math.pi, math.pi)) + ri * math.pi
                rad = float(rng.uniform(0.175, 0.245))
                ox, oy = rad * math.cos(ang), rad * math.sin(ang)
                roll = float(rng.choice([-1., 1.]) * rng.uniform(1.20, 1.55))
                pitch = float(rng.uniform(-0.35, 0.35))
                yaw = float(rng.uniform(-math.pi, math.pi))
                vx = vy = 0.

            rx = float(np.clip(tx + ox, -(PITCH_HALF_X - 0.14), PITCH_HALF_X - 0.14))
            ry = float(np.clip(ty + oy, -(PITCH_HALF_Y - 0.14), PITCH_HALF_Y - 0.14))
            data.qpos[qa : qa + 3] = [rx, ry, 0.072]
            data.qpos[qa + 3 : qa + 7] = euler_to_quat(roll, pitch, yaw)
            data.qvel[da : da + 6] = [vx, vy, 0., 0., 0., 0.]
            placed.append((rx, ry))

        return placed

    def _sample_train_pose(self, rng) -> str:
        u = rng.random()
        if u < 0.06:
            return 'standing'
        if u < 0.16:
            return 'rewind'
        if u < 0.28:
            return 'sitting' if rng.random() < 0.75 else 'crouch'
        if u < 0.52:
            return 'prone'
        if u < 0.76:
            return 'side'
        return 'supine'

    def reset_env(self, model, data, rng, *, env_idx: int = 0, eval_mode: bool = False) -> np.ndarray:
        if not exists(self._bank):
            self._bank = build_pose_bank(model, full = True)

        self._place_ragdolls(model, data, rng, 0., 0., eval_mode = eval_mode, num_active = 0)
        inward = np.zeros(2, dtype = np.float64)
        rag_avoid: list[tuple[float, float]] = []

        if eval_mode:
            if env_idx < 4:
                pose, x0, y0, yaw0, inw, num_rag, tumble = self.EVAL_COURT_SETUPS[env_idx]
                reset_pose(model, data, self._bank[pose][0], rng, eval_mode = True)
                self._court.place_duck(model, data, rng, eval_mode = True, env_idx = env_idx, fixed = (x0, y0, yaw0))
                inward[:] = inw
                if num_rag > 0:
                    rag_avoid = self._place_ragdolls(model, data, rng, x0, y0, eval_mode = True, num_active = num_rag)
                if tumble:
                    data.qvel[0], data.qvel[1] = 0.16, 0.12
                    data.qvel[3], data.qvel[4] = 1.8, -1.6
            else:
                pose = self.EVAL_POSES[env_idx % 4]
                bank_pose = self._bank[pose][(env_idx // 4) % len(self._bank[pose])]
                reset_pose(model, data, bank_pose, rng, eval_mode = True)
                open_xy = ((0., 0.), (-0.30, 0.12), (0.35, -0.22), (-0.15, -0.15))
                data.qpos[0], data.qpos[1] = open_xy[(env_idx - 4) % 4]

            self._push.reset(data, rng, env_idx = env_idx, eval_mode = True)
            push_state = self._push._state[env_idx]
            push_state['next_force'], push_state['next_imp'] = (58 + env_idx * 4, 122 + env_idx * 4) if env_idx < 4 else (9999, 9999)
        else:
            pose = self._sample_train_pose(rng)
            is_dyn = pose != 'standing' and rng.random() < 0.65
            bank_pose = self._bank[pose][int(rng.integers(0, len(self._bank[pose])))]
            reset_pose(
                model, data, bank_pose, rng,
                eval_mode = False,
                joint_noise = 0.26 if is_dyn else 0.10,
                vel_noise = 0.08
            )

            if is_dyn:
                ts = self._tumble
                data.qvel[:3] = [rng.uniform(-0.40, 0.40) * ts, rng.uniform(-0.40, 0.40) * ts, rng.uniform(-0.12, 0.22) * ts]
                data.qvel[3:6] = [rng.uniform(-3., 3.) * ts, rng.uniform(-3., 3.) * ts, rng.uniform(-2.4, 2.4) * ts]
                data.qvel[6 : 6 + NUM_JOINTS] = rng.uniform(-1.4, 1.4, size = NUM_JOINTS) * ts

            u_court = rng.random()
            if u_court < 0.20:
                sx, sy = float(rng.choice([-1., 1.])), float(rng.choice([-1., 1.]))
                if rng.random() < 0.5:
                    x0 = float(rng.uniform(-(PITCH_HALF_X - 0.18), PITCH_HALF_X - 0.18))
                    y0 = sy * (PITCH_HALF_Y - float(rng.uniform(0.11, 0.165)))
                else:
                    x0 = sx * (PITCH_HALF_X - float(rng.uniform(0.11, 0.175)))
                    y0 = sy * (PITCH_HALF_Y - float(rng.uniform(0.16, 0.24)))
                inward[:] = [-0.08 * sx, -0.08 * sy]
            elif u_court < 0.35:
                x0 = float(rng.uniform(-0.48, 0.48))
                y0 = float(rng.uniform(-0.34, 0.34))
                rag_avoid = self._place_ragdolls(model, data, rng, x0, y0, eval_mode = False, num_active = 1)
            else:
                x0 = float(rng.uniform(-0.54, 0.54))
                y0 = float(rng.uniform(-0.38, 0.38))

            yaw0 = 0. if pose == 'standing' else float(rng.uniform(-math.pi, math.pi))
            self._court.place_duck(model, data, rng, eval_mode = False, env_idx = env_idx, fixed = (x0, y0, yaw0))
            self._push.reset(data, rng, env_idx = env_idx, eval_mode = False)
            if rng.random() < 0.25:
                self._push._state[env_idx]['next_force'] = 9999
                self._push._state[env_idx]['next_imp'] = 9999

        jnt_lo, jnt_hi = model.jnt_range[1:15, 0], model.jnt_range[1:15, 1]
        data.qpos[7:21] = np.clip(data.qpos[7:21], jnt_lo + 0.02, jnt_hi - 0.02)
        data.ctrl[:NUM_JOINTS] = data.qpos[7:21].copy()
        mujoco.mj_forward(model, data)

        self._xy0[env_idx] = data.xpos[TRUNK_BODY, :2].copy() + inward
        self._data_to_env[id(data)] = env_idx
        self._court.reset_opponents(
            model, data, rng,
            env_idx = env_idx, eval_mode = eval_mode, avoid_xy = rag_avoid, min_clear = 0.28
        )
        return np.zeros(DIM_CMD, dtype = np.float32)

    def step_sim(self, model, data, sim_step: int, rng, *, env_idx: int = 0, eval_mode: bool = False):
        if sim_step < 25 or (eval_mode and sim_step >= 140):
            data.xfrc_applied[TRUNK_BODY, :] = 0.
            data.qfrc_applied[:] = 0.
            return
        self._push.step(data, sim_step, rng, env_idx = env_idx, eval_mode = eval_mode, mult = 0.80, model = model)

    def extract_task_state(self, model, data) -> np.ndarray:
        xy0 = self._xy0.get(self._data_to_env.get(id(data), 0), np.zeros(2, dtype = np.float64))
        xy_heading = rotate_heading(data.xpos[TRUNK_BODY, :2] - xy0, yaw_from_quat(data.qpos[3:7])).astype(np.float32)
        return np.concatenate([xy_heading, self._court.query(model, data)])

    def extract_extra_contacts(self, model, data) -> np.ndarray:
        court = self._court.query(model, data)
        return np.array([court[0], court[1]], dtype = np.float32)

    def reward(self, c, s, *, actions = None, past_actions = None, **_) -> Tensor:
        base_r = super().reward(c, s, actions = actions, past_actions = past_actions)
        court = c.ts[..., 2 : 2 + DIM_COURT_STATE]
        up = c.upright.clamp(-0.9995, 0.9995)

        ang_xy = c.ang[..., :2]
        ang_xy_sq = einsum(ang_xy, ang_xy, '... d, ... d -> ...')
        foot_flat_mean = reduce(c.foot_flat, '... f -> ...', 'mean')

        stand_g = torch.sigmoid((up - 0.88) * 20.) * torch.sigmoid((c.trunk_h - 0.095) * 80.)
        full_g = (
            torch.sigmoid((up - 0.90) * 22.)
            * torch.sigmoid((c.trunk_h - 0.102) * 80.)
            * torch.sigmoid((c.head_z - 0.195) * 40.)
        )

        r_fast = (
            0.70 * stand_g
            + 0.30 * F.relu(up - 0.50) * torch.sigmoid((c.trunk_h - 0.085) * 45.)
            - 0.18 * stand_g * ang_xy_sq
        )
        r_col = stand_g * (-0.20 * court[..., 1].clamp(0., 1.) - 0.12 * court[..., 0].clamp(0., 1.))
        r_exit = (
            0.95 * full_g
            + 0.40 * full_g * torch.exp(-ang_xy_sq / 0.45) * torch.exp(-c.vxy_sq / 0.03) * foot_flat_mean
        )
        return base_r + r_fast + r_col + r_exit

    def make_eval_metrics(self, episodes: list[dict], _ = None) -> dict:
        ok = [1. if (ep['end_up'] >= 0.90 and ep['end_h'] >= 0.098 and ep['end_hd'] >= 0.195) else 0. for ep in episodes]
        rate = float(np.mean(ok))
        hard_rate = float(np.mean(ok[:4])) if len(ok) >= 4 else rate

        mean_up = ep_mean(episodes, 'mean_up')
        end_h = ep_mean(episodes, 'end_h')
        peak_h = ep_mean(episodes, 'peak_h')
        end_up = ep_mean(episodes, 'end_up')
        xy_drift = ep_mean(episodes, 'xy_drift')
        max_xy = ep_mean(episodes, 'max_xy_drift')

        score = (
            3.2 * rate
            + 1.8 * mean_up
            + 0.6 * end_up
            + 0.4 * min(1., end_h / 0.115)
            - 2. * max(0., peak_h - 0.125)
            - 1.6 * xy_drift
            - 0.45 * max_xy
        )
        return dict(
            standup_rate = round(rate, 3),
            hard_court_rate = round(hard_rate, 3),
            mean_upright = round(mean_up, 3),
            end_upright = round(end_up, 3),
            end_h_cm = round(end_h * 100., 1),
            primary_score = round(score, 3)
        )
