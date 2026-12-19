# /// script
# requires-python = ">= 3.10"
# dependencies = [
#     "supermimic-pytorch>=0.3.1",
#     "memmap-replay-buffer>=0.3.0",
#     "mujoco>=3.2",
#     "ema-pytorch>=0.8.3",
#     "einops>=0.8.1",
#     "x-mlps-pytorch>=0.6.14",
#     "fire",
#     "imageio",
#     "imageio-ffmpeg",
#     "matplotlib",
#     "numpy",
#     "pillow",
# ]
# ///

"""
Train a bipedal walking gait on Pollen Robotics' MicroDuck from scratch with SuperMimic.
Zero gait priors: no CPG, no phase clock, no Raibert heuristic, no reference mocap,
and no privileged root velocity in the deployable actor.

Pass --use_contact_aux to enable 2-foot anticipatory contact prediction (0.40s lookahead):
    uv run train_microduck.py --use_contact_aux

Pass --backwards (or --cmd_x -0.15) to train a backward walking gait:
    uv run train_microduck.py --backwards --use_contact_aux
"""

from __future__ import annotations

import os
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')

import json
import math
import subprocess
import time
from pathlib import Path

import fire
import imageio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mujoco
import numpy as np

import torch
import torch.nn.functional as F
from torch import Tensor, as_tensor, cat
from torch.nn import Module, SiLU, init
from torch.nn.utils import clip_grad_norm_, clip_grad_value_
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from einops import einsum, rearrange, reduce, repeat
from ema_pytorch import EMA
from memmap_replay_buffer import StreamReplayBuffer
from torch_einops_utils import frozen, pad_right_at_dim, safe_cat, temp_eval
from torch_einops_utils.shape import size
from x_mlps_pytorch.normed_mlp import MLP as NormedMLP

from supermimic_pytorch import AnticipatoryContactHead, Critic, HistoryWindow, SuperMimic, WorldModel, WorldModelTrainer

# physics constants (matching pollen-robotics/microduck_rl)

CONTROL_HZ = 50
N_SUBSTEPS = 5
PHYSICS_DT = 1. / (CONTROL_HZ * N_SUBSTEPS)
STEP_DT = PHYSICS_DT * N_SUBSTEPS
ACTION_SCALE = 0.5
KP_MULT = 3.0
KV = 0.1

COMMAND_DEFAULT = (0.15, 0.0)
POSE_STDS = np.array([
    0.30, 0.05, 0.40, 0.40, 0.25,
    0.35, 0.35, 0.35, 0.35,
    0.30, 0.05, 0.40, 0.40, 0.25,
], dtype = np.float32)
LEG_MASK = np.array([True] * 5 + [False] * 4 + [True] * 5, dtype = bool)

TRUNK_BODY = 1
NUM_JOINTS = 14
NUM_FEET = 2
FEET = ('left', 'right')
WORLD_UP = np.array([0., 0., 1.], dtype = np.float64)

# 46-d state: [g(3), ang(3), q_rel(14), dq(14) | vx,vy,vz(3), trunk_h(1), foot_min_z(2), foot_flat(2), foot_vxy(4)]
# first 34 dims = deployable proprioception (no velocity, no clock, no CPG)

DIM_PROPRIO = 34
DIM_STATE = 46

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def command_sign(cmd_x: float, eps: float = 1e-6) -> float:
    if cmd_x < -eps:
        return -1.
    if cmd_x > eps:
        return 1.
    return 0.

def select_device(device_str: str | None = None) -> torch.device:
    if exists(device_str):
        return torch.device(device_str)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')

def ensure_microduck_mjcf() -> Path:
    here = Path(__file__).resolve().parent
    rel = Path('microduck_rl/src/mjlab_microduck/robot/microduck/scene_walk.xml')
    for root in (here, here.parent, Path.home() / 'dl'):
        if (root / rel).exists():
            return root / rel

    target = here.parent / 'microduck_rl'
    subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/pollen-robotics/microduck_rl', str(target)], check = True)
    return here.parent / rel

def build_microduck_model(mjcf_path: Path) -> mujoco.MjModel:
    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    model.opt.timestep = PHYSICS_DT
    model.actuator_gainprm[:, 0] *= KP_MULT
    model.actuator_biasprm[:, 1] = -model.actuator_gainprm[:, 0]
    model.actuator_biasprm[:, 2] = -KV
    return model

# parallel MuJoCo environments

class MicroDuckEnvs:
    def __init__(self, model: mujoco.MjModel, num_envs = 16, horizon = 400, seed = 0, reset_noise_scale = 1.0):
        self.model = model
        self.num_envs = num_envs
        self.horizon = horizon
        self.reset_noise_scale = float(reset_noise_scale)

        stand = model.key('STAND')
        self.home_qpos = stand.qpos.copy()
        self.home_ctrl = stand.ctrl.copy()
        self.foot_geoms = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f'{s}_foot_collision') for s in FEET], dtype = np.int64)
        self.foot_sizes = model.geom_size[self.foot_geoms].copy()
        self.foot_bodies = np.array([model.geom_bodyid[g] for g in self.foot_geoms], dtype = np.int64)
        self.non_foot_bodies = np.array([i for i in range(model.nbody) if i not in self.foot_bodies and i != 0], dtype = np.int64)

        self.datas = [mujoco.MjData(model) for _ in range(num_envs)]
        self.rngs = [np.random.default_rng(seed + i) for i in range(num_envs)]
        self.steps = np.zeros(num_envs, dtype = np.int64)
        self.states = np.zeros((num_envs, DIM_STATE), dtype = np.float32)
        self.contacts = np.zeros((num_envs, NUM_FEET), dtype = np.float32)
        self._vel_buf = np.zeros(6, dtype = np.float64)
        self.reset_all()

    def _foot_contacts(self, d: mujoco.MjData) -> np.ndarray:
        c = np.zeros(NUM_FEET, dtype = np.float32)
        fg0, fg1 = int(self.foot_geoms[0]), int(self.foot_geoms[1])
        for ci in range(d.ncon):
            g1, g2 = d.contact[ci].geom1, d.contact[ci].geom2
            if g1 == fg0 or g2 == fg0: c[0] = 1.0
            if g1 == fg1 or g2 == fg1: c[1] = 1.0
        return c

    def _extract_state(self, d: mujoco.MjData) -> tuple[np.ndarray, float, float, float]:
        g = -(d.xmat[TRUNK_BODY].reshape(3, 3).T @ WORLD_UP)
        upright, trunk_h = float(-g[2]), float(d.xpos[TRUNK_BODY, 2])

        mujoco.mj_objectVelocity(self.model, d, mujoco.mjtObj.mjOBJ_BODY, TRUNK_BODY, self._vel_buf, 1)
        ang_local = self._vel_buf[:3].copy()
        mujoco.mj_objectVelocity(self.model, d, mujoco.mjtObj.mjOBJ_BODY, TRUNK_BODY, self._vel_buf, 0)
        lin_world = self._vel_buf[3:6].copy()

        qw, qx, qy, qz = d.qpos[3:7]
        yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        cy, sy = math.cos(yaw), math.sin(yaw)
        lin_heading = np.array([cy * lin_world[0] + sy * lin_world[1], -sy * lin_world[0] + cy * lin_world[1], lin_world[2]])

        foot_min_z = np.empty(NUM_FEET)
        foot_flat = np.empty(NUM_FEET)
        foot_vxy = np.empty(4)
        for fi in range(NUM_FEET):
            gid = int(self.foot_geoms[fi])
            rz = d.geom_xmat[gid, 6:9]
            foot_min_z[fi] = d.geom_xpos[gid, 2] - float(np.abs(rz) @ self.foot_sizes[fi])
            foot_flat[fi] = abs(float(rz[0]))
            mujoco.mj_objectVelocity(self.model, d, mujoco.mjtObj.mjOBJ_BODY, int(self.foot_bodies[fi]), self._vel_buf, 0)
            foot_vxy[2 * fi : 2 * fi + 2] = self._vel_buf[3:5]

        floor_clip = max(0.0, -float(d.xpos[self.non_foot_bodies, 2].min()))
        state = np.concatenate([g, ang_local, d.qpos[7:] - self.home_qpos[7:], d.qvel[6:], lin_heading, [trunk_h], foot_min_z, foot_flat, foot_vxy]).astype(np.float32)
        return state, upright, trunk_h, floor_clip

    def reset_one(self, i: int, *, clean = False):
        d, rng = self.datas[i], self.rngs[i]
        mujoco.mj_resetData(self.model, d)
        d.qpos[:], d.qvel[:] = self.home_qpos, 0.0
        s = 0.0 if clean else self.reset_noise_scale
        if s > 0.0:
            d.qpos[2] += s * rng.uniform(0.0, 0.01)
            d.qpos[7:] += s * rng.uniform(-0.05, 0.05, size = self.model.nu)
            d.qvel[:] = s * rng.uniform(-0.1, 0.1, size = self.model.nv)
        d.ctrl[:] = self.home_ctrl
        mujoco.mj_forward(self.model, d)
        self.steps[i] = 0
        self.states[i], _, _, _ = self._extract_state(d)
        self.contacts[i] = self._foot_contacts(d)

    def reset_all(self, *, clean = False):
        for i in range(self.num_envs):
            self.reset_one(i, clean = clean)

    def step(self, actions: np.ndarray, *, auto_reset = True):
        a = np.clip(np.asarray(actions, dtype = np.float64), -1.0, 1.0)
        next_states = np.empty_like(self.states)
        next_contacts = np.empty_like(self.contacts)
        terms = np.zeros(self.num_envs, dtype = bool)
        truncs = np.zeros(self.num_envs, dtype = bool)

        for i, d in enumerate(self.datas):
            d.ctrl[:] = self.home_ctrl + ACTION_SCALE * a[i]
            mujoco.mj_step(self.model, d, nstep = N_SUBSTEPS)
            self.steps[i] += 1

            if not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()):
                next_states[i], next_contacts[i], terms[i] = self.states[i], 0.0, True
            else:
                st, upright, trunk_h, floor_clip = self._extract_state(d)
                next_states[i], next_contacts[i] = st, self._foot_contacts(d)
                terms[i] = (upright < 0.5) or (trunk_h < 0.06) or (floor_clip > 0.02)
                truncs[i] = (self.steps[i] >= self.horizon) and not terms[i]

            if auto_reset and (terms[i] or truncs[i]):
                self.reset_one(i)
            else:
                self.states[i], self.contacts[i] = next_states[i], next_contacts[i]

        return next_states, next_contacts, terms, truncs

# differentiable reward & fall termination (zero gait priors)

def microduck_termination(
    next_states: Tensor,
    references = None,
    *,
    tilt_thresh = 0.60,
    tilt_sharpness = 18.0,
    height_thresh = 0.078,
    height_sharpness = 80.0
) -> Tensor:
    p_tilt = torch.sigmoid((tilt_thresh - (-next_states[..., 2])) * tilt_sharpness)
    p_low = torch.sigmoid((height_thresh - next_states[..., 37]) * height_sharpness)
    return (1.0 - (1.0 - p_tilt) * (1.0 - p_low)).clamp(0.0, 1.0)

def microduck_termination_gate(next_states: Tensor, references = None) -> Tensor:
    # calibrated to MicroDuckEnvs fall threshold (upright < 0.5 or trunk_h < 0.06) so SM & PPO share the same V(s) scale
    return microduck_termination(next_states, tilt_thresh = 0.52, tilt_sharpness = 35.0, height_thresh = 0.062, height_sharpness = 180.0)

class MicroDuckReward(Module):
    def __init__(self, command: tuple[float, float] = COMMAND_DEFAULT):
        super().__init__()
        self.cmd_x, self.cmd_w = map(float, command)
        self.dir_sign = command_sign(self.cmd_x)

        self.register_buffer('leg_stds', as_tensor(POSE_STDS[LEG_MASK] * 1.5, dtype = torch.float32))
        self.register_buffer('leg_idx', as_tensor(np.flatnonzero(LEG_MASK), dtype = torch.long))
        self.register_buffer('head_idx', as_tensor(np.flatnonzero(~LEG_MASK), dtype = torch.long))

    def forward(self, next_states: Tensor, references = None, *, actions = None, past_actions = None, **_) -> Tensor:
        ang = next_states[..., 3:6]
        q_rel = next_states[..., 6:20]
        dq = next_states[..., 20:34]
        vx, vy, vz, trunk_h = next_states[..., 34], next_states[..., 35], next_states[..., 36], next_states[..., 37]
        foot_min_z = next_states[..., 38:40]
        foot_flat = next_states[..., 40:42].clamp(0., 1.)
        foot_vxy = next_states[..., 42:46]
        upright = (-next_states[..., 2]).clamp(-1., 1.)

        stand = torch.sigmoid((upright - 0.82) * 15.) * torch.sigmoid((trunk_h - 0.092) * 60.)

        # 1. velocity tracking (zero baseline at vx = 0) & upright survival

        v0 = math.exp(-(self.cmd_x ** 2) / 0.025)
        ang_sq = einsum(ang, ang, '... d, ... d -> ...')
        leg_pen = reduce((q_rel.index_select(-1, self.leg_idx) / self.leg_stds).square(), '... d -> ...', 'mean')
        head_pen = reduce((q_rel.index_select(-1, self.head_idx) / 0.30).square(), '... d -> ...', 'mean')

        r_vel = stand * (
            5. * (torch.exp(-(vx - self.cmd_x).square() / 0.025) - v0)
            + 2.4 * self.dir_sign * torch.tanh(vx / 0.4)
        )
        r_alive = (
            0.8 * stand
            - 5. * (1. - upright).square()
            - 40. * F.relu(0.105 - trunk_h).square()
            - 3.5 * microduck_termination(next_states)
        )
        r_stab = (
            -2.5 * (ang[..., 2] - self.cmd_w).square()
            - 2. * vy.square()
            - vz.square()
            - 0.10 * ang_sq
            - 0.30 * leg_pen
            - 0.60 * head_pen
        )

        # 2. sustained single-foot true sole clearance (0..25mm, linear from 0mm -> strong gradient, unhackable by tiptoe)

        clear = (foot_min_z / 0.025).clamp(0., 1.)
        single = clear * (1. - clear.flip(-1))
        sustained = rearrange(F.avg_pool1d(rearrange(single, 'b t f -> b f t'), 7, stride = 1, padding = 3), 'b f t -> b t f')
        lr_mean = reduce(clear, 'b t f -> b 1 f', 'mean')

        r_stride = stand * (
            5. * reduce(sustained, '... f -> ...', 'sum')
            + 4. * reduce(lr_mean, '... f -> ...', 'min')
            - 3. * (lr_mean[..., 0] - lr_mean[..., 1]).square()
        )

        # 3. flat soles, no flight hopping, no stance foot sliding

        foot_vxy = rearrange(foot_vxy, '... (f xy) -> ... f xy', f = 2)
        foot_spd_sq = einsum(foot_vxy, foot_vxy, '... f xy, ... f xy -> ... f')
        foot_tilt_sq = reduce((1. - foot_flat).square(), '... f -> ...', 'sum')
        stance_slip = einsum(1. - clear, foot_spd_sq, '... f, ... f -> ...')
        r_feet = -4.5 * foot_tilt_sq - 3. * clear[..., 0] * clear[..., 1] - 0.8 * stance_slip

        # 4. smooth low-frequency motion (1st + 2nd order action diff & motor velocity)

        r_smooth = -0.025 * reduce(dq.square(), '... d -> ...', 'mean')

        if exists(actions):
            has_prev = exists(past_actions) and past_actions.shape[1] >= 2
            pad_prev = past_actions[:, -2:] if has_prev else repeat(actions[:, :1], 'b 1 d -> b 2 d')
            a_seq = cat((pad_prev, actions), dim = 1)
            da = a_seq[:, 2:] - a_seq[:, 1:-1]
            d2a = a_seq[:, 2:] - 2. * a_seq[:, 1:-1] + a_seq[:, :-2]

            r_smooth = (
                r_smooth
                - 3. * reduce(da.square(), '... d -> ...', 'mean')
                - 2. * reduce(d2a.square(), '... d -> ...', 'mean')
                - 0.03 * reduce(actions.square(), '... d -> ...', 'mean')
            )

        return (r_vel + r_alive + r_stab + r_stride + r_feet + r_smooth) * 0.25

# deployable proprioceptive actor

class MicroDuckActor(Module):
    def __init__(self, obs_window = 6, action_window = 3, dim_hidden = 256, depth = 3):
        super().__init__()
        self.dim_action = NUM_JOINTS
        self.dim_hidden = dim_hidden
        self.obs_history = HistoryWindow(obs_window, DIM_PROPRIO, pad_mode = 'replicate')
        self.action_history = HistoryWindow(action_window, NUM_JOINTS, lag = 1, pad_mode = 'zero')
        self.dim_in = obs_window * DIM_PROPRIO + action_window * NUM_JOINTS
        self.net = NormedMLP(self.dim_in, *([dim_hidden] * depth), NUM_JOINTS, activation = SiLU())
        init.orthogonal_(self.net.layers[-1][0].weight, gain = 0.01)
        init.zeros_(self.net.layers[-1][0].bias)

    def latent(self, x: Tensor | tuple[Tensor, ...]) -> Tensor:
        x = torch.cat(x, dim = -1) if isinstance(x, (list, tuple)) else x
        pad = self.dim_in - size(x, '... [d]')
        h = pad_right_at_dim(x, pad, dim = -1) if pad > 0 else x
        for layer in self.net.layers[:-1]:
            h = layer(h)
        return h

    def forward(self, x: Tensor | tuple[Tensor, ...]) -> Tensor:
        return self.net.layers[-1](self.latent(x)).tanh()

class MicroDuckDeployPolicy:
    def __init__(self, actor: MicroDuckActor, obs_normalizer, batch_size: int, device: torch.device, noise = 0.0):
        self.actor, self.obs_normalizer, self.noise = actor, obs_normalizer, noise
        self.obs_cache = None
        self.action_cache = actor.action_history.init_cache(batch_size, device = device)
        self.ar_noise = torch.zeros((batch_size, actor.dim_action), device = device)

    def __call__(self, state: Tensor, *, random = False) -> Tensor:
        obs = state[..., :DIM_PROPRIO]
        obs = self.obs_normalizer.normalize(obs) if exists(self.obs_normalizer) else obs
        obs_w, self.obs_cache = self.actor.obs_history.step(obs, self.obs_cache)
        past_act = self.actor.action_history.read(self.action_cache)

        if random or self.noise > 0.0:
            rho = 0.90 if random else 0.85
            self.ar_noise = rho * self.ar_noise + math.sqrt(1. - rho * rho) * torch.randn_like(self.ar_noise)

        if random:
            action = (self.ar_noise * 0.55).clamp(-1., 1.)
        else:
            feat = safe_cat((rearrange(obs_w, 'b w d -> b (w d)'), rearrange(past_act, 'b w d -> b (w d)')), dim = -1)
            action = self.actor(feat)
            if self.noise > 0.0:
                action = (action + self.ar_noise * self.noise).clamp(-1., 1.)

        self.action_cache = self.actor.action_history.push(action, self.action_cache)
        return action

    def reset(self, done: Tensor):
        self.obs_cache = self.actor.obs_history.reset(self.obs_cache, done)
        self.action_cache = self.actor.action_history.reset(self.action_cache, done)
        self.ar_noise[done] = 0.0

# evaluation & rendering

@torch.no_grad()
def evaluate_microduck(
    model,
    actor,
    obs_normalizer,
    device,
    *,
    reward_fn: MicroDuckReward | None = None,
    num_episodes = 8,
    horizon = 400,
    reach = 0.35,
    render_path: Path | None = None
) -> dict:
    dir_sign = (command_sign(reward_fn.cmd_x) or 1.) if exists(reward_fn) else 1.
    envs = MicroDuckEnvs(model, num_envs = num_episodes, horizon = horizon, seed = 99_000, reset_noise_scale = 0.)
    envs.reset_all(clean = True)
    policy = MicroDuckDeployPolicy(actor, obs_normalizer, num_episodes, device)

    alive = np.ones(num_episodes, dtype = bool)
    x_end = np.zeros(num_episodes)
    lines = np.zeros(num_episodes, dtype = np.int64)
    surv = np.zeros(num_episodes, dtype = np.int64)
    strikes = np.zeros((num_episodes, NUM_FEET), dtype = np.int64)
    prev_c = envs.contacts > 0.5
    prev_x = np.array([d.qpos[0] for d in envs.datas])
    air_run = np.zeros((num_episodes, NUM_FEET), dtype = np.int64)
    peak_clr = np.zeros((num_episodes, NUM_FEET))
    swing_ms, clear_mm, flats, da_sq = [], [], [], []
    eval_next_states, eval_actions, eval_alive = [], [], []
    prev_act, frames = None, []

    renderer = mujoco.Renderer(model, height = 480, width = 640) if exists(render_path) else None
    cam = mujoco.MjvCamera() if exists(render_path) else None
    if exists(cam):
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.distance = 1.
        cam.azimuth = 150
        cam.elevation = -15
        cam.lookat[:] = [0.3 * dir_sign, 0., 0.15]

    with temp_eval(actor):
        for _ in range(horizon):
            if not alive.any():
                break
            step_alive = alive.copy()
            actions = policy(as_tensor(envs.states, device = device)).cpu().numpy()
            if exists(prev_act):
                da_sq.append(float(np.mean((actions[alive] - prev_act[alive]) ** 2)))
            prev_act = actions.copy()
            next_st, next_c, term, trunc = envs.step(actions, auto_reset = False)
            eval_next_states.append(next_st.copy())
            eval_actions.append(actions.copy())
            eval_alive.append(step_alive)

            if exists(renderer) and alive[0]:
                cam.lookat[0] = float(envs.datas[0].qpos[0])
                cam.lookat[1] = float(envs.datas[0].qpos[1])
                renderer.update_scene(envs.datas[0], camera = cam)
                frames.append(renderer.render().copy())

            for i in np.flatnonzero(alive):
                c = next_c[i] > 0.5
                flats.append(float(next_st[i, 40:42].mean()))
                for fi in range(NUM_FEET):
                    if not c[fi]:
                        air_run[i, fi] += 1
                        peak_clr[i, fi] = max(peak_clr[i, fi], float(next_st[i, 38 + fi]))
                    elif air_run[i, fi] > 0:
                        swing_ms.append(air_run[i, fi] * STEP_DT * 1000.0)
                        clear_mm.append(peak_clr[i, fi] * 1000.0)
                        air_run[i, fi], peak_clr[i, fi] = 0, 0.0

                strikes[i] += (~prev_c[i]) & c
                prev_c[i] = c
                x = float(envs.datas[i].qpos[0])
                if (-next_st[i, 2] >= 0.85) and (next_st[i, 37] >= 0.095):
                    lines[i] += max(0, math.floor(max(dir_sign * x, 0.) / 0.05) - math.floor(max(dir_sign * prev_x[i], 0.) / 0.05))
                prev_x[i], x_end[i] = x, x
                surv[i] += 1
                if term[i] or trunc[i]:
                    alive[i] = False

    ev_return = 0.
    if exists(reward_fn) and eval_next_states:
        ns_t = as_tensor(np.stack(eval_next_states, axis = 1), dtype = torch.float32, device = device)
        act_t = as_tensor(np.stack(eval_actions, axis = 1), dtype = torch.float32, device = device)
        alive_t = as_tensor(np.stack(eval_alive, axis = 1), dtype = torch.float32, device = device)
        step_rews = reward_fn(ns_t, actions = act_t)
        ev_return = reduce(step_rews * alive_t, 'b t -> b', 'sum').mean().item()

    if exists(renderer):
        renderer.close()
        if frames:
            render_path.parent.mkdir(parents = True, exist_ok = True)
            imageio.mimsave(render_path, frames, fps = CONTROL_HZ)
            imageio.mimsave(render_path.with_suffix('.webp'), frames[::2], fps = CONTROL_HZ // 2, loop = 0)
            idx = np.linspace(0, len(frames) - 1, min(6, len(frames)), dtype = int)
            imageio.imwrite(render_path.with_name(f'filmstrip_{render_path.stem}.png'), np.concatenate([frames[j] for j in idx], axis = 1))

    return dict(
        ev_return = ev_return,
        ev_x = float(x_end.mean()),
        ev_progress = float((dir_sign * x_end).mean()),
        ev_speed = float(x_end.mean() / max(1e-6, surv.mean() * STEP_DT)),
        ev_lines = float(lines.mean()),
        ev_reach = float((lines * 0.05 >= reach).mean()),
        ev_steps = float(strikes.sum(axis = 1).mean()),
        ev_left_steps = float(strikes[:, 0].mean()),
        ev_right_steps = float(strikes[:, 1].mean()),
        ev_survival = float(surv.mean() / horizon),
        ev_swing_ms = float(np.mean(swing_ms)) if swing_ms else 0.0,
        ev_clear_mm = float(np.mean(clear_mm)) if clear_mm else 0.0,
        ev_flat = float(np.mean(flats)) if flats else 0.0,
        ev_da_rms = float(math.sqrt(np.mean(da_sq))) if da_sq else 0.0,
    )

def save_convergence_plot(history: list[dict], out_path: Path, *, method_label = 'HPO', cmd_x: float = COMMAND_DEFAULT[0]):
    if len(history) < 2:
        return

    # group consecutive history entries into contiguous phase segments
    segments = []
    for h in history:
        p = h.get('phase', 'supermimic')
        if not segments or segments[-1][0] != p:
            seg = [segments[-1][1][-1], h] if segments else [h]
            segments.append((p, seg))
        else:
            segments[-1][1].append(h)

    has_po = any(p != 'supermimic' for p, _ in segments)
    is_alternating = len(segments) > 2

    def plot_metric(ax, key, *, scale = 1.0, sm_color = '#1f77b4', po_color = '#d62728', label_base = '', marker = 'o', ls = '-', baseline = False):
        seen = set()
        for seg_idx, (p, seg) in enumerate(segments):
            is_sm = p == 'supermimic'
            tag = 'sm' if is_sm else 'po'
            lbl = None
            if tag not in seen:
                seen.add(tag)
                lbl = f'{label_base} ({"SuperMimic" if is_sm else method_label})' if has_po else label_base
            xs = [h['env_steps'] / 1000.0 for h in seg]
            ys = [h[key] * scale for h in seg]
            ax.plot(xs, ys, ls = ls, marker = marker, ms = 3, color = sm_color if is_sm else po_color, label = lbl)
            if baseline and seg_idx > 0:
                ax.scatter([xs[0]], [ys[0]], color = '#333333', marker = '*', s = 55, zorder = 5)

    fig, axes = plt.subplots(2, 3, figsize = (14.5, 7.6), dpi = 150)

    # 1. episode return (true MicroDuckReward objective)
    plot_metric(axes[0, 0], 'ev_return', label_base = 'Episode Return', baseline = True)
    axes[0, 0].set(title = 'Episode Return (MicroDuckReward)', xlabel = 'Env steps (k)', ylabel = 'Undiscounted Return')

    # 2. distance & speed along commanded direction

    dir_sign = command_sign(cmd_x) or 1.
    dir_word = 'Backward' if dir_sign < 0. else 'Forward'
    plot_metric(axes[0, 1], 'ev_x', label_base = 'x_end (m)', baseline = True)
    axes[0, 1].axhline(dir_sign * 0.35, color = 'gray', ls = '--', lw = 1., alpha = 0.7, label = f'{dir_sign * 0.35:+.2f}m reach')
    axes[0, 1].axhline(cmd_x * 400 * STEP_DT, color = '#2a9d8f', ls = ':', lw = 1., alpha = 0.8, label = f'{cmd_x * 400 * STEP_DT:+.2f}m cmd target')
    axes[0, 1].set(title = f'{dir_word} Distance (8s)', xlabel = 'Env steps (k)', ylabel = 'Meters')

    # 3. survival & sole flatness
    plot_metric(axes[0, 2], 'ev_survival', scale = 100.0, sm_color = '#2a9d8f', po_color = '#e76f51', label_base = 'Survival %')
    plot_metric(axes[0, 2], 'ev_flat', scale = 100.0, sm_color = '#264653', po_color = '#9b2226', label_base = 'Sole Flat %', marker = 's', ls = '--')
    axes[0, 2].set(title = 'Survival & Sole Flatness', xlabel = 'Env steps (k)', ylabel = '%', ylim = (-5, 105))

    # 4. sole clearance & swing duration
    plot_metric(axes[1, 0], 'ev_clear_mm', sm_color = '#e76f51', po_color = '#d62728', label_base = 'Clearance (mm)', baseline = True)
    plot_metric(axes[1, 0], 'ev_swing_ms', scale = 0.1, sm_color = '#457b9d', po_color = '#6a4c93', label_base = 'Swing (10ms)', marker = 's', ls = '--')
    axes[1, 0].set(title = 'Sole Clearance & Swing Duration', xlabel = 'Env steps (k)', ylabel = 'mm / 10ms')

    # 5. velocity & smoothness
    plot_metric(axes[1, 1], 'ev_speed', sm_color = '#1f77b4', po_color = '#d62728', label_base = 'Speed (m/s)', baseline = True)
    axes[1, 1].axhline(cmd_x, color = '#2a9d8f', ls = ':', lw = 1.1, label = f'Target {cmd_x:+.2f} m/s')
    plot_metric(axes[1, 1], 'ev_da_rms', sm_color = '#8d99ae', po_color = '#6c757d', label_base = 'Action Δ RMS', marker = 's', ls = '--')
    axes[1, 1].set(title = f'{dir_word} Speed & Action Smoothness', xlabel = 'Env steps (k)', ylabel = 'm/s / RMS')

    # 6. phase diagnostics (continuous WM loss across both phases + critic R^2 + action std)
    ax_diag = axes[1, 2]
    wm_pts = [h for h in history if h.get('wm_loss', 0.) > 0.]
    if wm_pts:
        ax_diag.plot([h['env_steps'] / 1000.0 for h in wm_pts], [h['wm_loss'] for h in wm_pts], '-o', ms = 3, color = '#1f77b4', label = 'WM loss (co-trained)')
    po_steps = [h for h in history if h.get('phase', 'supermimic') != 'supermimic' and 'action_std' in h]
    if po_steps:
        xs = [h['env_steps'] / 1000.0 for h in po_steps]
        ax_diag.plot(xs, [h['action_std'] for h in po_steps], '-o', ms = 3, color = '#d62728', label = f'{method_label} action std')
        if 'critic_ev' in po_steps[0]:
            ax_diag.plot(xs, [h['critic_ev'] for h in po_steps], '--s', ms = 3, color = '#2a9d8f', label = 'Critic explained var (R²)')
        else:
            ax_diag.plot(xs, [h['max_abs_log_ratio'] for h in po_steps], '--s', ms = 3, color = '#f4a261', label = 'Max |log ratio|')
    ax_diag.set(title = 'Training Diagnostics', xlabel = 'Env steps (k)', ylabel = 'Value')

    # shade alternating phases, draw transition lines, and label bands on top row
    counts = dict(sm = 0, po = 0)
    band_labels = []
    for p, _ in segments:
        k = 'sm' if p == 'supermimic' else 'po'
        counts[k] += 1
        name = 'WM' if k == 'sm' else method_label
        band_labels.append(f'{name} #{counts[k]}' if is_alternating else name)

    for ax_idx, ax in enumerate(axes.flat):
        if ax_idx == 0 and is_alternating:
            y_lo, y_hi = ax.get_ylim()
            ax.set_ylim(y_lo, y_lo + 1.13 * (y_hi - y_lo))
        for seg_idx, ((p, seg), blbl) in enumerate(zip(segments, band_labels)):
            x0 = seg[0]['env_steps'] / 1000.0
            x1 = seg[-1]['env_steps'] / 1000.0
            if seg_idx > 0:
                ax.axvline(x0, color = '#333333', ls = '-.', lw = 1.0, alpha = 0.7)
            if p != 'supermimic':
                ax.axvspan(x0, x1, color = '#d62728', alpha = 0.05)
            elif is_alternating:
                ax.axvspan(x0, x1, color = '#1f77b4', alpha = 0.04)
            if ax_idx == 0 and is_alternating and x1 > x0:
                ax.text(0.5 * (x0 + x1), 0.975, blbl, transform = ax.get_xaxis_transform(), ha = 'center', va = 'top', fontsize = 7.2, fontweight = 'bold', color = '#1f77b4' if p == 'supermimic' else '#d62728', alpha = 0.9, bbox = dict(boxstyle = 'round,pad=0.15', fc = 'white', ec = 'none', alpha = 0.75))
        ax.legend(fontsize = 7.5, loc = 'lower right' if (ax_idx == 0 and is_alternating) else 'best')
        ax.grid(alpha = 0.3)

    if is_alternating:
        title = f'Alternating SuperMimic (WM+BPTT) ↔ {method_label} (Co-trained WM + Critic) — MicroDuck'
    elif has_po:
        title = f'SuperMimic → {method_label} Policy Optimization (MicroDuck Bipedal Gait)'
    else:
        title = 'SuperMimic MicroDuck — Zero-Prior Bipedal Gait'
    fig.suptitle(title, fontsize = 12, fontweight = 'bold')
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches = 'tight')
    plt.close(fig)

# training loop

def train(
    out_dir = './results_microduck',
    seed = 42,
    cmd_x = COMMAND_DEFAULT[0],
    cmd_w = COMMAND_DEFAULT[1],
    backwards = False,
    num_cycles = 1,
    num_iterations = 200,
    sm_continue_iterations = 40,
    num_envs = 16,
    horizon = 400,
    wm_horizon = 16,
    imag_horizon = 36,
    batch_size = 256,
    warmup_steps = 300,
    warmup_wm_updates = 350,
    collect_steps = 32,
    wm_updates = 16,
    sm_continue_wm_updates = 8,
    policy_updates = 4,
    critic_updates = 4,
    obs_window = 6,
    action_window = 3,
    wm_weight_decay = 1e-2,
    actor_lr = 3e-4,
    sm_continue_lr = 4e-5,
    sm_kl_weight = 3.0,
    critic_state_noise: float | None = None,
    risk_aversion = 0.5,
    eval_every = 10,
    save_video = True,
    resume_from: str | None = None,
    policy_opt_method = 'hpo',
    hpo_iterations = 150,
    hpo_rollout_steps = 128,
    hpo_lr = 1e-4,
    hpo_init_std = 0.06,
    hpo_critic_warmup = 8,
    hpo_critic_target_ev: float | None = None,
    hpo_wm_updates: int | None = None,
    hpo_wm_replay_ratio: float | None = None,
    hpo_eval_every = 10,
    use_contact_aux = False,
    contact_aux_weight = 0.5,
    contact_num_bins = 4,
    contact_bin_width = 5,
    contact_bin_mode = 'any',
    contact_first_contact = True,
    contact_competitive = False,
    contact_zero_tail_logit = False,
    contact_onset_only = False,
    contact_aux_updates = 4,
    contact_aux_lr = 3e-4,
    device: str | None = None,
):
    cmd_x = -abs(float(cmd_x)) if backwards else float(cmd_x)
    cmd_w = float(cmd_w)
    alternating = num_cycles > 1

    critic_state_noise = default(critic_state_noise, 0.03 if alternating else 0.)
    hpo_critic_target_ev = default(hpo_critic_target_ev, 0.75 if alternating else None)
    hpo_wm_updates = default(hpo_wm_updates, 8 if alternating else 4)
    hpo_wm_replay_ratio = default(hpo_wm_replay_ratio, 0.5 if alternating else 0.)

    dev = select_device(device)
    torch.manual_seed(seed)
    np.random.seed(seed)

    out_path = Path(out_dir)
    out_path.mkdir(parents = True, exist_ok = True)

    mj_model = build_microduck_model(ensure_microduck_mjcf())
    train_envs = MicroDuckEnvs(mj_model, num_envs = num_envs, horizon = horizon, seed = seed)

    actor = MicroDuckActor(obs_window = obs_window, action_window = action_window).to(dev)
    ema_actor = EMA(actor, beta = 0.98, include_online_model = False, update_after_step = 0, update_every = 1).to(dev)
    world_model = WorldModel(
        dim_state = DIM_STATE, dim_action = NUM_JOINTS, dim_sim_context = 0,
        dim_hiddens = (512, 512, 512), activation = SiLU(), normed_mlp = True,
        pred_residual_state = True, pred_terminal = False, pred_reward = False,
        num_contacts = NUM_FEET, contact_loss_weight = 0.1,
        rollout_loss_decay = 0.95, state_noise_scale = 0.01, state_normalizer = True,
    ).to(dev)
    critic = Critic(
        dim_state = DIM_STATE, dim_goal = 0, dim_sim_context = 0,
        dim_hiddens = (256, 256), activation = SiLU(), normed_mlp = True,
        state_normalizer = world_model.state_normalizer,
        state_noise_scale = critic_state_noise,
    ).to(dev)
    reward_fn = MicroDuckReward(command = (cmd_x, cmd_w)).to(dev)

    supermimic = SuperMimic(
        actor = actor, world_model = world_model, critic = critic,
        use_ema_critic = True, critic_ema_decay = 0.99,
        state_to_obs = lambda s, _: s[..., :DIM_PROPRIO],
        obs_history = actor.obs_history, action_history = actor.action_history,
        obs_normalizer = True, reward_fn = reward_fn,
        termination_fn = microduck_termination_gate if alternating else microduck_termination,
        discount_factor = 0.99, observation_noise_scale = 0.01,
        use_median_grad_clip = True, risk_aversion = risk_aversion,
    ).to(dev)

    history, total_steps, t0 = [], 0, time.perf_counter()
    ckpt_path = out_path / 'supermimic_microduck_actor.pt'
    policy_config = dict(
        obs_window = obs_window,
        action_window = action_window,
        dim_proprio = DIM_PROPRIO,
        dim_action = NUM_JOINTS,
        cmd_x = cmd_x,
        cmd_w = cmd_w
    )
    critic_loaded = False

    def load_ckpt(path: Path | str, *, load_history = False):
        nonlocal critic_loaded, history, total_steps
        ckpt = torch.load(path, map_location = dev, weights_only = False)
        actor.load_state_dict(ckpt['actor'])
        ema_actor.ema_model.load_state_dict(ckpt['actor'])
        supermimic.obs_normalizer.load_state_dict(ckpt['obs_normalizer'])
        if 'critic' in ckpt:
            critic.load_state_dict(ckpt['critic'])
            supermimic.sync_ema_critic()
            critic_loaded = True
        if 'world_model' in ckpt:
            world_model.load_state_dict(ckpt['world_model'])
        if 'state_normalizer' in ckpt:
            world_model.state_normalizer.load_state_dict(ckpt['state_normalizer'])
        if load_history and 'history' in ckpt:
            history = list(ckpt['history'])
            total_steps = history[-1]['env_steps'] if history else 0

    if exists(resume_from):
        load_ckpt(resume_from, load_history = True)
        print(f'[MicroDuck] resumed from {resume_from} (critic_loaded={critic_loaded}, env_steps={total_steps})', flush = True)

    def gait_score(ev: dict) -> float:
        progress = ev.get('ev_progress', (reward_fn.dir_sign or 1.) * ev['ev_x'])
        clear_term = min(1., ev['ev_clear_mm'] / 15.) * min(1., ev['ev_swing_ms'] / 160.)
        return max(0., progress) + 0.30 * ev['ev_survival'] + 0.35 * clear_term + 0.20 * ev['ev_flat']

    def format_gait(ev: dict) -> str:
        return (
            f'ret {ev["ev_return"]:6.1f} | x {ev["ev_x"]:+.2f}m | v {ev["ev_speed"]:+.3f} | '
            f'surv {ev["ev_survival"]*100:4.0f}% | steps {ev["ev_steps"]:4.1f} '
            f'(L{ev["ev_left_steps"]:.0f}/R{ev["ev_right_steps"]:.0f}) | '
            f'swing {ev["ev_swing_ms"]:4.0f}ms | clr {ev["ev_clear_mm"]:4.1f}mm | '
            f'flat {ev["ev_flat"]:.2f} | da {ev["ev_da_rms"]:.2f}'
        )

    def save_ckpt(path: Path, eval_actor: Module, extra: dict = dict()):
        torch.save(dict(
            actor = eval_actor.state_dict(),
            obs_normalizer = supermimic.obs_normalizer.state_dict(),
            critic = critic.state_dict(),
            world_model = world_model.state_dict(),
            state_normalizer = world_model.state_normalizer.state_dict(),
            config = policy_config,
            history = history,
            **extra,
        ), path)

    # persistent shared replay buffer & world model trainer across all alternating cycles

    buffer = StreamReplayBuffer(
        num_streams = num_envs, capacity = 240_000 if alternating else 160_000,
        fields = dict(state = ('float', DIM_STATE), action = ('float', NUM_JOINTS), next_state = ('float', DIM_STATE), contacts = ('float', NUM_FEET), terminal = 'float', is_real = ('bool', (), False)),
    )
    real_only = dict(is_real = True)
    recent_mix = [(0.5, dict(max_age = 40_000)), (0.5, dict())]
    wm_fit_kwargs = dict(batch_size = batch_size, horizon = wm_horizon, fields = ('state', 'action', 'next_state', 'contacts'), sample_kwargs = dict(mixture = recent_mix))

    wm_total_steps = warmup_wm_updates + max(1, num_iterations) * wm_updates
    wm_trainer = WorldModelTrainer(
        world_model,
        lr = 5e-5 if (num_iterations == 0 and exists(resume_from)) else 5e-4,
        weight_decay = wm_weight_decay,
        lr_end = 5e-5,
        total_steps = wm_total_steps,
    )
    critic_opt = AdamW(critic.parameters(), lr = 3e-4, weight_decay = 1e-5)
    deploy = MicroDuckDeployPolicy(actor, supermimic.obs_normalizer, num_envs, dev, noise = 0.18)

    contact_head = contact_opt = contact_stats = None
    if use_contact_aux:
        contact_head = AnticipatoryContactHead.from_supermimic(
            supermimic,
            NUM_FEET,
            num_bins = contact_num_bins,
            bin_width = contact_bin_width,
            bin_mode = contact_bin_mode,
            first_contact = contact_first_contact,
            competitive = contact_competitive,
            zero_tail_logit = contact_zero_tail_logit,
            onset_only = contact_onset_only,
            num_feet = NUM_FEET,
        ).to(dev)
        contact_opt = AdamW(contact_head.parameters(), lr = contact_aux_lr, weight_decay = 0.)
        fc_mode = 'competitive' if contact_competitive else 'hazard'
        fc_tag = (
            f', first_contact({fc_mode}{"_z0" if contact_zero_tail_logit else ""}{"_onset" if contact_onset_only else ""})'
            if contact_first_contact else ''
        )
        print(
            f'[MicroDuck] anticipatory contact aux: {NUM_FEET} feet, '
            f'{contact_num_bins} bins x {contact_bin_width} steps ({contact_head.horizon * STEP_DT:.2f}s){fc_tag}, weight {contact_aux_weight}',
            flush = True,
        )

    def contact_log(stats):
        if not exists(stats):
            return {}, ''
        return dict(contact_foot_acc = round(stats.foot_acc, 4), contact_loss = round(stats.loss, 4)), f'c_acc {stats.foot_acc*100:4.1f}% | '

    def step_contact_aux(a_opt, c_opt, *, max_age: int | None = None):
        if not exists(contact_head):
            return None

        t0_idx = seed_horizon - 1
        seq_len = t0_idx + contact_head.horizon
        sample_kw = dict(max_age = max_age, fallback_on_empty = True) if exists(max_age) else dict(mixture = recent_mix)
        last_stats = None

        opts = tuple(opt for opt in (a_opt, c_opt, contact_opt) if exists(opt))

        for mod in (actor, critic, contact_head):
            mod.train()

        for _ in range(contact_aux_updates):
            try:
                sb = buffer.sample(
                    batch_size,
                    horizon = seq_len,
                    filter_fields = real_only,
                    window_filter_mode = 'all',
                    to_named_tuple = ('state', 'action', 'contacts'),
                    device = dev,
                    **sample_kw,
                )
            except ValueError:
                return last_stats

            a_loss, c_loss, last_stats = contact_head.actor_critic_losses(supermimic, sb.state, sb.action, sb.contacts, t0 = t0_idx)
            total = contact_aux_weight * (a_loss + c_loss)

            for opt in opts:
                opt.zero_grad(set_to_none = True)

            total.backward()

            for mod in (actor, critic, contact_head):
                clip_grad_norm_(mod.parameters(), 0.5)

            for opt in opts:
                opt.step()
                opt.zero_grad(set_to_none = True)

        return last_stats

    def collect_sm(n_steps: int, *, random = False, noise = 0.18, pad_terminals = True):
        nonlocal total_steps
        deploy.noise = noise
        with temp_eval(actor), torch.no_grad():
            for _ in range(n_steps):
                cur_s = train_envs.states.copy()
                if not random:
                    supermimic.obs_normalizer.init_stats(as_tensor(cur_s[:, :DIM_PROPRIO], device = dev))
                act_np = deploy(as_tensor(cur_s, device = dev), random = random).cpu().numpy()
                next_s, next_c, term, trunc = train_envs.step(act_np, auto_reset = True)
                done = term | trunc
                for i in range(num_envs):
                    buffer.store_step(i, state = cur_s[i], action = act_np[i], next_state = next_s[i], contacts = next_c[i], terminal = float(term[i]), is_real = True)
                    if pad_terminals and term[i]:
                        for _ in range(wm_horizon - 1):
                            buffer.store_step(i, state = next_s[i], action = np.zeros(NUM_JOINTS, dtype = np.float32), next_state = next_s[i], contacts = next_c[i], terminal = 1.0, is_real = False)
                    if done[i]:
                        buffer.end_episode(i)
                total_steps += num_envs
                if done.any():
                    deploy.reset(as_tensor(done, device = dev))

    def store_po_rollout(rollout):
        s, a, ns = (t.detach().cpu().numpy() for t in (rollout.states, rollout.env_actions, rollout.next_states))
        c = rollout.contacts.detach().cpu().numpy() if exists(rollout.contacts) else np.zeros((*s.shape[:2], NUM_FEET), dtype = np.float32)
        term = rollout.terminated.detach().cpu().numpy()
        done = term | (rollout.truncated.detach().cpu().numpy() if exists(rollout.truncated) else False)
        is_real = np.ones(s.shape[0], dtype = bool)

        for t in range(s.shape[1]):
            buffer.store_steps(state = s[:, t], action = a[:, t], next_state = ns[:, t], contacts = c[:, t], terminal = term[:, t].astype(np.float32), is_real = is_real, end_episodes = done[:, t])

    def sample_wm_replay(bs: int, h: int):
        return buffer.sample(bs, horizon = h, to_named_tuple = ('state', 'action', 'next_state', 'contacts'), mixture = recent_mix, device = dev)

    def get_state():
        return train_envs.states

    def step_env(actions: Tensor):
        nonlocal total_steps
        next_s, next_c, term, trunc = train_envs.step(actions.cpu().numpy(), auto_reset = True)
        total_steps += num_envs
        return next_s, None, term, trunc, dict(contacts = next_c)

    po = None
    po_ckpt_path = out_path / f'supermimic_microduck_{policy_opt_method}.pt'
    method_tag = policy_opt_method.upper()
    seed_horizon = max(obs_window, action_window + 1)
    sm_final = po_final = None
    best_overall_return = -float('inf')
    best_sm_score = -float('inf')
    global_iter = 0
    wm_loss = 0.0
    buffer_warmed = False

    def ensure_po():
        nonlocal po
        if not exists(po):
            po = supermimic.policy_optimizer(
                method = policy_opt_method,
                lr = hpo_lr,
                lr_end = hpo_lr * 0.1,
                total_steps = max(1, hpo_iterations),
                critic_lr = 3e-4,
                init_action_std = hpo_init_std,
                min_action_std = 0.015,
                max_action_std = 0.30,
                action_clip = (-1., 1.),
                per_action_dim = True,
                entropy_weight = 1e-4,
                epochs = 5,
                minibatch_size = 256,
                world_model_trainer = wm_trainer if hpo_wm_updates > 0 else None,
                world_model_horizon = wm_horizon,
                world_model_updates = hpo_wm_updates,
                world_model_batch_size = batch_size,
                world_model_replay_fn = sample_wm_replay if hpo_wm_replay_ratio > 0. else None,
                world_model_replay_ratio = hpo_wm_replay_ratio,
                on_rollout = store_po_rollout if (alternating or hpo_wm_replay_ratio > 0. or use_contact_aux) else None,
                sync_ema_critic = True,
            )
        return po

    for cycle in range(1, num_cycles + 1):
        is_first_cycle = (cycle == 1)
        sm_iters = num_iterations if is_first_cycle else sm_continue_iterations
        is_continuation = not is_first_cycle

        # ---- Phase A: SuperMimic (World Model + Differentiable BPTT + Co-trained Critic) ----

        if sm_iters > 0:
            if not buffer_warmed:
                collect_sm(warmup_steps, random = not exists(resume_from), noise = 0.06 if exists(resume_from) else 0.18)
                if not exists(resume_from):
                    supermimic.obs_normalizer.update(buffer.sample(min(2048, total_steps), filter_fields = real_only, fields = ('state',), device = dev)['state'][:, :DIM_PROPRIO])
                wm_loss = wm_trainer.fit(buffer, warmup_wm_updates, **wm_fit_kwargs)
                buffer_warmed = True

            if is_continuation:
                supermimic.obs_normalizer.freeze()
                supermimic.sync_ema_critic()
                ema_actor.ema_model.load_state_dict(actor.state_dict())
                train_envs.reset_all()
                deploy.reset(torch.ones(num_envs, dtype = torch.bool, device = dev))
                cur_actor_lr = sm_continue_lr * (0.85 ** max(0, cycle - 2))
                cur_wm_updates = sm_continue_wm_updates
                cur_kl_weight = sm_kl_weight
                lr_warmup_steps = min(8, sm_iters * policy_updates)
                ensure_po()
            else:
                cur_actor_lr = actor_lr
                cur_wm_updates = wm_updates
                cur_kl_weight = 0.0
                lr_warmup_steps = 0

            actor_opt = AdamW(actor.parameters(), lr = cur_actor_lr, betas = (0.9, 0.95), weight_decay = 1e-5)
            actor_sched = CosineAnnealingLR(
                actor_opt,
                T_max = max(1, sm_iters * policy_updates - lr_warmup_steps),
                eta_min = cur_actor_lr * (0.25 if is_continuation else 0.1),
            )

            def log_sm_eval(it: int):
                nonlocal best_sm_score, best_overall_return
                ev = evaluate_microduck(mj_model, ema_actor.ema_model, supermimic.obs_normalizer, dev, reward_fn = reward_fn)
                elapsed = time.perf_counter() - t0
                c_extra, c_str = contact_log(contact_stats)
                history.append(dict(phase = 'supermimic', cycle = cycle, iteration = global_iter, env_steps = total_steps, elapsed_s = round(elapsed, 1), wm_loss = round(wm_loss, 5), **c_extra, **ev))
                print(f'[SuperMimic c{cycle}] it {it:3d} | steps {total_steps:6d} | wm {wm_loss:.4f} | {c_str}{format_gait(ev)} | {elapsed:5.1f}s', flush = True)
                score = gait_score(ev)
                if is_first_cycle and score > best_sm_score:
                    best_sm_score = score
                    save_ckpt(ckpt_path, ema_actor.ema_model)
                if (hpo_iterations > 0 or alternating) and ev['ev_return'] > best_overall_return:
                    best_overall_return = ev['ev_return']
                    save_ckpt(po_ckpt_path, ema_actor.ema_model)

            if is_first_cycle:
                log_sm_eval(0)

            sm_step_num = 0
            for it in range(1, sm_iters + 1):
                global_iter += 1
                frac = (it - 1) / max(1, sm_iters - 1)
                if is_continuation:
                    collect_sm(collect_steps, noise = 0.05, pad_terminals = False)
                else:
                    start_noise = 0.06 if exists(resume_from) else 0.20
                    collect_sm(collect_steps, noise = start_noise + (0.04 - start_noise) * frac, pad_terminals = True)

                wm_loss = wm_trainer.fit(buffer, cur_wm_updates, **wm_fit_kwargs)

                actor.train()
                critic.train()
                cur_risk = (0.0 if is_continuation else risk_aversion * 0.5 * (1.0 + math.cos(math.pi * frac))) if risk_aversion != 0.0 else 0.0

                for _ in range(policy_updates):
                    sm_step_num += 1
                    if lr_warmup_steps > 0 and sm_step_num <= lr_warmup_steps:
                        for pg in actor_opt.param_groups:
                            pg['lr'] = cur_actor_lr * (sm_step_num / lr_warmup_steps)

                    if is_continuation:
                        sb = buffer.sample(batch_size, horizon = seed_horizon, filter_fields = real_only, window_filter_mode = 'all', max_age = 12_000, fallback_on_empty = True, to_named_tuple = ('state', 'action'), device = dev)
                    else:
                        sb = buffer.sample(batch_size, horizon = seed_horizon, filter_fields = real_only, window_filter_mode = 'all', mixture = recent_mix, to_named_tuple = ('state', 'action'), device = dev)

                    s0 = sb.state[:, -1]
                    past_obs = sb.state[:, :-1, :DIM_PROPRIO]
                    past_act = sb.action[:, -(action_window + 1):-1]
                    rollout = supermimic(
                        s0,
                        past_obs = past_obs,
                        past_actions = past_act,
                        num_rollout_timesteps = imag_horizon,
                        update_normalizer = False if is_continuation else None,
                    )

                    with torch.no_grad(), frozen(supermimic.target_critic, eval = True):
                        v0 = supermimic.target_critic(s0)

                    actor_loss = supermimic.actor_loss(
                        rollout.rewards,
                        pred_terminal = rollout.terminals,
                        final_state = rollout.states[:, -1],
                        baseline_value = v0,
                        risk_aversion = cur_risk,
                    )

                    if cur_kl_weight > 0.0:
                        actor_loss = actor_loss + cur_kl_weight * po.policy_kl_loss(ema_actor.ema_model, s0, past_obs = past_obs, past_actions = past_act)

                    actor_opt.zero_grad(); actor_loss.backward(); clip_grad_norm_(actor.parameters(), 1.0); clip_grad_value_(actor.parameters(), 0.1); actor_opt.step()
                    if sm_step_num > lr_warmup_steps:
                        actor_sched.step()
                    ema_actor.update()

                    for c_i in range(critic_updates):
                        if not is_continuation and c_i % 2 == 0:
                            c_loss = supermimic.critic_loss(rollout.states, rollout.rewards, pred_terminal = rollout.terminals, lam = 0.95)
                        else:
                            rb = buffer.sample(batch_size, horizon = 24, max_age = 6_000 if is_continuation else 30_000, fallback_on_empty = True, to_named_tuple = ('state', 'action', 'next_state', 'terminal'), device = dev)
                            with torch.no_grad():
                                r_rews = reward_fn(rb.next_state, actions = rb.action)
                            c_loss = supermimic.critic_loss(torch.cat((rb.state, rb.next_state[:, -1:]), dim = 1), r_rews, pred_terminal = rb.terminal, lam = 0.95)
                        critic_opt.zero_grad(); c_loss.backward(); clip_grad_norm_(critic.parameters(), 1.0); critic_opt.step(); supermimic.update_ema()

                if use_contact_aux:
                    contact_stats = step_contact_aux(actor_opt, critic_opt, max_age = 12_000 if is_continuation else None)
                    ema_actor.update()
                    supermimic.update_ema()

                if it % eval_every == 0 or it == sm_iters:
                    log_sm_eval(it)

            # sync online actor & target critic cleanly before switching to policy opt
            if is_first_cycle and not alternating and ckpt_path.exists():
                load_ckpt(ckpt_path)
            else:
                actor.load_state_dict(ema_actor.ema_model.state_dict())
            if alternating:
                supermimic.obs_normalizer.freeze()
                supermimic.sync_ema_critic()

            sm_ev = evaluate_microduck(mj_model, actor, supermimic.obs_normalizer, dev, reward_fn = reward_fn, render_path = (out_path / 'microduck_supermimic.mp4') if (is_first_cycle and save_video) else None)
            if is_first_cycle:
                sm_final = sm_ev
                save_ckpt(ckpt_path, actor, extra = dict(final = sm_final))
            print(f'[SuperMimic c{cycle} END] ret={sm_ev["ev_return"]:.1f} | x={sm_ev["ev_x"]:+.2f}m | v={sm_ev["ev_speed"]:.3f} | clr={sm_ev["ev_clear_mm"]:.1f}mm | surv={sm_ev["ev_survival"]*100:.0f}% | t={time.perf_counter()-t0:.1f}s', flush = True)
        elif is_first_cycle:
            sm_ev = sm_final = evaluate_microduck(mj_model, actor, supermimic.obs_normalizer, dev, reward_fn = reward_fn)
            if not history:
                history.append(dict(phase = 'supermimic', cycle = cycle, iteration = 0, env_steps = total_steps, elapsed_s = round(time.perf_counter() - t0, 1), wm_loss = 0.0, **sm_final))
        else:
            sm_ev = None

        # ---- Phase B: On-Policy Policy Optimization (x-ppo + Co-trained World Model & Critic) ----

        if hpo_iterations > 0:
            ensure_po()
            cycle_po_lr = hpo_lr * (0.8 ** (cycle - 1)) if num_cycles > 1 else hpo_lr
            po.enter_phase(
                lr = cycle_po_lr,
                lr_end = cycle_po_lr * (0.2 if num_cycles > 1 else 0.1),
                total_steps = hpo_iterations,
                action_std = hpo_init_std,
                reset_actor_optimizer = True,
                reset_critic_optimizer = False,
            )

            train_envs.reset_all()
            warmup_iters = hpo_critic_warmup if (critic_loaded or not is_first_cycle or num_iterations > 0) else max(hpo_critic_warmup, 12)
            if exists(sm_ev) and sm_ev['ev_return'] > best_overall_return:
                best_overall_return = sm_ev['ev_return']
                save_ckpt(po_ckpt_path, actor, extra = dict(action_log_std = po.action_log_std.detach().cpu(), final = sm_ev))

            po.warmup_critic(
                get_state, step_env, hpo_rollout_steps,
                num_rollouts = warmup_iters,
                min_rollouts = 1,
                target_ev = hpo_critic_target_ev,
                verbose = True,
            )
            print(f'[{method_tag} c{cycle}] starting {hpo_iterations} iterations ({hpo_iterations * num_envs * hpo_rollout_steps} env steps, std={hpo_init_std:.3f}, lr={cycle_po_lr:.1e}, wm_updates={hpo_wm_updates}, replay_ratio={hpo_wm_replay_ratio:.2f})', flush = True)

            for po_it in range(1, hpo_iterations + 1):
                global_iter += 1
                stats = po.step(get_state, step_env, hpo_rollout_steps)
                if stats.wm_loss > 0.:
                    wm_loss = stats.wm_loss
                if use_contact_aux:
                    contact_stats = step_contact_aux(po.actor_optimizer, po.critic_optimizer, max_age = 12_000)
                    po.sync_target_critic()

                if po_it % hpo_eval_every == 0 or po_it == hpo_iterations:
                    ev = evaluate_microduck(mj_model, actor, supermimic.obs_normalizer, dev, reward_fn = reward_fn)
                    elapsed = time.perf_counter() - t0
                    c_extra, c_str = contact_log(contact_stats)
                    history.append(dict(
                        phase = policy_opt_method, cycle = cycle, iteration = global_iter, po_iteration = po_it,
                        env_steps = total_steps, elapsed_s = round(elapsed, 1),
                        action_std = round(stats.action_std, 4), max_abs_log_ratio = round(stats.max_abs_log_ratio, 4),
                        critic_ev = round(stats.critic_ev, 4), actor_loss = round(stats.actor_loss, 5),
                        critic_loss = round(stats.critic_loss, 5), wm_loss = round(stats.wm_loss, 5),
                        **c_extra,
                        **ev
                    ))
                    wm_str = f'wm {stats.wm_loss:.4f} | ' if hpo_wm_updates > 0 else ''
                    print(
                        f'[{method_tag} c{cycle}] it {po_it:3d} | steps {total_steps:6d} | {wm_str}{c_str}std {stats.action_std:.3f} | '
                        f'R² {stats.critic_ev:.2f} | max|lr| {stats.max_abs_log_ratio:.2f} | {format_gait(ev)} | {elapsed:5.1f}s',
                        flush = True,
                    )
                    if ev['ev_return'] > best_overall_return:
                        best_overall_return = ev['ev_return']
                        save_ckpt(po_ckpt_path, actor, extra = dict(action_log_std = po.action_log_std.detach().cpu()))

            po.sync_target_critic()
            ema_actor.ema_model.load_state_dict(actor.state_dict())
            buffer_warmed = True

            po_final = evaluate_microduck(mj_model, actor, supermimic.obs_normalizer, dev, reward_fn = reward_fn)
            print(f'[{method_tag} c{cycle} END] ret={po_final["ev_return"]:.1f} | x={po_final["ev_x"]:+.2f}m | v={po_final["ev_speed"]:.3f} | clr={po_final["ev_clear_mm"]:.1f}mm | surv={po_final["ev_survival"]*100:.0f}% | t={time.perf_counter()-t0:.1f}s', flush = True)

    if exists(po) and po_ckpt_path.exists():
        load_ckpt(po_ckpt_path)
        po_final = evaluate_microduck(mj_model, actor, supermimic.obs_normalizer, dev, reward_fn = reward_fn, render_path = (out_path / f'microduck_{policy_opt_method}.mp4') if save_video else None)
        save_ckpt(po_ckpt_path, actor, extra = dict(action_log_std = po.action_log_std.detach().cpu(), final = po_final, supermimic_final = sm_final))

    final = po_final if exists(po_final) else sm_final
    save_convergence_plot(history, out_path / 'convergence.png', method_label = method_tag, cmd_x = cmd_x)
    metrics_payload = dict(history = history, supermimic_final = sm_final, po_final = po_final, final = final, total_s = round(time.perf_counter() - t0, 1))
    (out_path / 'metrics.json').write_text(json.dumps(metrics_payload, indent = 2))
    print(f'[FINAL] supermimic_ret={sm_final["ev_return"]:.1f} -> final_ret={final["ev_return"]:.1f} | supermimic_x={sm_final["ev_x"]:.2f}m -> final_x={final["ev_x"]:.2f}m | total_time={time.perf_counter()-t0:.1f}s', flush = True)
    return metrics_payload

if __name__ == '__main__':
    fire.Fire(train)
