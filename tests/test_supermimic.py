import pytest
import torch
from torch import nn
import torch.nn.functional as F

from einops import rearrange, repeat
from x_mlps_pytorch import MLP
from torch_einops_utils import tree_map_tensor

from supermimic_pytorch import (
    WorldModel,
    LatentWorldModel,
    WorldModelEnsemble,
    LagrangianPrior,
    Actor,
    StructuredActor,
    HumanoidActor,
    Critic,
    SuperMimic,
    HistoryWindow,
    WelfordNormalizer,
    action_smoothness_penalty
)

# constants

UNITREE_OBS_DIMS = dict(
    joint_pos = 29,
    joint_vel = 29,
    base_ang_vel = 3,
    projected_gravity = 3
)

UNITREE_OBS_NOISE = dict(
    joint_pos = 0.01,
    joint_vel = 0.5,
    base_ang_vel = 0.2,
    projected_gravity = 0.05
)

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def has_grads(module):
    return any(exists(p.grad) for p in module.parameters())

def has_nonzero_grads(module):
    return any(exists(p.grad) and p.grad.abs().sum() > 0 for p in module.parameters())

def make_unitree_obs(*leading_dims):
    return {name: torch.randn(*leading_dims, dim) for name, dim in UNITREE_OBS_DIMS.items()}

def make_unitree_state(*leading_dims):
    return dict(
        state = torch.randn(*leading_dims, 71),
        observation = make_unitree_obs(*leading_dims)
    )

# 1. core e2e flow

@pytest.mark.parametrize('dict_state', (False, True))
@pytest.mark.parametrize('use_critic, use_ema, normed_mlp', (
    (False, False, False),
    (True, False, False),
    (True, True, True)
))
@pytest.mark.parametrize('use_history', (False, True))
def test_e2e_supermimic(dict_state, use_critic, use_ema, normed_mlp, use_history):
    batch_size = 2
    horizon = 4
    dim_state = 22 if dict_state else 16
    dim_action = 6
    dim_sim_context = 8
    dim_goal = 5
    dim_cond = 4

    def make_state(*leading_dims):
        if dict_state:
            return dict(
                pos = torch.randn(*leading_dims, 10),
                vel = torch.randn(*leading_dims, 12)
            )
        return torch.randn(*leading_dims, dim_state)

    noise_scale = dict(pos = 0.05, vel = 0.2) if dict_state else 0.05

    world_model = WorldModel(
        dim_state = dim_state,
        dim_action = dim_action,
        dim_sim_context = dim_sim_context,
        dim_hiddens = (16, 16),
        normed_mlp = normed_mlp,
        pred_reward = True,
        pred_terminal = True
    )

    state = make_state(batch_size)
    sim_context = torch.randn(batch_size, dim_sim_context)

    # zero-init residual head starts as identity dynamics

    pred = world_model(state, torch.randn(batch_size, dim_action), sim_context)

    if dict_state:
        assert torch.allclose(pred.state['pos'], state['pos'])
    else:
        assert torch.allclose(pred.state, state)

    # autoregressive world model rollout fit

    wm_loss, preds, _ = world_model.rollout(
        state,
        torch.randn(batch_size, horizon, dim_action),
        make_state(batch_size, horizon),
        sim_context,
        next_terminals = torch.randint(0, 2, (batch_size, horizon)).float(),
        next_rewards = torch.randn(batch_size, horizon)
    )

    assert len(preds) == horizon

    wm_loss.backward()
    assert has_grads(world_model)
    world_model.zero_grad()

    # imagine rollout + critic + actor bptt

    obs_history = HistoryWindow(4, pad_mode = 'replicate') if use_history else None
    action_history = HistoryWindow(1, dim_action, lag = 1, pad_mode = 'learned') if use_history else None

    dim_actor_obs = (4 * dim_state + dim_action) if use_history else dim_state
    actor = MLP(dim_actor_obs + dim_goal + dim_cond, 32, dim_action, activation = nn.GELU())

    critic = None
    if use_critic:
        critic = Critic(
            dim_state = dim_state,
            dim_goal = dim_goal,
            dim_sim_context = dim_sim_context,
            dim_hiddens = (16,),
            normed_mlp = normed_mlp
        )

    supermimic = SuperMimic(
        actor = actor,
        world_model = world_model,
        critic = critic,
        use_ema_critic = use_ema,
        observation_noise_scale = noise_scale,
        obs_history = obs_history,
        action_history = action_history,
        action_smoothness_weight = 0.1 if use_history else 0.
    )

    goals = torch.randn(batch_size, horizon + 1, dim_goal)
    cond = torch.randn(batch_size, dim_cond)
    past_actions = torch.randn(batch_size, dim_action) if use_history else None

    rollout = supermimic(
        state,
        sim_context,
        actor_goals = goals,
        actor_cond = cond,
        past_actions = past_actions,
        num_rollout_timesteps = horizon
    )

    assert rollout.actions.shape == (batch_size, horizon, dim_action)
    assert rollout.rewards.shape == (batch_size, horizon)
    assert rollout.terminals.shape == (batch_size, horizon)

    if use_critic:
        critic_loss = supermimic.critic_loss(
            rollout.states,
            rollout.rewards,
            rollout.terminals,
            goals = goals,
            sim_context = sim_context
        )
        critic_loss.backward()

        assert has_grads(critic)
        critic.zero_grad()
        supermimic.update_ema()

    final_state = tree_map_tensor(lambda t: t[:, -1], rollout.states) if use_critic else None
    final_goal = goals[:, -1] if use_critic else None

    actor_loss = supermimic.actor_loss(
        rollout.rewards,
        rollout.terminals,
        final_state = final_state,
        final_goal = final_goal,
        sim_context = sim_context,
        actions = rollout.actions,
        past_actions = past_actions
    )
    actor_loss.backward()

    assert has_nonzero_grads(actor)
    assert not has_grads(world_model)

    if use_critic:
        assert not has_grads(critic)
        assert not has_grads(supermimic.target_critic)

@pytest.mark.parametrize('world_model_gru', (False, True))
@pytest.mark.parametrize('policy_gru', (False, True))
@pytest.mark.parametrize('sim_context_dropout', (0., 0.5))
def test_e2e_gru_world_model_and_policy(world_model_gru, policy_gru, sim_context_dropout):
    batch_size, past_len, horizon = 2, 3, 4
    dim_state, dim_action, dim_ctx, dim_goal, dim_cond = 16, 6, 8, 5, 4

    world_model = WorldModel(
        dim_state = dim_state,
        dim_action = dim_action,
        dim_sim_context = dim_ctx,
        dim_hiddens = (16, 16),
        pred_reward = True,
        pred_terminal = True,
        use_gru = world_model_gru,
        sim_context_dropout = sim_context_dropout
    )

    actor = Actor(
        dim_state + dim_goal + dim_cond,
        32,
        dim_action,
        activation = nn.GELU(),
        use_gru = policy_gru
    )

    critic = Critic(dim_state = dim_state, dim_goal = dim_goal, dim_sim_context = dim_ctx, dim_hiddens = (16,))
    supermimic = SuperMimic(actor = actor, world_model = world_model, critic = critic)

    state = torch.randn(batch_size, dim_state)
    sim_context = torch.randn(batch_size, dim_ctx)
    past_states = torch.randn(batch_size, past_len, dim_state)
    past_actions = torch.randn(batch_size, past_len, dim_action)
    past_mask = torch.tensor([[False, True, True], [True, True, True]])

    world_model_loss, _, _ = world_model.rollout(
        state,
        torch.randn(batch_size, horizon, dim_action),
        torch.randn(batch_size, horizon, dim_state),
        sim_context,
        next_terminals = torch.randint(0, 2, (batch_size, horizon)).float(),
        next_rewards = torch.randn(batch_size, horizon),
        past_states = past_states,
        past_actions = past_actions,
        past_mask = past_mask
    )
    world_model_loss.backward()
    assert has_grads(world_model)
    world_model.zero_grad()

    goals = torch.randn(batch_size, horizon + 1, dim_goal)
    cond = torch.randn(batch_size, dim_cond)
    rollout_ctx = None if sim_context_dropout > 0. else sim_context

    rollout = supermimic(
        state,
        rollout_ctx,
        actor_goals = goals,
        actor_cond = cond,
        past_obs = past_states,
        past_actions = past_actions,
        past_mask = past_mask,
        past_actor_goals = torch.randn(batch_size, past_len, dim_goal),
        num_rollout_timesteps = horizon
    )

    actor_loss = supermimic.actor_loss(
        rollout.rewards,
        rollout.terminals,
        final_state = rollout.states[:, -1],
        final_goal = goals[:, -1],
        sim_context = sim_context
    )
    actor_loss.backward()

    assert has_nonzero_grads(actor)
    if policy_gru:
        assert has_nonzero_grads(actor.gru)
    assert not has_grads(world_model)

# 2. discrete & multi-discrete actions

@pytest.mark.parametrize('num_discrete_actions, split_actor_output', (
    (4, False),
    ((4, 3), False),
    ((4, 3), True)
))
def test_e2e_discrete_actions(num_discrete_actions, split_actor_output):
    action_dims = num_discrete_actions if isinstance(num_discrete_actions, tuple) else (num_discrete_actions,)
    total_dim = sum(action_dims)

    world_model = WorldModel(
        dim_state = 8,
        num_discrete_actions = num_discrete_actions,
        dim_sim_context = 0,
        dim_hiddens = (16,),
        pred_residual_state = False,
        pred_reward = True,
        pred_terminal = True
    )

    state = torch.randn(3, 8)
    per_head = [torch.randint(0, n, (3, 4)) for n in action_dims]
    action_indices = torch.stack(per_head, dim = -1) if len(action_dims) > 1 else per_head[0]

    wm_loss, _, _ = world_model.rollout(
        state,
        action_indices,
        torch.randn(3, 4, 8),
        next_terminals = torch.randint(0, 2, (3, 4)).float(),
        next_rewards = torch.randn(3, 4)
    )
    wm_loss.backward()

    assert has_grads(world_model)
    world_model.zero_grad()

    mlp = MLP(8 + total_dim, 16, total_dim, activation = nn.GELU())

    class SplitActor(nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, x):
            return self.net(x).split(action_dims, dim = -1)

    actor = SplitActor(mlp) if split_actor_output else mlp

    critic = Critic(
        dim_state = 8,
        dim_goal = 0,
        dim_sim_context = 0,
        dim_hiddens = (16,)
    )

    supermimic = SuperMimic(
        actor = actor,
        world_model = world_model,
        critic = critic,
        use_ema_critic = True,
        action_history = 1,
        action_smoothness_weight = 0.05
    )

    rollout = supermimic(
        state,
        past_actions = action_indices[:, 0],
        num_rollout_timesteps = 4
    )

    assert rollout.states.shape == (3, 5, 8)
    assert rollout.actions.shape == (3, 4, total_dim)

    actor_loss = supermimic.actor_loss(
        rollout.rewards,
        rollout.terminals,
        final_state = rollout.states[:, -1],
        actions = rollout.actions,
        past_actions = action_indices[:, 0]
    )
    actor_loss.backward()

    assert has_grads(actor)
    assert not has_grads(world_model)
    assert not has_grads(critic)
    assert not has_grads(supermimic.target_critic)

# 3. Unitree G1 asymmetric POMDP

@pytest.mark.parametrize('mode', ('motion', 'velocity'))
@pytest.mark.parametrize('pad_mode', ('zero', 'replicate', 'learned'))
@pytest.mark.parametrize('action_window', (1, 10))
@pytest.mark.parametrize('world_model_gru', (False, True))
@pytest.mark.parametrize('policy_gru', (False, True))
def test_e2e_unitree_humanoid(mode, pad_mode, action_window, world_model_gru, policy_gru):
    batch_size = 2
    horizon = 5
    num_goal_frames = 10

    world_model = WorldModel(
        dim_state = 71 + 64,
        dim_action = 29,
        dim_sim_context = 33,
        dim_hiddens = (32,),
        pred_residual_state = False,
        use_gru = world_model_gru
    )

    actor = HumanoidActor(
        dim_obs = 64,
        num_obs_frames = 10,
        num_action_frames = action_window,
        num_goal_frames = num_goal_frames,
        dim_hiddens = (16,),
        dim_velocity_hiddens = (16,),
        use_gru = policy_gru
    )

    critic = Critic(
        dim_state = 71,
        dim_goal = 71 if mode == 'motion' else 0,
        dim_sim_context = 33,
        dim_hiddens = (16,)
    )

    obs_history = HistoryWindow(10, UNITREE_OBS_DIMS, pad_mode = pad_mode)
    action_history = HistoryWindow(action_window, 29, lag = 1, pad_mode = pad_mode)

    supermimic = SuperMimic(
        actor = actor,
        world_model = world_model,
        critic = critic,
        use_ema_critic = True,
        actor_obs_key = 'observation',
        critic_state_key = 'state',
        obs_history = obs_history,
        action_history = action_history,
        goal_window = num_goal_frames if mode == 'motion' else None,
        observation_noise_scale = UNITREE_OBS_NOISE,
        action_smoothness_weight = 0.1
    )

    sim_context = torch.randn(batch_size, 33)
    goals = torch.randn(batch_size, horizon + num_goal_frames, 71) if mode == 'motion' else None
    command = torch.randn(batch_size, 3) if mode == 'velocity' else None

    rollout = supermimic(
        make_unitree_state(batch_size),
        sim_context,
        actor_goals = goals,
        actor_cond = command,
        num_rollout_timesteps = horizon
    )

    assert rollout.states['state'].shape == (batch_size, horizon + 1, 71)
    assert rollout.actions.shape == (batch_size, horizon, 29)

    if mode == 'motion':
        rewards = -(rollout.states['state'][:, 1:] - goals[:, 1 : horizon + 1]).square().mean(dim = -1)
    else:
        rewards = -rollout.states['observation']['joint_vel'][:, 1:].square().mean(dim = -1)

    critic_loss = supermimic.critic_loss(
        rollout.states,
        rewards,
        rollout.terminals,
        goals = goals,
        sim_context = sim_context
    )
    critic_loss.backward()

    assert has_grads(critic)
    critic.zero_grad()
    supermimic.update_ema()

    final_state = tree_map_tensor(lambda t: t[:, -1], rollout.states)
    final_goal = goals[:, horizon] if exists(goals) else None

    actor_loss = supermimic.actor_loss(
        rewards,
        rollout.terminals,
        final_state = final_state,
        final_goal = final_goal,
        sim_context = sim_context,
        actions = rollout.actions
    )
    actor_loss.backward()

    assert has_nonzero_grads(actor)
    assert not has_grads(world_model)
    assert not has_grads(critic)
    assert not has_grads(supermimic.target_critic)

    if pad_mode == 'learned':
        assert has_nonzero_grads(obs_history)
        assert has_nonzero_grads(action_history)

def test_analytic_state_to_obs_matches_parallel_unfold():
    batch_size = 2
    horizon = 4

    world_model = WorldModel(
        dim_state = 71,
        dim_action = 29,
        dim_sim_context = 33,
        dim_hiddens = (16,),
        pred_residual_state = False
    )

    actor = HumanoidActor(
        dim_obs = 64,
        num_obs_frames = 10,
        num_action_frames = 1,
        num_goal_frames = 10,
        dim_hiddens = (16,)
    )

    def analytic_obs(state, sim_context):
        return dict(
            joint_pos = state[:, 7:36] - sim_context[:, 1:30],
            joint_vel = state[:, 42:71],
            base_ang_vel = state[:, 39:42],
            projected_gravity = state[:, 3:6]
        )

    supermimic = SuperMimic(
        actor = actor,
        world_model = world_model,
        state_to_obs = analytic_obs,
        obs_history = HistoryWindow(10, 64, pad_mode = 'learned'),
        action_history = HistoryWindow(1, 29, lag = 1, pad_mode = 'learned'),
        goal_window = 10,
        action_smoothness_weight = 0.1
    )

    sim_context = torch.randn(batch_size, 33)
    goals = torch.randn(batch_size, horizon + 10, 71)

    rollout = supermimic(
        torch.randn(batch_size, 71),
        sim_context,
        actor_goals = goals,
        num_rollout_timesteps = horizon
    )

    # verify streaming rollout matches parallel torch.unfold

    with torch.no_grad():
        flat_states = rearrange(rollout.states[:, :-1], 'b t d -> (b t) d')
        flat_context = repeat(sim_context, 'b c -> (b t) c', t = horizon)
        obs_seq = tree_map_tensor(
            lambda t: rearrange(t, '(b t) d -> b t d', b = batch_size),
            analytic_obs(flat_states, flat_context)
        )

        parallel_actions = actor(
            supermimic.obs_history(obs_seq),
            goal = supermimic.goal_window(goals)[:, :horizon],
            past_action = supermimic.action_history(rollout.actions)
        )

    assert torch.allclose(parallel_actions, rollout.actions, atol = 1e-5)

    rewards = -(rollout.states[:, 1:] - goals[:, 1 : horizon + 1]).square().mean(dim = -1)
    actor_loss = supermimic.actor_loss(rewards, rollout.terminals, actions = rollout.actions)
    actor_loss.backward()

    assert has_nonzero_grads(actor)
    assert has_nonzero_grads(supermimic.obs_history)
    assert has_nonzero_grads(supermimic.action_history)
    assert not has_grads(world_model)

# 4. HistoryWindow & action smoothness

@pytest.mark.parametrize('pad_mode, per_slot_pad', (
    ('zero', False),
    ('replicate', False),
    ('learned', False),
    ('learned', True)
))
def test_history_window_unfold_and_streaming(pad_mode, per_slot_pad):
    batch_size = 2
    seq_len = 7

    obs_window = HistoryWindow(4, UNITREE_OBS_DIMS, pad_mode = pad_mode, per_slot_pad = per_slot_pad)
    action_window = HistoryWindow(2, 29, lag = 1, pad_mode = pad_mode, per_slot_pad = per_slot_pad)

    if pad_mode == 'learned':
        with torch.no_grad():
            obs_window.pad_embed.normal_(std = 0.5)
            action_window.pad_embed.normal_(std = 0.5)

    obs_seq = make_unitree_obs(batch_size, seq_len)
    action_seq = torch.randn(batch_size, seq_len, 29)

    past_obs = make_unitree_obs(batch_size, 2)
    past_actions = torch.randn(batch_size, 2, 29)
    past_mask = torch.tensor([[True, True], [False, False]])

    episode_starts = torch.zeros(batch_size, seq_len, dtype = torch.bool)
    episode_starts[1, 3] = True

    batched_obs = obs_window(obs_seq, past = past_obs, past_mask = past_mask, episode_starts = episode_starts)
    batched_actions = action_window(action_seq, past = past_actions, past_mask = past_mask, episode_starts = episode_starts)

    assert batched_obs['joint_pos'].shape == (batch_size, seq_len, 4, 29)
    assert batched_actions.shape == (batch_size, seq_len, 2, 29)

    # stream step by step and assert exact equivalence

    obs_cache = obs_window.push(past_obs, mask = past_mask)
    action_cache = action_window.push(past_actions, mask = past_mask)

    streamed_obs = []
    streamed_actions = []

    for t in range(seq_len):
        done = episode_starts[:, t]
        step_obs = tree_map_tensor(lambda x: x[:, t], obs_seq)

        obs_win, obs_cache = obs_window.step(step_obs, obs_cache, reset = done)
        action_cache = action_window.reset(action_cache, done)
        act_win = action_window.read(action_cache)
        action_cache = action_window.push(action_seq[:, t], action_cache)

        streamed_obs.append(obs_win)
        streamed_actions.append(act_win)

    for key in UNITREE_OBS_DIMS:
        stacked = torch.stack([o[key] for o in streamed_obs], dim = 1)
        assert torch.allclose(batched_obs[key], stacked)

    assert torch.allclose(batched_actions, torch.stack(streamed_actions, dim = 1))

    if pad_mode == 'learned':
        loss = sum(o['joint_pos'].sum() for o in streamed_obs) + torch.stack(streamed_actions).sum()
        loss.backward()

        assert obs_window.pad_embed.grad.abs().sum() > 0
        assert action_window.pad_embed.grad.abs().sum() > 0

@pytest.mark.parametrize('lag', (1, 2, 3))
def test_history_window_arbitrary_lag_streaming(lag):
    batch_size, seq_len, dim = 2, 8, 5
    win = HistoryWindow(3, dim, lag = lag, pad_mode = 'replicate')

    seq = torch.randn(batch_size, seq_len, dim)
    past = torch.randn(batch_size, 4, dim)
    past_mask = torch.tensor([[True, True, True, True], [False, False, True, True]])
    episode_starts = torch.zeros(batch_size, seq_len, dtype = torch.bool)
    episode_starts[0, 4] = True

    batched = win(seq, past = past, past_mask = past_mask, episode_starts = episode_starts)

    cache = win.init_cache(batch_size, past = past, mask = past_mask)
    streamed = []

    for t in range(seq_len):
        cache = win.reset(cache, episode_starts[:, t])
        streamed.append(win.read(cache))
        cache = win.push(seq[:, t], cache)

    assert torch.allclose(batched, torch.stack(streamed, dim = 1))

    with pytest.raises(AssertionError):
        win.step(seq[:, 0])

    with pytest.raises(AssertionError):
        win(seq, episode_starts = torch.zeros(batch_size, seq_len + 1, dtype = torch.bool))

def test_future_window_and_action_smoothness():
    batch_size = 2
    seq_len = 6
    dim = 4

    goals = torch.randn(batch_size, seq_len + 2, dim)
    future_window, valid_mask = HistoryWindow(3, future = True)(goals, return_mask = True)

    future_window = future_window[:, :seq_len]
    valid_mask = valid_mask[:, :seq_len]

    assert future_window.shape == (batch_size, seq_len, 3, dim)
    assert valid_mask.all()
    assert torch.allclose(future_window[:, 2], goals[:, 2:5])

    # first and second order action smoothness

    actions = torch.randn(batch_size, seq_len, dim, requires_grad = True)
    past = torch.randn(batch_size, 2, dim)

    penalty_order1 = action_smoothness_penalty(actions, order = 1)
    assert torch.allclose(penalty_order1[:, 0], torch.zeros(batch_size))
    assert torch.allclose(penalty_order1[:, 1:], (actions[:, 1:] - actions[:, :-1]).square().sum(dim = -1))

    penalty_with_past = action_smoothness_penalty(actions, past_actions = past[:, -1], order = 1)
    assert torch.allclose(penalty_with_past[:, 0], (actions[:, 0] - past[:, -1]).square().sum(dim = -1))

    penalty_order2 = action_smoothness_penalty(actions, past_actions = past, order = 2)
    assert torch.allclose(penalty_order2[:, 0], (actions[:, 0] - 2 * past[:, 1] + past[:, 0]).square().sum(dim = -1))

    # episode boundaries zero out cross-episode penalty

    episode_starts = torch.zeros(batch_size, seq_len, dtype = torch.bool)
    episode_starts[0, 3] = True
    past_mask = torch.tensor([[True, True], [False, False]])

    penalty_reset = action_smoothness_penalty(
        actions,
        past_actions = past,
        past_mask = past_mask,
        episode_starts = episode_starts
    )

    assert penalty_reset[0, 0] > 0.
    assert penalty_reset[1, 0] == 0.
    assert penalty_reset[0, 3] == 0.
    assert penalty_reset[1, 3] > 0.

    penalty_with_past.sum().backward()
    assert exists(actions.grad)
    assert actions.grad.abs().sum() > 0

def test_single_state_single_action_and_compat():
    world_model = WorldModel(
        dim_state = 8,
        dim_action = 2,
        dim_sim_context = 0,
        dim_hiddens = (16,),
        pred_reward = True
    )

    for obs_window, action_window in ((None, None), (1, 0), (1, 1)):
        dim_in = 8 + 2 * (action_window or 0)
        actor = MLP(dim_in, 16, 2, activation = nn.GELU())

        supermimic = SuperMimic(
            actor = actor,
            world_model = world_model,
            obs_history = obs_window,
            action_history = action_window
        )

        rollout = supermimic(torch.randn(2, 8), num_rollout_timesteps = 4)

        assert rollout.states.shape == (2, 5, 8)
        assert rollout.actions.shape == (2, 4, 2)

        supermimic.actor_loss(rollout.rewards, rollout.terminals).backward()
        assert has_nonzero_grads(actor)

    # dict-of-tensors observation_noise_scale buffer + schema validation

    dict_world_model = WorldModel(
        dim_state = 10,
        dim_action = 2,
        dim_sim_context = 0,
        dim_hiddens = (16,),
        pred_reward = True
    )

    dict_supermimic = SuperMimic(
        actor = MLP(10, 16, 2, activation = nn.GELU()),
        world_model = dict_world_model,
        observation_noise_scale = dict(
            pos = torch.full((4,), 0.05),
            vel = torch.full((6,), 0.1)
        )
    )

    assert dict_supermimic.observation_noise_scale.shape == (10,)

    dict_state = dict(pos = torch.randn(2, 4), vel = torch.randn(2, 6))
    rollout = dict_supermimic(dict_state, num_rollout_timesteps = 3)
    assert rollout.states['pos'].shape == (2, 4, 4)

@pytest.mark.parametrize('use_termination_fn', (False, True))
def test_analytic_reward_and_optional_terminal(use_termination_fn):
    world_model = WorldModel(
        dim_state = 6,
        dim_action = 2,
        dim_sim_context = 0,
        dim_hiddens = (16,),
        pred_reward = False,
        pred_terminal = False
    )

    actor = MLP(6, 16, 2, activation = nn.GELU())
    critic = Critic(dim_state = 6, dim_goal = 0, dim_sim_context = 0, dim_hiddens = (16,))

    def reward_fn(next_states, references, actions, **kwargs):
        return -(next_states - references).square().mean(dim = -1) - 0.01 * actions.square().mean(dim = -1)

    termination_fn = (lambda next_states, references: (next_states[..., 0] < -10.).float()) if use_termination_fn else None

    supermimic = SuperMimic(
        actor = actor,
        world_model = world_model,
        critic = critic,
        reward_fn = reward_fn,
        termination_fn = termination_fn
    )

    refs = torch.randn(2, 4, 6)
    rollout = supermimic(torch.randn(2, 6), references = refs, num_rollout_timesteps = 4)

    assert rollout.rewards.shape == (2, 4)
    assert exists(rollout.terminals) == use_termination_fn

    critic_loss = supermimic.critic_loss(rollout.states, rollout.rewards, rollout.terminals)
    critic_loss.backward()
    assert has_grads(critic)
    critic.zero_grad()

    actor_loss = supermimic.actor_loss(rollout.rewards, rollout.terminals, final_state = rollout.states[:, -1])
    actor_loss.backward()
    assert has_nonzero_grads(actor)
    assert not has_grads(world_model)
    assert not has_grads(critic)

# 8. explorative rollouts (Gladstone et al., 2026)

def test_sample_explorative_latent():
    from supermimic_pytorch.supermimic import sample_explorative_latent

    # even k: exact (+z, -z) pairs
    z = rearrange(sample_explorative_latent(3, 4, 8, scale = 0.25), '(b k) d -> b k d', k = 4)
    assert torch.allclose(z[:, :2], -z[:, 2:])

    # odd k: exact antipodal prefix
    z_odd = rearrange(sample_explorative_latent(3, 3, 8, scale = 0.25), '(b k) d -> b k d', k = 3)
    assert torch.allclose(z_odd[:, 0], -z_odd[:, 2])

    # iid disables pairing
    z_iid = rearrange(sample_explorative_latent(3, 4, 8, antithetic = False, scale = 0.25), '(b k) d -> b k d', k = 4)
    assert not torch.allclose(z_iid[:, :2], -z_iid[:, 2:])

    # k = 1 or scale = 0 returns zeros
    assert torch.equal(sample_explorative_latent(3, 1, 4, scale = 0.25), torch.zeros(3, 4))
    assert torch.equal(sample_explorative_latent(3, 4, 4, scale = 0.), torch.zeros(12, 4))

@pytest.mark.parametrize('dict_state', (False, True))
@pytest.mark.parametrize('dim_explorative_latent', (1, 4))
@pytest.mark.parametrize('num_explorative_rollouts', (None, 1, 2, 4))
def test_explorative_rollouts(dict_state, dim_explorative_latent, num_explorative_rollouts):
    batch_size = 3
    horizon = 4
    dim_state = 10 if dict_state else 6
    dim_action = 2
    dim_goal = 4

    def make_state(*leading):
        if dict_state:
            return dict(pos = torch.randn(*leading, 4), vel = torch.randn(*leading, 6))
        return torch.randn(*leading, dim_state)

    world_model = WorldModel(
        dim_state = dim_state,
        dim_action = dim_action,
        dim_sim_context = 0,
        dim_hiddens = (16,),
        pred_reward = True,
        pred_terminal = True
    )
    with torch.no_grad():
        world_model.to_state_pred.weight.normal_(0., 0.1)

    actor = MLP(dim_state + dim_goal + dim_explorative_latent, 16, dim_action, activation = nn.GELU())
    critic = Critic(dim_state = dim_state, dim_goal = dim_goal, dim_sim_context = 0, dim_hiddens = (16,))

    supermimic = SuperMimic(
        actor = actor,
        world_model = world_model,
        critic = critic,
        use_ema_critic = True,
        num_explorative_rollouts = num_explorative_rollouts,
        dim_explorative_latent = dim_explorative_latent,
        explorative_latent_scale = 0.25
    )

    expected_k = default(num_explorative_rollouts, 2)
    assert supermimic.num_explorative_rollouts == expected_k

    state = make_state(batch_size)
    goals = torch.randn(batch_size, horizon + 1, dim_goal)

    rollout = supermimic(state, actor_goals = goals, num_rollout_timesteps = horizon)
    assert rollout.actions.shape == (batch_size * expected_k, horizon, dim_action)
    assert rollout.rewards.shape == (batch_size * expected_k, horizon)

    # critic_loss & actor_loss auto-align (b, ...) goals to (b * k, ...)
    critic_loss = supermimic.critic_loss(rollout.states, rollout.rewards, rollout.terminals, goals = goals)
    critic_loss.backward()
    assert has_nonzero_grads(critic)
    critic.zero_grad()

    final_state = tree_map_tensor(lambda t: t[:, -1], rollout.states)
    actor_loss = supermimic.actor_loss(
        rollout.rewards,
        rollout.terminals,
        final_state = final_state,
        final_goal = goals[:, -1]
    )
    actor_loss.backward()
    assert has_nonzero_grads(actor)
    assert not has_grads(world_model)
    assert not has_grads(critic)

    # verify turning off per-call with num_explorative_rollouts = 1 restores (b, ...) shapes
    off_rollout = supermimic(state, actor_goals = goals, num_rollout_timesteps = horizon, num_explorative_rollouts = 1)
    assert off_rollout.actions.shape == (batch_size, horizon, dim_action)

def test_explorative_humanoid_actor_and_adversarial():
    from supermimic_pytorch import AdversarialCritic, AdversarialSuperMimic

    world_model = WorldModel(dim_state = 16, dim_action = 4, dim_sim_context = 3, dim_hiddens = (16,), pred_reward = True, pred_terminal = False)
    actor = HumanoidActor(
        dim_obs = 16,
        dim_action = 4,
        dim_goal = 8,
        num_obs_frames = 2,
        num_goal_frames = 2,
        dim_latent = 8,
        dim_explorative_latent = 4,
        dim_hiddens = (16,),
        dim_velocity_hiddens = (16,)
    )

    # deployment without explorative_latent defaults cleanly to zeros
    obs = torch.randn(2, 2, 16)
    goal = torch.randn(2, 2, 8)
    assert torch.allclose(actor(obs, goal = goal), actor(obs, goal = goal, explorative_latent = torch.zeros(2, 4)))

    supermimic = SuperMimic(
        actor = actor,
        world_model = world_model,
        obs_history = HistoryWindow(2, pad_mode = 'replicate'),
        goal_window = HistoryWindow(2, future = True, pad_mode = 'replicate'),
        dim_explorative_latent = 4,
        explorative_latent_scale = 0.2
    )
    assert supermimic.num_explorative_rollouts == 2

    motion_critic = AdversarialCritic(dim_feature = 16, dim_cond = 3, dim_hiddens = (16,))
    adv = AdversarialSuperMimic(supermimic, motion_critic = motion_critic, motion_reward_weight = 0.5)

    state = torch.randn(2, 16)
    sim_context = torch.randn(2, 3)
    goals = torch.randn(2, 5, 8)
    rollout = adv(state, sim_context = sim_context, actor_goals = goals, motion_cond = sim_context, num_rollout_timesteps = 3)
    assert rollout.actions.shape == (4, 3, 4)

    loss = adv.actor_loss(rollout.rewards, sim_context = sim_context)
    loss.backward()
    assert has_nonzero_grads(actor)
    assert not has_grads(world_model)
    assert not has_grads(motion_critic)

@pytest.mark.parametrize('dict_state', (False, True))
@pytest.mark.parametrize('dim_explorative_latent', (1, 4))
@pytest.mark.parametrize('num_explorative_rollouts', (None, 1, 2, 4))
@pytest.mark.parametrize('antithetic', (True, False))
def test_explorative_world_model(dict_state, dim_explorative_latent, num_explorative_rollouts, antithetic):
    from supermimic_pytorch.supermimic import flatten_state

    batch_size = 3
    horizon = 4
    dim_state = 10 if dict_state else 6
    dim_action = 2

    def make_state(*leading):
        if dict_state:
            return dict(pos = torch.randn(*leading, 4), vel = torch.randn(*leading, 6))
        return torch.randn(*leading, dim_state)

    world_model = WorldModel(
        dim_state = dim_state,
        dim_action = dim_action,
        dim_sim_context = 0,
        dim_hiddens = (16,),
        pred_reward = True,
        pred_terminal = True,
        num_explorative_rollouts = num_explorative_rollouts,
        dim_explorative_latent = dim_explorative_latent,
        explorative_latent_scale = 0.25,
        antithetic_explorative_latent = antithetic
    )
    with torch.no_grad():
        world_model.to_state_pred.weight.normal_(0., 0.1)

    expected_k = default(num_explorative_rollouts, 2)
    assert world_model.num_explorative_rollouts == expected_k

    state = make_state(batch_size)
    actions = torch.randn(batch_size, horizon, dim_action)
    next_states = make_state(batch_size, horizon)
    next_terminals = torch.randint(0, 2, (batch_size, horizon)).float()
    next_rewards = torch.randn(batch_size, horizon)

    # deployment without explorative_latent defaults cleanly to zeros
    pred_default = world_model(state, actions[:, 0])
    pred_zero = world_model(state, actions[:, 0], explorative_latent = torch.zeros(batch_size, dim_explorative_latent))
    assert torch.allclose(flatten_state(pred_default.state), flatten_state(pred_zero.state))

    # rollout loss & gradients
    loss, preds, losses = world_model.rollout(state, actions, next_states, next_terminals = next_terminals, next_rewards = next_rewards)
    assert loss.ndim == 0
    assert len(preds) == horizon and len(losses) == horizon
    assert flatten_state(preds[-1].state).shape == (batch_size * expected_k, dim_state)

    loss.backward()
    assert has_nonzero_grads(world_model)
    world_model.zero_grad()

    # scale = 0 matches k = 1 exactly
    with torch.no_grad():
        loss_zero, _, _ = world_model.rollout(state, actions, next_states, next_terminals = next_terminals, next_rewards = next_rewards, explorative_latent_scale = 0.)
        loss_k1, preds_k1, _ = world_model.rollout(state, actions, next_states, next_terminals = next_terminals, next_rewards = next_rewards, num_explorative_rollouts = 1)
    assert torch.allclose(loss_zero, loss_k1, atol = 1e-6)
    assert flatten_state(preds_k1[-1].state).shape == (batch_size, dim_state)

def test_supermimic_wm_explorative_latent():
    world_model = WorldModel(
        dim_state = 6,
        dim_action = 2,
        dim_sim_context = 0,
        dim_hiddens = (16,),
        pred_reward = True,
        pred_terminal = True,
        dim_explorative_latent = 4,
        explorative_latent_scale = 0.25
    )
    with torch.no_grad():
        world_model.to_state_pred.weight.normal_(0., 0.1)

    actor = MLP(6, 16, 2, activation = nn.GELU())
    supermimic = SuperMimic(
        actor = actor,
        world_model = world_model,
        num_explorative_rollouts = 2,
        dim_explorative_latent = 0,
        wm_explorative_latent_scale = 0.25
    )

    state = torch.randn(3, 6)
    rollout = supermimic(state, num_rollout_timesteps = 4)
    assert rollout.states.shape == (6, 5, 6)

    # wm_latent is shared across the k actor rollouts -> identical trajectories when actor has no latent
    states_bk = rearrange(rollout.states, '(b k) t d -> b k t d', k = 2)
    assert torch.allclose(states_bk[:, 0], states_bk[:, 1])

    actor_loss = supermimic.actor_loss(rollout.rewards, rollout.terminals)
    actor_loss.backward()
    assert has_nonzero_grads(actor)
    assert not has_grads(world_model)

# 9. per-rollout median gradient clipping (Dang & Edelkamp, 2026)

def test_median_grad_clip():
    torch.manual_seed(0)

    wm = WorldModel(dim_state = 6, dim_action = 2, dim_sim_context = 0, dim_hiddens = (16,), pred_reward = True, pred_terminal = True)
    with torch.no_grad():
        wm.to_state_pred.weight.normal_(0., 0.15)

    actor = MLP(6, 16, 2, activation = nn.GELU())
    critic = Critic(dim_state = 6, dim_goal = 0, dim_sim_context = 0, dim_hiddens = (16,))
    state, scales = torch.randn(5, 6), torch.ones(5, 1)
    scales[0] = 500.

    # default (None): off at horizon <= 32, auto-enabled at horizon > 32

    sm_auto = SuperMimic(actor = actor, world_model = wm, critic = critic)
    assert not exists(sm_auto.use_median_grad_clip)

    r32 = sm_auto(state, num_rollout_timesteps = 32)
    assert not exists(sm_auto._action_probe)
    sm_auto.actor_loss(r32.rewards, r32.terminals, final_state = r32.states[:, -1]).backward()
    assert has_nonzero_grads(actor) and not has_grads(wm) and not has_grads(critic)

    actor.zero_grad()
    r33 = sm_auto(state, num_rollout_timesteps = 33)
    assert exists(sm_auto._action_probe)
    sm_auto.actor_loss(r33.rewards * scales, r33.terminals, final_state = r33.states[:, -1]).backward()
    clipped_norm = next(actor.parameters()).grad.norm()

    # explicit False disables even at horizon > 32

    actor.zero_grad()
    sm_off = SuperMimic(actor = actor, world_model = wm, critic = critic, use_median_grad_clip = False)
    r33_off = sm_off(state, num_rollout_timesteps = 33)
    assert not exists(sm_off._action_probe)
    sm_off.actor_loss(r33_off.rewards * scales, r33_off.terminals, final_state = r33_off.states[:, -1]).backward()
    assert clipped_norm < next(actor.parameters()).grad.norm() * 0.5

    # explicit True enables at short horizon + explorative rollouts (k = 2)

    exp_actor = MLP(6 + 4, 16, 2, activation = nn.GELU())
    sm_exp = SuperMimic(actor = exp_actor, world_model = wm, num_explorative_rollouts = 2, dim_explorative_latent = 4, use_median_grad_clip = True)
    r_exp = sm_exp(state, num_rollout_timesteps = 4)
    sm_exp.actor_loss(r_exp.rewards, r_exp.terminals).backward()
    assert has_nonzero_grads(exp_actor) and not has_grads(wm)

# 10. rollout loss temporal decay (Hansen et al. 2024) & input state noise (Sanchez-Gonzalez et al. 2020)

def test_world_model_rollout_decay_and_state_noise():
    torch.manual_seed(0)

    wm = WorldModel(
        dim_state = 6,
        dim_action = 2,
        dim_sim_context = 0,
        dim_hiddens = (16,),
        pred_reward = True,
        pred_terminal = True,
        rollout_loss_decay = 0.8,
        state_noise_scale = 0.05
    )
    with torch.no_grad():
        wm.to_state_pred.weight.normal_(0., 0.1)

    state = torch.randn(4, 6)
    actions = torch.randn(4, 5, 2)
    next_states = torch.randn(4, 5, 6)
    next_rewards = torch.randn(4, 5)
    next_terminals = torch.randint(0, 2, (4, 5)).float()

    # eval mode disables training noise and matches exact rho^t weighted normalized average

    wm.eval()
    with torch.no_grad():
        loss_decayed, preds_eval1, step_losses = wm.rollout(state, actions, next_states, next_terminals = next_terminals, next_rewards = next_rewards)
        loss_eval2, preds_eval2, _ = wm.rollout(state, actions, next_states, next_terminals = next_terminals, next_rewards = next_rewards)

    assert torch.allclose(loss_decayed, loss_eval2)
    assert torch.allclose(preds_eval1[-1].state, preds_eval2[-1].state)

    weights = [0.8 ** t for t in range(5)]
    expected_steps = [
        (l.state + l.reward + l.terminal) for l in step_losses
    ]
    expected_loss = sum(w * l for w, l in zip(weights, expected_steps)) * (5. / sum(weights))
    assert torch.allclose(loss_decayed, expected_loss, atol = 1e-5)

    # train mode perturbs initial state and backpropagates cleanly

    wm.train()
    loss_train1, preds_train1, _ = wm.rollout(state, actions, next_states, next_terminals = next_terminals, next_rewards = next_rewards)
    loss_train2, preds_train2, _ = wm.rollout(state, actions, next_states, next_terminals = next_terminals, next_rewards = next_rewards)
    assert not torch.allclose(preds_train1[0].state, preds_train2[0].state)

    loss_train1.backward()
    assert has_nonzero_grads(wm)

    # explorative rollouts (k > 1) share the same perturbed s0 when explorative_latent_scale = 0

    wm_exp = WorldModel(
        dim_state = 6,
        dim_action = 2,
        dim_sim_context = 0,
        dim_hiddens = (16,),
        pred_reward = True,
        pred_terminal = True,
        rollout_loss_decay = 0.8,
        state_noise_scale = 0.05,
        dim_explorative_latent = 4,
        num_explorative_rollouts = 2,
        state_normalizer = True
    )
    _, preds_exp, _ = wm_exp.rollout(state, actions, next_states, next_terminals = next_terminals, next_rewards = next_rewards, explorative_latent_scale = 0.)
    s_bk = rearrange(preds_exp[0].state, '(b k) d -> b k d', k = 2)
    assert torch.allclose(s_bk[:, 0], s_bk[:, 1])

def test_lagrangian_prior_and_custom_physics_prior():
    # 1. DynaMimic-style LagrangianPrior inside WorldModel (pure physics-constrained, pred_residual_state = False)
    dim_positions, dim_velocities, dim_action = 4, 4, 2
    num_contacts, dim_contact_wrench = 2, 3
    dt = 0.02

    prior = LagrangianPrior(
        dim_positions = dim_positions,
        dim_velocities = dim_velocities,
        num_contacts = num_contacts,
        dim_contact_wrench = dim_contact_wrench,
        pred_residual_force = True,
        dt = dt,
        damping = 0.,
        mass_matrix_fn = lambda pos: repeat(torch.diag(torch.tensor([2., 2., 1., 1.])), 'i j -> b i j', b = pos.shape[0]),
        bias_forces_fn = lambda pos, vel: 0.1 * vel,
        # 4D per-contact jacobian (b, num_contacts, dim_contact_wrench, dim_velocities)
        contact_jacobian_fn = lambda pos: torch.ones(pos.shape[0], num_contacts, dim_contact_wrench, dim_velocities)
    )

    wm = WorldModel(
        dim_state = dim_positions + dim_velocities + 2, # extra 2 dims preserved
        dim_action = dim_action,
        dim_sim_context = 3,
        dim_hiddens = (16,),
        pred_residual_state = False,
        pred_terminal = False,
        physics_prior = prior,
        physics_reg_weight = 0.01,
        jacobian_reg_weight = 0.05,
        state_normalizer = True
    )
    assert wm.to_state_pred is None
    assert wm.to_physics_pred.out_features == num_contacts * dim_contact_wrench + dim_velocities

    state = torch.randn(4, dim_positions + dim_velocities + 2, requires_grad = True)
    action = torch.randn(4, dim_action, requires_grad = True)
    sim_context = torch.randn(4, 3)

    # at init (zero-init wrenches & residual force), output matches exact analytical Lagrangian step
    pred = wm(state, action, sim_context)
    expected = prior(state, action, sim_context = sim_context)
    assert torch.allclose(pred.state, expected, atol = 1e-5)

    # rollout & training update (including jacobian reg through physics prior)
    actions = torch.randn(4, 3, dim_action)
    next_states = torch.randn(4, 3, dim_positions + dim_velocities + 2)
    loss, _, _ = wm.rollout(state.detach(), actions, next_states, sim_context)
    loss.backward()
    assert wm.to_physics_pred.weight.grad.abs().sum() > 0.

    # differentiable policy rollout inside SuperMimic
    actor = MLP(dim_positions + dim_velocities + 2, 16, dim_action)
    mimic = SuperMimic(actor = actor, world_model = wm, reward_fn = lambda s, ref, **kw: -s.pow(2).mean(dim = -1))
    rollout = mimic(state.detach(), sim_context = sim_context, num_rollout_timesteps = 3)
    actor_loss = mimic.actor_loss(rollout.rewards)
    actor_loss.backward()
    assert has_nonzero_grads(actor)

    # 2. Hybrid physics prior + zero-init state residual (pred_residual_state = True)
    wm_hybrid = WorldModel(
        dim_state = dim_positions + dim_velocities + 2,
        dim_action = dim_action,
        dim_sim_context = 0,
        dim_hiddens = (16,),
        pred_residual_state = True,
        pred_terminal = False,
        physics_prior = prior
    )
    assert wm_hybrid.to_state_pred is not None
    assert torch.allclose(wm_hybrid(state, action).state, expected, atol = 1e-5)

    # 3. Arbitrary custom physics prior (pure callable, no physics_params) + structured dict state across forward, rollout & SuperMimic
    class DictKinematicPrior(nn.Module):
        def forward(self, state, action, sim_context = None):
            return dict(pos = state['pos'] + 0.05 * state['vel'], vel = state['vel'] + 0.05 * action)

    wm_dict = WorldModel(
        dim_state = 4,
        dim_action = 2,
        dim_sim_context = 0,
        dim_hiddens = (16,),
        pred_residual_state = True,
        pred_terminal = False,
        physics_prior = DictKinematicPrior(),
        structured_physics_prior = True
    )
    s_dict = dict(pos = torch.randn(3, 2), vel = torch.randn(3, 2))
    a_dict = torch.randn(3, 2)
    out = wm_dict(s_dict, a_dict)
    assert torch.allclose(out.state['pos'], s_dict['pos'] + 0.05 * s_dict['vel'], atol = 1e-5)
    assert torch.allclose(out.state['vel'], s_dict['vel'] + 0.05 * a_dict, atol = 1e-5)

    next_s_dict = dict(pos = torch.randn(3, 3, 2), vel = torch.randn(3, 3, 2))
    dict_loss, dict_preds, _ = wm_dict.rollout(s_dict, torch.randn(3, 3, 2), next_s_dict)
    assert isinstance(dict_preds[-1].state, dict) and dict_preds[-1].state['pos'].shape == (3, 2)
    dict_loss.backward()
    assert has_nonzero_grads(wm_dict)

    dict_actor = MLP(4, 16, 2)
    dict_mimic = SuperMimic(actor = dict_actor, world_model = wm_dict, reward_fn = lambda s, ref, **kw: -s['pos'].pow(2).mean(dim = -1))
    dict_rollout = dict_mimic(s_dict, num_rollout_timesteps = 3)
    assert isinstance(dict_rollout.states, dict) and dict_rollout.states['pos'].shape == (3, 4, 2)
    dict_mimic.actor_loss(dict_rollout.rewards).backward()
    assert has_nonzero_grads(dict_actor)

    # 4. Physics verification: learning unmodeled spring force via residual_force (identity mass fast path)
    k_true, dt_sim = 10., 0.02
    osc_prior = LagrangianPrior(dim_positions = 1, pred_residual_force = True, dt = dt_sim, damping = 0.)

    s = torch.tensor([[1., 0.]] * 8)
    acts = torch.zeros(8, 20, 1)
    traj = []
    pos, vel = s[:, :1], s[:, 1:]
    for t in range(20):
        vel = vel + dt_sim * (-k_true * pos + acts[:, t])
        pos = pos + dt_sim * vel
        traj.append(torch.cat((pos, vel), dim = -1))
    next_traj = torch.stack(traj, dim = 1)

    wm_osc = WorldModel(
        dim_state = 2,
        dim_action = 1,
        dim_sim_context = 0,
        dim_hiddens = (32, 32),
        pred_residual_state = False,
        pred_terminal = False,
        physics_prior = osc_prior
    )
    opt = torch.optim.Adam(wm_osc.parameters(), lr = 1e-2)
    with torch.no_grad():
        init_loss, _, _ = wm_osc.rollout(s, acts, next_traj)
    for _ in range(40):
        opt.zero_grad()
        loss, _, _ = wm_osc.rollout(s, acts, next_traj)
        loss.backward()
        opt.step()
    assert loss.item() < init_loss.item() * 0.1

def test_step_context_and_wm_action_fn():
    batch_size = 4
    num_steps = 4
    dim_state = 8
    dim_action = 4
    dim_step_context = 6

    seen_executed_actions = []
    seen_past_residuals = []

    class RecordingPrior(nn.Module):
        def forward(self, state, action):
            seen_executed_actions.append(action.detach().clone())
            return state + F.pad(action, (0, dim_state - dim_action))

    class ResidualActor(StructuredActor):
        def __init__(self):
            super().__init__()
            self.net = MLP(dim_state + dim_action, 16, dim_action)

        def forward(self, obs, goal = None, command = None, past_action = None):
            seen_past_residuals.append(past_action[:, 0].detach().clone())
            return self.net(torch.cat((obs, past_action[:, 0]), dim = -1))

    world_model = WorldModel(
        dim_state = dim_state,
        dim_action = dim_action,
        dim_sim_context = 0,
        dim_step_context = dim_step_context,
        dim_hiddens = (16,),
        pred_terminal = False,
        physics_prior = RecordingPrior(),
        use_gru = True
    )

    state = torch.randn(batch_size, dim_state)
    logged_actions = torch.randn(batch_size, num_steps, dim_action)
    next_states = torch.randn(batch_size, num_steps, dim_state)
    step_context = dict(wrist = torch.randn(batch_size, num_steps, 4), wrench = torch.randn(batch_size, num_steps, 2))
    past_step_context = dict(wrist = torch.randn(batch_size, 2, 4), wrench = torch.randn(batch_size, 2, 2))

    wm_loss, _, _ = world_model.rollout(
        state, logged_actions, next_states,
        step_context = step_context,
        past_states = torch.randn(batch_size, 2, dim_state),
        past_actions = torch.randn(batch_size, 2, dim_action),
        past_step_context = past_step_context
    )
    wm_loss.backward()
    assert has_nonzero_grads(world_model)

    # guard checks
    with pytest.raises(AssertionError):
        world_model(state, logged_actions[:, 0])
    with pytest.raises(AssertionError):
        WorldModel(dim_state = dim_state, dim_action = dim_action, dim_sim_context = 0, dim_hiddens = (16,))(
            state, logged_actions[:, 0], step_context = torch.randn(batch_size, dim_step_context)
        )

    # wm_action_fn transforms action for world_model while preserving raw residual in action_history & rollout.actions
    seen_executed_actions.clear()
    base_targets = torch.randn(batch_size, num_steps, dim_action) * 4.0
    past_residuals = torch.randn(batch_size, 1, dim_action)

    actor = ResidualActor()
    supermimic = SuperMimic(
        actor = actor,
        world_model = world_model,
        action_history = 1,
        wm_action_fn = lambda residual_action, *, reference, **_: reference['base_targets'] + residual_action,
        reward_fn = lambda next_state_seq, references, **_: -next_state_seq.square().mean(dim = -1)
    )

    rollout = supermimic(
        state,
        step_context = step_context,
        references = dict(base_targets = base_targets),
        past_actions = past_residuals,
        num_rollout_timesteps = num_steps
    )
    assert torch.allclose(torch.stack(seen_executed_actions, dim = 1), base_targets + rollout.actions, atol = 1e-6)
    assert torch.allclose(seen_past_residuals[0], past_residuals[:, 0])
    assert torch.allclose(seen_past_residuals[1], rollout.actions[:, 0])

    supermimic.actor_loss(rollout.rewards).backward()
    assert has_nonzero_grads(actor)

    # LatentWorldModel & WorldModelEnsemble also accept step_context
    flat_step_ctx = torch.randn(batch_size, num_steps, dim_step_context)
    latent_wm = LatentWorldModel(
        state_encoder = MLP(dim_state, 16, 6),
        state_decoder = MLP(6, 16, dim_state),
        dim_action = dim_action,
        dim_sim_context = 0,
        dim_step_context = dim_step_context,
        dim_latent = 6,
        dim_hiddens = (16,),
        pred_terminal = False
    )
    latent_wm.rollout(state, logged_actions, next_states, step_context = flat_step_ctx)[0].backward()
    assert has_nonzero_grads(latent_wm.to_latent_pred)

    ensemble = WorldModelEnsemble(
        lambda: WorldModel(dim_state = dim_state, dim_action = dim_action, dim_sim_context = 0, dim_step_context = dim_step_context, dim_hiddens = (16,), pred_terminal = False),
        num_members = 2
    )
    ensemble.rollout(state, logged_actions, next_states, step_context = flat_step_ctx)[0].backward()
    assert all(has_nonzero_grads(member) for member in ensemble.members)

def test_dex_mimic_anything_teleop():
    batch_size = 4
    wm_window = 4
    imag_horizon = 6
    num_objects = 34
    num_joints = 20
    dim_physics_context = 12
    dim_object_embed = 8
    dim_sim_context = dim_physics_context + dim_object_embed
    dim_step_context = 18  # wrist motion (12) + object wrench (6)
    dim_state = num_joints + num_joints + 3 + 6 + 6  # finger q/dq + obj pos/rot6d/vel = 55

    object_embeddings = nn.Embedding(num_objects, dim_object_embed)

    world_model = WorldModel(
        dim_state = dim_state,
        dim_action = num_joints,
        dim_sim_context = dim_sim_context,
        dim_step_context = dim_step_context,
        dim_hiddens = (64, 64),
        state_normalizer = WelfordNormalizer(),
        num_contacts = 1
    )

    actor = MLP(dim_state + num_joints + num_joints + 3, 64, num_joints, activation = nn.GELU())
    critic = Critic(dim_state = dim_state, dim_goal = num_joints + 3, dim_sim_context = dim_sim_context, dim_hiddens = (64, 32))

    def apply_teleop_residual(residual_action, *, reference, **_):
        return reference['teleop_joint_targets'] + residual_action * reference['teleop_action_mask']

    supermimic = SuperMimic(
        actor = actor,
        world_model = world_model,
        critic = critic,
        action_history = 1,
        wm_action_fn = apply_teleop_residual
    )

    # 1. fit world model + object embeddings on executed targets & per-step wrist/wrench context
    object_ids = torch.randint(0, num_objects, (batch_size,))
    physics_context = torch.randn(batch_size, dim_physics_context)
    sim_context = torch.cat((physics_context, object_embeddings(object_ids)), dim = -1)

    initial_state = torch.randn(batch_size, dim_state)
    logged_step_context = dict(
        teleop_wrist_motion = torch.randn(batch_size, wm_window, 12),
        object_wrench = torch.randn(batch_size, wm_window, 6)
    )

    wm_loss, _, _ = world_model.rollout(
        initial_state,
        torch.randn(batch_size, wm_window, num_joints),
        torch.randn(batch_size, wm_window, dim_state),
        sim_context = sim_context,
        step_context = logged_step_context,
        next_terminals = torch.zeros(batch_size, wm_window),
        next_contacts = torch.randint(0, 2, (batch_size, wm_window, 1)).float()
    )
    wm_loss.backward()
    assert has_nonzero_grads(world_model) and object_embeddings.weight.grad.abs().sum() > 0

    # 2. imagine through frozen world model; policy learns residual corrections on top of teleop targets
    object_embeddings.zero_grad()
    world_model.zero_grad()

    detached_sim_context = torch.cat((physics_context, object_embeddings(object_ids).detach()), dim = -1)
    teleop_joint_targets = torch.randn(batch_size, imag_horizon, num_joints)
    teleop_action_mask = (torch.rand(batch_size, imag_horizon, num_joints) > 0.15).float()
    ref_obj_pos = torch.randn(batch_size, imag_horizon, 3)
    interaction_labels = torch.randint(0, 2, (batch_size, imag_horizon)).float()

    rollout = supermimic(
        initial_state,
        sim_context = detached_sim_context,
        step_context = dict(
            teleop_wrist_motion = torch.randn(batch_size, imag_horizon, 12),
            object_wrench = torch.randn(batch_size, imag_horizon, 6)
        ),
        actor_goals = torch.cat((teleop_joint_targets, ref_obj_pos), dim = -1),
        references = dict(
            teleop_joint_targets = teleop_joint_targets,
            teleop_action_mask = teleop_action_mask
        ),
        past_actions = torch.randn(batch_size, 2, num_joints),
        num_rollout_timesteps = imag_horizon
    )

    # contact-gated object tracking + hand tracking + 1st/2nd-order smoothness
    next_states = rollout.states[:, 1:]
    contact_probs = rearrange(rollout.contacts, 'b t 1 -> b t')
    interaction_gate = interaction_labels * contact_probs
    obj_reward = 2.0 * torch.exp(-(next_states[..., 40:43] - ref_obj_pos).square().sum(dim = -1) / (0.05 ** 2))
    hand_reward = (3.0 + 3.0 * (1.0 - interaction_labels)) * torch.exp(-(next_states[..., :num_joints] - teleop_joint_targets).square().mean(dim = -1) / (0.1 ** 2))
    smooth_penalty = action_smoothness_penalty(rollout.actions, order = 1) + action_smoothness_penalty(rollout.actions, order = 2)
    rewards = 0.02 * (interaction_gate * obj_reward + hand_reward - 0.1 * smooth_penalty)

    critic_goals = torch.cat((
        torch.cat((teleop_joint_targets, teleop_joint_targets[:, -1:]), dim = 1),
        torch.cat((ref_obj_pos, ref_obj_pos[:, -1:]), dim = 1)
    ), dim = -1)

    actor_loss = supermimic.actor_loss(
        rewards,
        rollout.terminals,
        final_state = rollout.states[:, -1],
        final_goal = critic_goals[:, -1],
        sim_context = detached_sim_context
    )
    actor_loss.backward()
    assert has_nonzero_grads(actor) and not has_nonzero_grads(world_model)
    assert object_embeddings.weight.grad is None or object_embeddings.weight.grad.abs().sum() == 0

    critic_loss = supermimic.critic_loss(
        rollout.states,
        rewards,
        rollout.terminals,
        goals = critic_goals,
        sim_context = detached_sim_context
    )
    critic_loss.backward()
    assert has_nonzero_grads(critic)

def test_rollout_risk_aversion():
    from supermimic_pytorch import risk_weight_rollout_losses

    losses = torch.tensor([-10., -2., 0., 2., 10.])
    assert torch.allclose(risk_weight_rollout_losses(losses, risk_aversion = 0.), losses)

    w_pos = risk_weight_rollout_losses(losses, risk_aversion = 0.5) / losses
    w_neg = risk_weight_rollout_losses(losses, risk_aversion = -0.5) / losses
    assert w_pos[-1] > w_pos[0] and w_neg[0] > w_neg[-1]

    wm = WorldModel(dim_state = 8, dim_action = 3, dim_sim_context = 0, dim_hiddens = (32, 32), pred_reward = True, pred_terminal = True)
    actor = MLP(8, 32, 3, activation = nn.GELU())
    critic = Critic(dim_state = 8, dim_goal = 0, dim_sim_context = 0, dim_hiddens = (32,))
    sm = SuperMimic(actor = actor, world_model = wm, critic = critic, use_ema_critic = True, risk_aversion = 0.5)

    s0 = torch.randn(16, 8)
    rollout = sm(s0, num_rollout_timesteps = 8)
    loss_base = SuperMimic(actor = actor, world_model = wm, critic = critic, use_ema_critic = True).actor_loss(rollout.rewards, rollout.terminals, final_state = rollout.states[:, -1])
    loss_zero = sm.actor_loss(rollout.rewards, rollout.terminals, final_state = rollout.states[:, -1], risk_aversion = 0.)
    assert torch.isclose(loss_base, loss_zero, atol = 1e-6)

    with torch.no_grad():
        v0 = critic(s0)
    loss_risk = sm.actor_loss(rollout.rewards, rollout.terminals, final_state = rollout.states[:, -1], baseline_value = v0)
    loss_risk.backward()
    assert has_nonzero_grads(actor) and not has_grads(wm) and not has_grads(critic)

def test_stateful_actor_warmup_cond_and_episode_resets():
    from supermimic_pytorch import HistoryWindow, StructuredActor

    class StatefulActor(StructuredActor):
        has_gru = True

        def __init__(self, dim_obs = 4, dim_cmd = 2, dim_act = 2, obs_win = 3):
            super().__init__()
            dim_in = obs_win * dim_obs + dim_cmd
            self.cell = nn.GRUCell(dim_in, 8)
            self.to_action = nn.Linear(dim_in + 8, dim_act)
            self.seen_obs = []
            self.seen_conds = []

        def forward(
            self,
            obs,
            *,
            goal = None,
            command = None,
            past_action = None,
            hidden = None,
            mask = None,
            return_hidden = False
        ):
            self.seen_obs.append(obs.detach().clone())
            self.seen_conds.append(command.detach().clone())

            x = torch.cat((obs.flatten(1), command), dim = -1)
            prev_h = hidden if exists(hidden) else torch.zeros((x.shape[0], 8), device = x.device, dtype = x.dtype)
            next_h = self.cell(x, prev_h)
            action = self.to_action(torch.cat((x, next_h), dim = -1))
            return (action, next_h) if return_hidden else action

    actor = StatefulActor()
    world_model = WorldModel(
        dim_state = 4,
        dim_action = 2,
        dim_sim_context = 0,
        dim_hiddens = (32,),
        pred_reward = True,
        pred_terminal = True
    )
    supermimic = SuperMimic(
        actor = actor,
        world_model = world_model,
        obs_history = HistoryWindow(3, 4, pad_mode = 'replicate'),
        action_history = HistoryWindow(2, 2, lag = 1, pad_mode = 'zero')
    )

    init_state = torch.randn(3, 4)
    past_obs = torch.randn(3, 4, 4)
    past_actions = torch.randn(3, 4, 2)
    past_cond = torch.randn(3, 4, 2)
    cur_cond = torch.randn(3, 2)

    # reset history right before init_state on rows 0 and 2 while preserving actor hidden state
    episode_starts = torch.tensor([
        [False, False, False, False, True],
        [False, False, True,  False, False],
        [False, False, False, False, True],
    ])

    rollout = supermimic(
        init_state,
        actor_cond = cur_cond,
        past_obs = past_obs,
        past_actions = past_actions,
        past_actor_cond = past_cond,
        past_episode_starts = episode_starts,
        num_rollout_timesteps = 3
    )

    assert rollout.states.shape == (3, 4, 4)
    assert torch.allclose(actor.seen_conds[0], past_cond[:, 0])
    assert torch.allclose(actor.seen_conds[4], cur_cond)
    assert torch.allclose(actor.seen_obs[4][0, 0], actor.seen_obs[4][0, -1])

    loss = supermimic.actor_loss(rollout.rewards, rollout.terminals)
    loss.backward()
    assert has_nonzero_grads(actor) and not has_grads(world_model)

@pytest.mark.parametrize('wm_kind', ('mlp', 'latent', 'ensemble'))
def test_world_model_prediction_and_rollout_embeds(wm_kind):
    from supermimic_pytorch import LatentWorldModel, WorldModelEnsemble

    torch.manual_seed(0)
    batch, horizon, dim_state, dim_action, dim_embed = 4, 5, 8, 2, 24

    def make_mlp_wm():
        return WorldModel(
            dim_state = dim_state,
            dim_action = dim_action,
            dim_sim_context = 0,
            dim_hiddens = (32, dim_embed),
            pred_reward = True,
            pred_terminal = True
        )

    if wm_kind == 'mlp':
        wm = make_mlp_wm()
    elif wm_kind == 'latent':
        wm = LatentWorldModel(
            state_encoder = MLP(dim_state, 32, 12),
            state_decoder = MLP(12, 32, dim_state),
            dim_state = dim_state,
            dim_action = dim_action,
            dim_sim_context = 0,
            dim_latent = 12,
            dim_hiddens = (32, dim_embed),
            pred_reward = True,
            pred_terminal = True
        )
    else:
        wm = WorldModelEnsemble(make_mlp_wm, num_members = 2, bootstrap_resample = False)

    s0 = torch.randn(batch, dim_state)
    actions = torch.randn(batch, horizon, dim_action)
    next_states = torch.randn(batch, horizon, dim_state)

    pred = wm(s0, actions[:, 0])
    assert pred.embed is not None and pred.embed.shape == (batch, dim_embed)

    wm_loss, all_preds, _ = wm.rollout(s0, actions, next_states)
    assert len(all_preds) == horizon
    assert all(p.embed.shape == (batch, dim_embed) for p in all_preds)
    wm_loss.backward()
    wm.zero_grad()

    actor = MLP(dim_state, 32, dim_action, activation = nn.GELU())
    sm = SuperMimic(actor = actor, world_model = wm)
    rollout = sm(s0, num_rollout_timesteps = horizon)

    assert rollout.embeds is not None and rollout.embeds.shape == (batch, horizon, dim_embed)
    assert rollout.embeds.requires_grad

    # downstream differentiable head off rollout.embeds trains actor while keeping world model frozen
    proj = nn.Linear(dim_embed, 6)
    target = torch.randn(batch, 1, 6)
    embed_rewards = -(proj(rollout.embeds) - target).square().mean(dim = -1)
    actor_loss = sm.actor_loss(embed_rewards, rollout.terminals)
    actor_loss.backward()

    assert has_nonzero_grads(actor) and not has_grads(wm)
