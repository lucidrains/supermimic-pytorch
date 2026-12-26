from collections import namedtuple
import copy
import numpy as np
import pytest
import torch
from torch import nn
from einops import rearrange
from x_mlps_pytorch import MLP
from x_ppo import hpo_actor_loss, ppo_actor_loss, spo_actor_loss

from supermimic_pytorch import (
    Actor,
    Critic,
    HistoryWindow,
    HumanoidActor,
    PolicyOptLosses,
    PolicyOptStats,
    PolicyOptimizer,
    SuperMimic,
    WorldModel,
    WorldModelEnsemble,
    WorldModelTrainer,
    project_conflicting_grads,
)


def test_e2e_supermimic_to_hpo():
    torch.manual_seed(0)

    dim_state, dim_action, num_envs = 8, 3, 4
    world_model = WorldModel(
        dim_state = dim_state,
        dim_action = dim_action,
        dim_sim_context = 0,
        dim_hiddens = (32,),
        pred_reward = True,
        pred_terminal = True
    )
    wm_trainer = WorldModelTrainer(world_model)
    actor = MLP(dim_state, 32, dim_action, activation = nn.GELU())
    critic = Critic(dim_state = dim_state, dim_goal = 0, dim_sim_context = 0, dim_hiddens = (32,))

    supermimic = SuperMimic(
        actor = actor,
        world_model = world_model,
        critic = critic,
        reward_fn = lambda next_states, refs = None, actions = None, **_: -next_states.square().mean(dim = -1)
    )

    # 1. SuperMimic world-model + analytic BPTT training

    state = torch.randn(num_envs, dim_state)
    wm_trainer(state, torch.randn(num_envs, 4, dim_action), torch.randn(num_envs, 4, dim_state), next_terminals = torch.zeros(num_envs, 4))

    rollout = supermimic(state, num_rollout_timesteps = 4)
    supermimic.actor_loss(rollout.rewards, rollout.terminals, final_state = rollout.states[:, -1]).backward()
    supermimic.critic_loss(rollout.states, rollout.rewards, rollout.terminals).backward()
    supermimic.zero_grad()

    # 2. High-level 3-line HPO continuation after SuperMimic saturates
    #    (pass world_model_trainer = wm_trainer or True to keep training the world model on HPO rollouts)

    po = supermimic.policy_optimizer(
        lr = 1e-4,
        lr_end = 1e-5,
        total_steps = 4,
        init_action_std = 0.08,
        action_clip = (-1., 1.),
        per_action_dim = True,
        epochs = 2,
        minibatch_size = 8,
        world_model_trainer = wm_trainer,
        world_model_horizon = 4,
        world_model_updates = 2
    )
    assert po.method == 'hpo'

    env_state = torch.randn(num_envs, dim_state)

    def get_state():
        return env_state

    def step_env(actions):
        nonlocal env_state
        env_state = env_state * 0.9 + 0.1 * torch.randn_like(env_state)
        return env_state, None, torch.zeros(num_envs, dtype = torch.bool), torch.zeros(num_envs, dtype = torch.bool)

    warmup = po.warmup_critic(get_state, step_env, steps = 8, num_rollouts = 2)
    assert len(warmup) == 2

    actor_before = [p.detach().clone() for p in actor.parameters()]
    wm_before = [p.detach().clone() for p in world_model.parameters()]

    for _ in range(2):
        stats = po.step(get_state, step_env, steps = 8)
        assert isinstance(stats, PolicyOptStats)
        assert stats.wm_loss > 0.

    assert po.steps == 2
    assert po.lr < 1e-4
    assert any(not torch.equal(a, b) for a, b in zip(actor_before, actor.parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(wm_before, world_model.parameters()))

    # 3. Split collect / update and runtime exploration std control

    po.set_action_std(0.05)
    assert torch.allclose(po.action_std, torch.full((dim_action,), 0.05), atol = 1e-6)

    chunk = po.collect(get_state, step_env, steps = 6)
    stats = po.update(chunk)
    assert isinstance(stats, PolicyOptStats)

    # 4. Low-level custom loop: streaming act/reset, GAE, masked loss across HPO / PPO / SPO

    po.reset()
    steps = []

    for t in range(5):
        s = get_state()
        with torch.no_grad():
            out = po.act(s)
            assert po.act(s, deterministic = True).action.shape == out.action.shape

        ns, _, term, trunc = step_env(out.env_action)
        if t == 2:
            trunc = torch.tensor([True, False, False, False])
            po.reset(trunc)

        steps.append((s, ns, out.action, out.log_prob, out.value, -ns.square().mean(dim = -1), term, trunc))

    states_seq, next_seq, actions_seq, old_lp_seq, vals_seq, rews_seq, term_seq, trunc_seq = (
        torch.stack(xs, dim = 1) for xs in zip(*steps)
    )
    mask = torch.ones(num_envs, 5, dtype = torch.bool)
    mask[0, -1] = False

    gae = po.calc_gae(rews_seq, vals_seq, next_states = next_seq, terminated = term_seq, truncated = trunc_seq)

    for method in ('hpo', 'ppo', 'spo'):
        supermimic.zero_grad()
        losses = po.loss(
            actions_seq,
            old_lp_seq,
            gae.advantages,
            states = states_seq,
            returns = gae.returns,
            method = method,
            mask = mask,
            return_breakdown = True
        )
        assert isinstance(losses, PolicyOptLosses)
        losses.total.backward()
        assert all(p.grad is None for p in world_model.parameters())


def has_grads(module):
    return any(p.grad is not None for p in module.parameters())


def has_nonzero_grads(module):
    return any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())


def make_continuous_supermimic(*, use_history = False, use_gru = False, use_obs_norm = False):
    dim_state, dim_obs, dim_action = 12, 8, 4
    wm = WorldModel(
        dim_state = dim_state,
        dim_action = dim_action,
        dim_sim_context = 0,
        dim_hiddens = (32,),
        pred_reward = True,
        pred_terminal = True
    )
    obs_history = HistoryWindow(3, dim_obs, pad_mode = 'replicate') if use_history else None
    action_history = HistoryWindow(2, dim_action, lag = 1, pad_mode = 'zero') if use_history else None
    dim_actor_in = (3 * dim_obs + 2 * dim_action) if use_history else dim_obs

    actor = Actor(dim_actor_in, 32, dim_action, activation = nn.SiLU(), use_gru = use_gru)
    critic = Critic(dim_state = dim_state, dim_goal = 0, dim_sim_context = 0, dim_hiddens = (32,))

    sm = SuperMimic(
        actor = actor,
        world_model = wm,
        critic = critic,
        use_ema_critic = True,
        state_to_obs = lambda s, _: s[..., :dim_obs],
        obs_history = obs_history,
        action_history = action_history,
        obs_normalizer = use_obs_norm,
        reward_fn = lambda next_states, refs = None, actions = None, **_: -next_states.square().mean(dim = -1)
    )
    return sm, wm, actor, critic


@pytest.mark.parametrize('method', (None, 'hpo', 'ppo', 'spo'))
@pytest.mark.parametrize('per_action_dim', (False, True))
def test_policy_opt_methods_match_x_ppo_and_default_hpo(method, per_action_dim):
    torch.manual_seed(0)
    sm, wm, actor, critic = make_continuous_supermimic()
    po = sm.policy_optimizer(per_action_dim = per_action_dim, init_action_std = 0.15)
    assert isinstance(po, PolicyOptimizer)
    assert po.method == 'hpo'

    states = torch.randn(4, 6, 12)
    with torch.no_grad():
        old_dist = po.action_dist(states)
        actions = old_dist.sample()
        old_lp = old_dist.log_prob(actions)
        old_vals = sm.critic_value(states)

    with torch.no_grad():
        for p in actor.parameters():
            p.add_(0.05 * torch.randn_like(p))

    rewards = torch.randn(4, 6)
    next_states = torch.randn(4, 6, 12)
    terminated = torch.zeros(4, 6, dtype = torch.bool)
    terminated[:, -1] = True
    gae = po.calc_gae(rewards, old_vals, next_states = next_states, terminated = terminated)

    losses = po.loss(
        actions,
        old_lp,
        gae.advantages,
        states = states,
        returns = gae.returns,
        method = method,
        return_breakdown = True
    )
    assert isinstance(losses, PolicyOptLosses)

    expected_fn = dict(hpo = hpo_actor_loss, ppo = ppo_actor_loss, spo = spo_actor_loss)[method or 'hpo']
    new_dist = po.action_dist(states)
    extra = dict(target_scale = 1.25) if (method or 'hpo') == 'hpo' else dict()
    ref_actor_loss = expected_fn(
        new_dist.log_prob(actions),
        old_lp,
        gae.advantages,
        eps_clip = 0.2,
        normalize_advantages = True,
        per_action_dim = per_action_dim,
        **extra
    ).mean()
    assert torch.allclose(losses.actor, ref_actor_loss, atol = 1e-6)
    expected_critic_loss = critic(states, returns = gae.returns, update_normalizer = False, update_popart = False)
    assert torch.allclose(losses.critic, expected_critic_loss, atol = 1e-5)

    losses.total.backward()
    assert has_nonzero_grads(actor)
    assert po.action_log_std.grad is not None and po.action_log_std.grad.abs().sum() > 0
    assert has_nonzero_grads(critic)
    assert not has_grads(wm)


@pytest.mark.parametrize('use_gru', (False, True))
def test_supermimic_bptt_then_high_level_hpo_loop(use_gru):
    torch.manual_seed(1)
    sm, wm, actor, critic = make_continuous_supermimic(use_history = True, use_gru = use_gru, use_obs_norm = True)

    # phase 1: SuperMimic BPTT through world model
    s0 = torch.randn(4, 12)
    rollout = sm(s0, num_rollout_timesteps = 4)
    sm.actor_loss(rollout.rewards, rollout.terminals, final_state = rollout.states[:, -1]).backward()
    assert has_nonzero_grads(actor) and not has_grads(wm)
    sm.zero_grad()

    norm_mean_before = sm.obs_normalizer.mean.clone()
    norm_count_before = sm.obs_normalizer.count.clone()

    # phase 2: one-liner PolicyOptimizer continuation (HPO by default)
    po = sm.policy_optimizer(init_action_std = 0.08, action_clip = (-1., 1.), epochs = 2, minibatch_size = 16, total_steps = 4)
    assert torch.allclose(po.action_std, torch.full((4,), 0.08), atol = 1e-6)

    # deterministic act matches actor output directly (no std offset)
    po.reset()
    with torch.no_grad():
        det = po.act(s0, deterministic = True)
        assert det.action.shape == (4, 4)
    po.reset()

    env_state = torch.randn(4, 12)
    step_count = [0]

    def get_state():
        return env_state

    def step_env(actions):
        nonlocal env_state
        step_count[0] += 1
        assert actions.abs().max().item() <= 1.0 + 1e-6
        env_state = env_state * 0.9 + 0.1 * torch.randn_like(env_state)
        term = torch.zeros(4, dtype = torch.bool)
        trunc = torch.zeros(4, dtype = torch.bool)
        if step_count[0] % 5 == 0:
            trunc[0] = True
        return env_state, None, term, trunc

    warmup = po.warmup_critic(get_state, step_env, steps = 6, num_rollouts = 2)
    assert len(warmup) == 2

    stats = po.step(get_state, step_env, steps = 6)
    assert isinstance(stats, PolicyOptStats)
    assert po.steps == 1
    assert not has_grads(wm)
    assert torch.equal(sm.obs_normalizer.mean, norm_mean_before)
    assert torch.equal(sm.obs_normalizer.count, norm_count_before)


@pytest.mark.parametrize('use_gru', (False, True))
def test_streaming_act_vs_sequence_and_minibatch_log_prob_parity(use_gru):
    torch.manual_seed(2)
    sm, _, _, _ = make_continuous_supermimic(use_history = True, use_gru = use_gru, use_obs_norm = True)
    sm.obs_normalizer.update(torch.randn(32, 8))
    po = sm.policy_optimizer(action_clip = (-1., 1.))

    num_envs, steps = 4, 10

    # warmup streaming cache across a chunk boundary with a reset
    for t in range(4):
        with torch.no_grad():
            po.act(torch.randn(num_envs, 12))
        if t == 2:
            po.reset(torch.tensor([True, False, False, False]))

    start_cache = po.cache
    states_list, actions_list, lp_list, done_list = [], [], [], []
    for t in range(steps):
        st = torch.randn(num_envs, 12)
        with torch.no_grad():
            out = po.act(st)
        done = torch.zeros(num_envs, dtype = torch.bool)
        if t == 3:
            done[1] = done[3] = True
        if t == 7:
            done[0] = True
        if done.any():
            po.reset(done)

        states_list.append(st)
        actions_list.append(out.action)
        lp_list.append(out.log_prob)
        done_list.append(done)

    states = torch.stack(states_list, dim = 1)
    actions = torch.stack(actions_list, dim = 1)
    old_lps = torch.stack(lp_list, dim = 1)
    dones = torch.stack(done_list, dim = 1)

    episode_starts = torch.zeros_like(dones)
    episode_starts[:, 1:] = dones[:, :-1]

    with torch.no_grad():
        seq_dist = po.action_dist(states, actions = actions, episode_starts = episode_starts, init_cache = start_cache)
        assert torch.allclose(seq_dist.log_prob(actions), old_lps, atol = 1e-5)

    if not use_gru:
        prepared = po.prepare_inputs(states, actions = actions, episode_starts = episode_starts, init_cache = start_cache)
        flat_obs = rearrange(prepared.obs, 'b t ... -> (b t) ...')
        flat_past = rearrange(prepared.past_actions, 'b t ... -> (b t) ...')
        flat_act = rearrange(actions, 'b t ... -> (b t) ...')
        flat_old_lp = rearrange(old_lps, 'b t ... -> (b t) ...')

        perm = torch.randperm(num_envs * steps)
        with torch.no_grad():
            mb_dist = po.action_dist(obs = flat_obs[perm], past_actions = flat_past[perm], obs_prepared = True)
            assert torch.allclose(mb_dist.log_prob(flat_act[perm]), flat_old_lp[perm], atol = 1e-5)


@pytest.mark.parametrize('num_discrete_actions', (5, (4, 3)))
def test_discrete_policy_opt_hpo(num_discrete_actions):
    torch.manual_seed(3)
    dim_state = 10
    dim_logits = num_discrete_actions if isinstance(num_discrete_actions, int) else sum(num_discrete_actions)
    wm = WorldModel(
        dim_state = dim_state,
        num_discrete_actions = num_discrete_actions,
        dim_sim_context = 0,
        dim_hiddens = (32,),
        pred_reward = True,
        pred_terminal = True
    )
    actor = MLP(dim_state, 32, dim_logits, activation = nn.GELU())
    critic = Critic(dim_state = dim_state, dim_goal = 0, dim_sim_context = 0, dim_hiddens = (32,))
    sm = SuperMimic(actor = actor, world_model = wm, critic = critic)
    po = sm.policy_optimizer(epochs = 2, minibatch_size = 8)

    assert po.action_log_std is None
    assert po.action_std is None

    s = torch.randn(3, dim_state)
    with torch.no_grad():
        assert po.act(s, deterministic = True).action.shape == po.act(s).action.shape

    stats = po.step(lambda: torch.randn(3, dim_state), lambda a: (torch.randn(3, dim_state), torch.randn(3), torch.zeros(3, dtype = torch.bool)), steps = 5)
    assert isinstance(stats, PolicyOptStats)
    assert not has_grads(wm)


def test_calc_gae_termination_vs_truncation_bootstrap():
    torch.manual_seed(4)
    sm, _, _, _ = make_continuous_supermimic()
    po = sm.policy_optimizer(gamma = 0.9, lam = 0.95, finite_time_gae = False)

    rewards = torch.ones(2, 4)
    values = torch.full((2, 4), 2.0)
    next_values = torch.full((2, 4), 10.0)
    terminated = torch.tensor([[False, True, False, False], [False, False, False, False]])
    truncated = torch.tensor([[False, False, False, False], [False, True, False, False]])

    gae = po.calc_gae(rewards, values, next_values = next_values, terminated = terminated, truncated = truncated)
    assert torch.isclose(gae.returns[0, 1], torch.tensor(1.0), atol = 1e-5)
    assert torch.isclose(gae.returns[1, 1], torch.tensor(10.0), atol = 1e-5)


def test_fixed_action_std_mask_and_dict_structured_actor():
    torch.manual_seed(5)
    dim_obs, dim_priv, dim_act, dim_goal = 10, 6, 4, 5
    wm = WorldModel(dim_state = dim_obs + dim_priv, dim_action = dim_act, dim_sim_context = 0, dim_hiddens = (32,), pred_reward = True, pred_terminal = True)
    actor = HumanoidActor(dim_obs = dim_obs, dim_action = dim_act, dim_goal = dim_goal, num_obs_frames = 2, num_action_frames = 1, num_goal_frames = 2, dim_latent = 8, dim_hiddens = (32,))
    critic = Critic(dim_state = dim_priv, dim_goal = dim_goal, dim_sim_context = 0, dim_hiddens = (32,))
    sm = SuperMimic(
        actor = actor, world_model = wm, critic = critic,
        actor_obs_key = 'obs', critic_state_key = 'priv',
        obs_history = HistoryWindow(2, dim_obs, pad_mode = 'replicate'),
        action_history = HistoryWindow(1, dim_act, lag = 1, pad_mode = 'zero'),
        goal_window = HistoryWindow(2, dim_goal, future = True, pad_mode = 'replicate')
    )
    po = sm.policy_optimizer(learnable_action_std = False)
    assert not isinstance(po.action_log_std, nn.Parameter)
    assert all(p is not po.action_log_std for p in po.policy_parameters())

    states = dict(obs = torch.randn(3, 5, dim_obs), priv = torch.randn(3, 5, dim_priv))
    goals = torch.randn(3, 6, dim_goal)
    actions = torch.randn(3, 5, dim_act)
    mask = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1], [1, 1, 0, 0, 0]], dtype = torch.bool)

    with torch.no_grad():
        dist = po.action_dist(states, actions = actions, actor_goals = goals)
        old_lp = dist.log_prob(actions)
        old_vals = sm.critic_value(states, goals = goals[:, :5])

    gae = po.calc_gae(
        torch.randn(3, 5), old_vals,
        next_states = dict(obs = torch.randn(3, dim_obs), priv = torch.randn(3, dim_priv)),
        next_goals = goals[:, 5]
    )
    loss = po.loss(
        actions, old_lp, gae.advantages,
        states = states, returns = gae.returns,
        actor_goals = goals, critic_goals = goals[:, :5], mask = mask
    )
    loss.backward()
    assert has_nonzero_grads(actor) and has_nonzero_grads(critic) and not has_grads(wm)


def test_wm_embed_and_dict_critic_warmup_hpo():
    torch.manual_seed(6)
    dim_obs, dim_priv, dim_action = 8, 4, 3
    wm = WorldModel(
        dim_state = dim_obs + dim_priv,
        dim_action = dim_action,
        dim_sim_context = 0,
        dim_hiddens = (16,),
        use_gru = True,
        pred_reward = True,
        pred_terminal = True
    )
    actor = Actor(dim_obs, 32, dim_action, dim_world_model_embed = wm.dim_embed)
    critic = Critic(dim_state = dim_priv, dim_goal = 0, dim_sim_context = 0, dim_hiddens = (32,), state_normalizer = True)
    sm = SuperMimic(
        actor = actor,
        world_model = wm,
        critic = critic,
        actor_obs_key = 'obs',
        critic_state_key = 'priv',
        use_world_model_embed = True
    )
    po = sm.policy_optimizer(epochs = 2, minibatch_size = 8)

    env_state = dict(obs = torch.randn(3, dim_obs), priv = torch.randn(3, dim_priv))

    def get_state():
        return env_state

    def step_env(actions):
        nonlocal env_state
        env_state = {k: v * 0.9 + 0.1 * torch.randn_like(v) for k, v in env_state.items()}
        reward = -env_state['obs'].square().mean(dim = -1)
        return env_state, reward, torch.zeros(3, dtype = torch.bool), torch.zeros(3, dtype = torch.bool)

    warmup = po.warmup_critic(get_state, step_env, steps = 6, num_rollouts = 2)
    assert len(warmup) == 2
    assert critic.state_normalizer.count.item() > 0

    stats = po.step(get_state, step_env, steps = 6)
    assert isinstance(stats, PolicyOptStats)
    assert not has_grads(wm)


@pytest.mark.parametrize('every_step_resets', (False, True))
def test_continual_world_model_learning_during_hpo(every_step_resets):
    torch.manual_seed(7)
    dim_state, dim_action, num_contacts = 8, 3, 2
    wm = WorldModel(
        dim_state = dim_state,
        dim_action = dim_action,
        dim_sim_context = 0,
        dim_hiddens = (32,),
        pred_reward = True,
        pred_terminal = True,
        num_contacts = num_contacts
    )
    actor = MLP(dim_state, 32, dim_action, activation = nn.GELU())
    critic = Critic(dim_state = dim_state, dim_goal = 0, dim_sim_context = 0, dim_hiddens = (32,))
    sm = SuperMimic(actor = actor, world_model = wm, critic = critic)

    po = sm.policy_optimizer(
        epochs = 2,
        minibatch_size = 8,
        world_model_trainer = True,
        world_model_horizon = 4,
        world_model_updates = 2
    )

    env_state = torch.randn(3, dim_state)
    t = [0]

    def get_state():
        return env_state

    def step_env(actions):
        nonlocal env_state
        t[0] += 1
        env_state = env_state * 0.9 + 0.1 * torch.randn_like(env_state)
        term = torch.ones(3, dtype = torch.bool) if every_step_resets else torch.tensor([t[0] == 3, False, False])
        trunc = torch.zeros(3, dtype = torch.bool)
        contacts = (torch.rand(3, num_contacts) > 0.5).float()
        return env_state, -env_state.square().mean(dim = -1), term, trunc, dict(contacts = contacts)

    wm_before = [p.detach().clone() for p in wm.parameters()]
    po.warmup_critic(get_state, step_env, steps = 6, num_rollouts = 1)
    assert all(torch.equal(a, b) for a, b in zip(wm_before, wm.parameters()))

    stats = po.step(get_state, step_env, steps = 6)
    assert stats.wm_loss > 0.
    assert po.world_model_trainer.steps == 2
    assert any(not torch.equal(a, b) for a, b in zip(wm_before, wm.parameters()))


def test_critic_state_noise_and_truncated_returns():
    torch.manual_seed(8)
    dim_state = 8
    critic = Critic(dim_state = dim_state, dim_goal = 0, dim_sim_context = 0, dim_hiddens = (32,), state_noise_scale = 0.05)
    s = torch.randn(4, dim_state)

    critic.eval()
    assert torch.equal(critic(s), critic(s))

    critic.train()
    assert not torch.equal(critic(s), critic(s))

    # truncated bootstraps next_values but cuts GAE trace; terminated cuts both
    rewards = torch.ones(2, 4)
    values = torch.full((2, 5), 2.0)
    values[:, -1] = 10.0
    pred_terminal = torch.tensor([[0., 1., 0., 0.], [0., 0., 0., 0.]])
    truncated = torch.tensor([[False, False, False, False], [False, True, False, False]])

    rets = Critic.calc_returns(rewards, values, pred_terminal = pred_terminal, truncated = truncated, discount_factor = 0.9, lam = 0.95)
    assert torch.isclose(rets[0, 1], torch.tensor(1.0), atol = 1e-5)
    assert torch.isclose(rets[1, 1], torch.tensor(2.8), atol = 1e-5)

    # critic_loss evaluates target_critic deterministically under temp_eval even with state_noise_scale > 0
    wm = WorldModel(dim_state = dim_state, dim_action = 3, dim_sim_context = 0, dim_hiddens = (32,))
    sm = SuperMimic(actor = MLP(dim_state, 16, 3), world_model = wm, critic = critic, use_ema_critic = True)
    sm.train()
    loss = sm.critic_loss(torch.randn(2, 5, dim_state), rewards, pred_terminal = pred_terminal, truncated = truncated)
    assert torch.isfinite(loss) and loss.item() >= 0.


def test_ema_critic_sync_and_cpu_buffer_copy():
    torch.manual_seed(9)
    sm, wm, actor, critic = make_continuous_supermimic()
    po = sm.policy_optimizer(epochs = 2, minibatch_size = 8, critic_lr = 1e-2)

    # mutable numpy buffer on CPU must be copied, not aliased
    buf_state = np.zeros((3, 12), dtype = np.float32)
    step_idx = [0]

    def get_state():
        return buf_state

    def step_env(actions):
        step_idx[0] += 1
        buf_state[:] = float(step_idx[0])
        return buf_state, np.ones(3, dtype = np.float32), np.zeros(3, dtype = bool), np.zeros(3, dtype = bool)

    rollout = po.collect(get_state, step_env, steps = 5)
    assert rollout.truncated is not None and rollout.truncated.shape == (3, 5)
    for t in range(5):
        assert torch.allclose(rollout.states[:, t], torch.full((3, 12), float(t)))
        assert torch.allclose(rollout.next_states[:, t], torch.full((3, 12), float(t + 1)))

    # warmup_critic hard-syncs supermimic.ema_critic to online critic
    ema_before = [p.detach().clone() for p in sm.target_critic.parameters()]
    po.warmup_critic(get_state, step_env, steps = 5, num_rollouts = 2)
    assert any(not torch.equal(a, b) for a, b in zip(ema_before, sm.target_critic.parameters()))
    assert all(torch.allclose(a, b, atol = 1e-6) for a, b in zip(critic.parameters(), sm.target_critic.parameters()))

    # update() keeps updating ema_critic
    ema_mid = [p.detach().clone() for p in sm.target_critic.parameters()]
    po.step(get_state, step_env, steps = 5)
    assert any(not torch.equal(a, b) for a, b in zip(ema_mid, sm.target_critic.parameters()))


@pytest.mark.parametrize('replay_ratio,every_step_resets,as_buffer_nt', [
    (0.5, False, False),
    (0.5, True, True),
    (1.0, False, True),
])
def test_replay_mixed_world_model_cotraining_and_on_rollout(replay_ratio, every_step_resets, as_buffer_nt):
    torch.manual_seed(10)
    dim_state, dim_action = 8, 3
    wm = WorldModel(
        dim_state = dim_state,
        dim_action = dim_action,
        dim_sim_context = 0,
        dim_hiddens = (32,),
        pred_reward = True,
        pred_terminal = True
    )
    actor = MLP(dim_state, 32, dim_action, activation = nn.GELU())
    critic = Critic(dim_state = dim_state, dim_goal = 0, dim_sim_context = 0, dim_hiddens = (32,))
    sm = SuperMimic(actor = actor, world_model = wm, critic = critic)

    BufferBatch = namedtuple('BufferBatch', ('state', 'action', 'next_state', 'terminal', 'reward'))
    seen_rollouts, replay_calls = [], []

    def replay_fn(bs, h):
        replay_calls.append((bs, h))
        if as_buffer_nt:
            return BufferBatch(
                state = torch.randn(bs, h, dim_state),
                action = torch.randn(bs, h, dim_action),
                next_state = torch.randn(bs, h, dim_state),
                terminal = torch.zeros(bs, h),
                reward = torch.randn(bs, h)
            )
        return dict(
            state = torch.randn(bs, dim_state),
            actions = torch.randn(bs, h, dim_action),
            next_states = torch.randn(bs, h, dim_state),
            next_terminals = torch.zeros(bs, h),
            next_rewards = torch.randn(bs, h)
        )

    po = sm.policy_optimizer(
        epochs = 2,
        minibatch_size = 8,
        world_model_trainer = True,
        world_model_horizon = 4,
        world_model_updates = 2,
        world_model_replay_fn = replay_fn,
        world_model_replay_ratio = replay_ratio,
        on_rollout = seen_rollouts.append
    )

    env_state = torch.randn(3, dim_state)
    def get_state(): return env_state
    def step_env(actions):
        nonlocal env_state
        env_state = env_state * 0.9 + 0.1 * torch.randn_like(env_state)
        term = torch.ones(3, dtype = torch.bool) if every_step_resets else torch.zeros(3, dtype = torch.bool)
        return env_state, -env_state.square().mean(dim = -1), term, torch.zeros(3, dtype = torch.bool)

    stats = po.step(get_state, step_env, steps = 6)
    assert len(seen_rollouts) == 1
    assert seen_rollouts[0].truncated is not None
    assert len(replay_calls) == 2
    assert replay_calls[0][1] == (1 if every_step_resets else 4)
    assert stats.wm_loss > 0.


@pytest.mark.parametrize('discrete', (False, True))
def test_enter_phase_adaptive_warmup_and_policy_kl_loss(discrete):
    torch.manual_seed(11)
    dim_state = 8
    wm_kw = dict(num_discrete_actions = (4, 3)) if discrete else dict(dim_action = 3)
    wm = WorldModel(dim_state = dim_state, dim_sim_context = 0, dim_hiddens = (32,), **wm_kw)
    actor = MLP(dim_state, 32, 7 if discrete else 3, activation = nn.GELU())
    critic = Critic(dim_state = dim_state, dim_goal = 0, dim_sim_context = 0, dim_hiddens = (32,))
    sm = SuperMimic(actor = actor, world_model = wm, critic = critic, use_ema_critic = True)

    po = sm.policy_optimizer(lr = 1e-4, total_steps = 4, epochs = 2, minibatch_size = 8)

    # proximal KL loss accepts either a precomputed distribution or a reference actor Module
    states = torch.randn(6, dim_state)
    ref_actor = copy.deepcopy(actor)
    with torch.no_grad():
        ref_dist = po.action_dist(states)

    assert torch.isclose(po.policy_kl_loss(ref_dist, states), torch.tensor(0.), atol = 1e-6)
    assert torch.isclose(po.policy_kl_loss(ref_actor, states), torch.tensor(0.), atol = 1e-6)

    with torch.no_grad():
        for p in actor.parameters():
            p.add_(0.1 * torch.randn_like(p))

    kl_from_dist = po.policy_kl_loss(ref_dist, states)
    kl_from_actor = po.policy_kl_loss(ref_actor, states)
    assert torch.isclose(kl_from_dist, kl_from_actor, atol = 1e-6)
    assert kl_from_actor.item() > 0.

    sm.zero_grad()
    if po.action_log_std is not None:
        po.action_log_std.grad = None
    kl_from_actor.backward()
    assert has_nonzero_grads(actor)
    assert all(p.grad is None for p in ref_actor.parameters())
    if not discrete:
        assert po.action_log_std.grad is None

    # enter_phase clears actor optimizer momentum, resets schedule & std, and clears stale schedule on constant lr
    def gs(): return torch.randn(3, dim_state)
    def se(a): return torch.randn(3, dim_state), torch.zeros(3), torch.zeros(3, dtype = torch.bool), torch.zeros(3, dtype = torch.bool)
    po.step(gs, se, steps = 4)
    assert len(po.actor_optimizer.state) > 0 and po.steps == 1

    po.enter_phase(lr = 5e-5, lr_end = 5e-6, total_steps = 10, action_std = 0.05 if not discrete else None)
    assert len(po.actor_optimizer.state) == 0 and po.steps == 0
    assert abs(po.lr - 5e-5) < 1e-10
    if not discrete:
        assert torch.allclose(po.action_std, torch.full((3,), 0.05), atol = 1e-6)

    po.enter_phase(lr = 2e-5)
    assert po.scheduler is None and abs(po.lr - 2e-5) < 1e-10
    po.step(gs, se, steps = 4)
    assert abs(po.lr - 2e-5) < 1e-10

    # adaptive warmup_critic early stop
    hist = po.warmup_critic(gs, se, steps = 4, num_rollouts = 5, min_rollouts = 1, target_ev = -10.0)
    assert len(hist) == 1


def test_project_conflicting_grads():
    p1 = nn.Parameter(torch.zeros(4))
    p2 = nn.Parameter(torch.zeros(2))
    ref = [torch.tensor([1., 0., 0., 0.]), torch.tensor([0., 1.])]

    # aligned: descent (-g) has positive dot product with +ref -> untouched
    p1.grad = torch.tensor([-2., 3., 0., 0.])
    p2.grad = torch.tensor([1., -1.])
    cos, projected = project_conflicting_grads([p1, p2], ref)
    assert not projected and cos > 0.
    assert torch.allclose(p1.grad, torch.tensor([-2., 3., 0., 0.]))
    assert torch.allclose(p2.grad, torch.tensor([1., -1.]))

    # conflicting: descent (-g) opposes +ref (i.e. <g, ref> > 0) -> orthogonalized to <g_proj, ref> == 0
    p1.grad = torch.tensor([2., 3., 0., 0.])
    p2.grad = torch.tensor([1., 2.])
    cos, projected = project_conflicting_grads([p1, p2], ref)
    assert projected and cos < 0.
    post_dot = (p1.grad * ref[0]).sum() + (p2.grad * ref[1]).sum()
    assert torch.isclose(post_dot, torch.tensor(0.), atol = 1e-6)
    # orthogonal coordinates preserved exactly
    assert torch.isclose(p1.grad[1], torch.tensor(3.), atol = 1e-6)
    assert torch.isclose(p2.grad[0], torch.tensor(1.), atol = 1e-6)


@pytest.mark.parametrize('use_history', (False, True))
@pytest.mark.parametrize('use_ensemble', (False, True))
def test_e2e_cotrained_ppo_world_model_pcgrad(use_history, use_ensemble):
    torch.manual_seed(7)
    dim_state, dim_obs, dim_action, num_envs = 10, 6, 3, 4

    def make_wm():
        return WorldModel(
            dim_state = dim_state,
            dim_action = dim_action,
            dim_sim_context = 0,
            dim_hiddens = (32,),
            pred_terminal = True
        )

    wm = WorldModelEnsemble(make_wm, num_members = 2) if use_ensemble else make_wm()
    obs_history = HistoryWindow(3, dim_obs, pad_mode = 'replicate') if use_history else None
    action_history = HistoryWindow(2, dim_action, lag = 1, pad_mode = 'zero') if use_history else None
    dim_in = (3 * dim_obs + 2 * dim_action) if use_history else dim_obs

    actor = Actor(dim_in, 32, dim_action, activation = nn.SiLU())
    critic = Critic(dim_state = dim_state, dim_goal = 0, dim_sim_context = 0, dim_hiddens = (32,))
    sm = SuperMimic(
        actor = actor,
        world_model = wm,
        critic = critic,
        use_ema_critic = True,
        state_to_obs = lambda s, _: s[..., :dim_obs],
        obs_history = obs_history,
        action_history = action_history,
        obs_normalizer = True,
        epistemic_penalty_weight = 0.2 if use_ensemble else 0.,
        reward_fn = lambda next_states, refs = None, actions = None, **_: -next_states.square().mean(dim = -1)
    )

    # Zero-boilerplate co-trained PPO + PCGrad(WM-BPTT) in one PolicyOptimizer call
    po = sm.policy_optimizer(
        method = 'ppo',
        lr = 2e-4,
        lr_end = 5e-5,
        total_steps = 4,
        init_action_std = 0.2,
        action_clip = (-1., 1.),
        epochs = 2,
        minibatch_size = 8,
        world_model_trainer = True,
        world_model_horizon = 4,
        world_model_updates = 2,
        bptt_updates = 3,
        bptt_horizon = 4,
        bptt_batch_size = 8,
        bptt_kl_weight = 0.25,
        bptt_pcgrad = True,
        bptt_warmup_steps = 1
    )

    env_state = torch.randn(num_envs, dim_state)

    def get_state():
        return env_state

    def step_env(actions):
        nonlocal env_state
        env_state = env_state * 0.85 + 0.15 * torch.cat((actions, torch.zeros(num_envs, dim_state - dim_action)), dim = -1)
        rew = -env_state.square().mean(dim = -1)
        done = torch.zeros(num_envs, dtype = torch.bool)
        return env_state, rew, done, done

    # step 0: within bptt_warmup_steps -> PPO + WM run, BPTT skipped
    stats0 = po.step(get_state, step_env, steps = 8)
    assert isinstance(stats0, PolicyOptStats)
    assert stats0.wm_loss > 0.
    assert stats0.bptt_loss == 0.

    # step 1+: joint PPO + WM + PCGrad(BPTT) updates actor, critic, and world model cleanly
    actor_before = [p.detach().clone() for p in actor.parameters()]
    wm_before = [p.detach().clone() for p in wm.parameters()]
    stats1 = po.step(get_state, step_env, steps = 8)
    assert stats1.wm_loss > 0.
    assert stats1.bptt_loss != 0.
    assert -1.01 <= stats1.bptt_cos <= 1.01
    assert 0. <= stats1.bptt_proj_frac <= 1.
    assert any(not torch.equal(a, b) for a, b in zip(actor_before, actor.parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(wm_before, wm.parameters()))
    # BPTT optimizer never includes action_log_std
    assert all(p is not po.action_log_std for g in po.bptt_optimizer.param_groups for p in g['params'])


def test_cotrained_ppo_bptt_discrete_custom_seed_and_backwards_compat():
    torch.manual_seed(13)
    dim_state, num_actions, num_envs = 8, 4, 4

    wm = WorldModel(dim_state = dim_state, num_discrete_actions = num_actions, dim_sim_context = 0, dim_hiddens = (32,))
    actor = MLP(dim_state, 32, num_actions, activation = nn.SiLU())
    critic = Critic(dim_state = dim_state, dim_goal = 0, dim_sim_context = 0, dim_hiddens = (32,))
    sm = SuperMimic(
        actor = actor,
        world_model = wm,
        critic = critic,
        reward_fn = lambda next_states, refs = None, actions = None, **_: -next_states.square().mean(dim = -1)
    )

    # Backwards compatibility: default bptt_updates=0 creates no BPTT optimizer and zeros BPTT stats
    po_default = sm.policy_optimizer(method = 'ppo', epochs = 2, minibatch_size = 8)
    assert po_default.bptt_updates == 0 and po_default.bptt_optimizer is None

    def get_state():
        return torch.randn(num_envs, dim_state)

    def step_env(actions):
        ns = torch.randn(num_envs, dim_state)
        return ns, -ns.square().mean(dim = -1), torch.zeros(num_envs, dtype = torch.bool), torch.zeros(num_envs, dtype = torch.bool)

    stats_def = po_default.step(get_state, step_env, steps = 6)
    assert stats_def.bptt_loss == 0. and stats_def.bptt_cos == 0. and stats_def.bptt_proj_frac == 0.

    # Discrete actions + external bptt_seed_fn
    seed_calls = []

    def custom_seed_fn(bs: int):
        seed_calls.append(bs)
        return dict(state = torch.randn(bs, dim_state))

    po_ct = sm.policy_optimizer(
        method = 'ppo',
        epochs = 2,
        minibatch_size = 8,
        world_model_trainer = True,
        world_model_horizon = 4,
        world_model_updates = 2,
        bptt_updates = 2,
        bptt_horizon = 3,
        bptt_batch_size = 6,
        bptt_kl_weight = 0.1,
        bptt_pcgrad = True,
        bptt_stop_step = 1,
        bptt_seed_fn = custom_seed_fn
    )
    stats_ct = po_ct.step(get_state, step_env, steps = 6)
    assert seed_calls == [6, 6]
    assert stats_ct.wm_loss > 0. and stats_ct.bptt_loss != 0.

    # After bptt_stop_step, PolicyOptimizer switches cleanly to pure PPO (skips WM & BPTT)
    stats_post = po_ct.step(get_state, step_env, steps = 6)
    assert seed_calls == [6, 6]
    assert stats_post.wm_loss == 0. and stats_post.bptt_loss == 0.
