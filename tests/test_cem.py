import torch

from supermimic_pytorch import Actor, Critic, WorldModel, WorldModelCEM, WorldModelEnsemble


def test_cem_with_single_world_model_and_critic():
    torch.manual_seed(0)
    wm = WorldModel(dim_state = 6, dim_action = 2, dim_sim_context = 0, dim_hiddens = (32, 32), pred_reward = True, state_normalizer = False)
    actor = Actor(6, 32, 32, 2)
    critic = Critic(dim_state = 6, dim_goal = 0, dim_sim_context = 0, dim_hiddens = (32, 32))

    cem = WorldModelCEM(dim_action = 2, horizon = 6, num_samples = 16, num_elites = 4, num_iters = 1)
    out = cem.plan(wm, torch.randn(3, 6), actor = actor, critic = critic, commit_steps = 2)

    assert out.actions.shape == (3, 2, 2)
    assert out.full_plan.shape == (3, 6, 2)
    assert out.best_score.shape == (3,)
    assert out.advantage.shape == (3,)
    assert out.actions.min() >= -1. and out.actions.max() <= 1.


def test_cem_with_ensemble_ac_trust_and_exploration():
    torch.manual_seed(1)
    ens = WorldModelEnsemble(
        lambda: WorldModel(dim_state = 6, dim_action = 2, dim_sim_context = 0, dim_hiddens = (32, 32), pred_reward = True, state_normalizer = False),
        num_members = 3
    )
    cem = WorldModelCEM(dim_action = 2, horizon = 8, num_samples = 24, num_elites = 4, num_iters = 1)
    s0 = torch.randn(4, 6)
    beta = torch.tensor([0., 0., 0.5, 0.5])
    pess = torch.tensor([0.4, 0.4, 0., 0.])

    out = cem.plan(ens, s0, beta_explore = beta, lambda_pess = pess, commit_steps = 2)
    assert out.actions.shape == (4, 2, 2)
    assert (out.mean_uncertainty >= 0.).all()
    cem.reset_warmstart(torch.tensor([True, False, False, True]))


def test_cem_solves_simple_linear_dynamics():
    torch.manual_seed(2)
    wm = torch.nn.Identity()

    def step_fn(state, action):
        next_s = state + 0.2 * action
        return next_s, -next_s.pow(2).sum(dim = -1), None, action.new_zeros(action.shape[0])

    cem = WorldModelCEM(dim_action = 2, horizon = 8, num_samples = 48, num_elites = 8, num_iters = 2)
    s0 = torch.tensor([[1., -1.], [-0.8, 0.6]])
    out = cem.plan(wm, s0, step_fn = step_fn, commit_steps = 1)
    assert (out.actions[:, 0] * s0 < 0.).all()


def test_cem_single_elite_and_ac_trust_rejects_hallucination():
    torch.manual_seed(3)
    wm = torch.nn.Identity()

    def step_fn(state, action):
        a0 = action[:, 0]
        next_s = state + 0.1 * action
        rew = torch.where(a0 > 0.1, torch.full_like(a0, 0.4), torch.where(a0 < -0.1, torch.full_like(a0, 1.), torch.zeros_like(a0)))
        sigma = torch.where(a0 < -0.1, torch.full_like(a0, 10.), torch.full_like(a0, 0.5))
        return next_s, rew, None, sigma

    cem = WorldModelCEM(dim_action = 2, horizon = 6, num_samples = 32, num_elites = 1, num_iters = 2, epistemic_margin = 2.)
    out = cem.plan(wm, torch.zeros(4, 2), lambda_pess = 0.8, sigma_ref = 1., step_fn = step_fn, commit_steps = 1)
    assert torch.isfinite(out.actions).all()
    assert (out.actions[:, 0, 0] > 0.1).all()


def test_cem_batch_one_horizon_one_and_scalar_tensors():
    torch.manual_seed(4)
    wm = WorldModel(dim_state = 6, dim_action = 2, dim_sim_context = 0, dim_hiddens = (16, 16), pred_reward = True, state_normalizer = False)
    actor = Actor(6, 16, 16, 2)
    critic = Critic(dim_state = 6, dim_goal = 0, dim_sim_context = 0, dim_hiddens = (16, 16))

    cem = WorldModelCEM(dim_action = 2, horizon = 1, num_samples = 8, num_elites = 2, num_iters = 1)
    out = cem.plan(
        wm,
        torch.randn(1, 6),
        actor = actor,
        critic = critic,
        lambda_pess = torch.tensor(0.5),
        beta_explore = torch.tensor(0.2),
        commit_steps = 1
    )
    assert out.actions.shape == (1, 1, 2)
    assert out.full_plan.shape == (1, 1, 2)
    assert out.best_score.shape == (1,)
    assert torch.isfinite(out.actions).all()
