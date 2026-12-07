import torch

from supermimic_pytorch import WorldModel, WorldModelEnsemble
from supermimic_pytorch.epistemic import (
    EpistemicConditioner,
    RandomizedPrior,
    RunningUncertaintyNormalizer,
    ac_trust_rewards,
    beta_aware_td_weights,
    telescoping_lambda_return,
)


def test_running_uncertainty_normalizer():
    norm = RunningUncertaintyNormalizer(ema_decay=0.5, init_ref=1.0)
    norm.update(torch.tensor([0.2, 0.2, 0.4, 0.6]), use_median=True)
    assert bool(norm.initialized.item())
    assert torch.isclose(norm.sigma_ref, torch.tensor(0.2), atol=1e-5)
    norm.update(torch.tensor([0.6, 0.6, 0.6]), use_median=True)
    assert torch.isclose(norm.sigma_ref, torch.tensor(0.4), atol=1e-5)
    assert torch.isclose(norm.ratio(torch.tensor(0.8)), torch.tensor(2.0), atol=1e-5)


def test_conditioner_shapes_and_schedules():
    cond = EpistemicConditioner(dim_out=16, beta_min=-1.0, beta_max=1.0)
    betas = cond.sample_train_betas(64, torch.device('cpu'))
    assert betas.shape == (64,)
    assert (betas >= -1.0).all() and (betas <= 1.0).all()
    assert (betas < 0.0).any() and (betas == 0.0).any() and (betas > 0.0).any()

    emb = cond(betas)
    assert emb.shape == (64, 16)
    assert (cond(torch.tensor([-1.0])) - cond(torch.tensor([+1.0]))).norm().item() > 0.1

    ladder = cond.env_beta_ladder(16, torch.device('cpu'), exploit_frac=0.50)
    assert ladder.shape == (16,)
    assert (ladder[:8] <= 0.0).all()
    assert (ladder[8:] > 0.0).all()
    assert (ladder[1:] >= ladder[:-1] - 1e-6).all()


def test_ac_trust_zero_contact_repulsion_and_detached_gate():
    # Neutral zero-reward uncertain trajectory gets zero penalty
    rew_zero = torch.zeros(2, 6)
    u_high = torch.full((2, 6), 10.0)
    assert torch.allclose(ac_trust_rewards(rew_zero, u_high, pess_strength=2.0, margin=2.0), rew_zero)

    # Non-zero base_reward with unchanged reward under extreme uncertainty: ZERO repulsion
    base = torch.tensor([0.7, 0.4])
    rew_const = base.unsqueeze(-1).expand(2, 6).clone()
    assert torch.allclose(
        ac_trust_rewards(rew_const, u_high, pess_strength=2.0, margin=2.0, base_reward=base),
        rew_const,
        atol=1e-6,
    )

    # Hallucinated spike downstream of an uncertain transition is suppressed by cumulative trust
    rew_post = torch.tensor([[0.5, 0.5, 1.0, 1.0]])
    u_early = torch.tensor([[1.0, 8.0, 1.0, 1.0]])
    out_post = ac_trust_rewards(rew_post, u_early, pess_strength=1.0, margin=2.0, base_reward=torch.tensor([0.5]))
    assert out_post[0, 2].item() < 0.55

    # Default detach_trust=True guarantees ZERO repulsive gradient w.r.t. uncertainty u_ratio
    u_grad = torch.tensor([[1.0, 4.0, 4.0, 1.0]], requires_grad=True)
    r_grad = torch.tensor([[0.5, 0.8, 1.0, 1.0]], requires_grad=True)
    ac_trust_rewards(r_grad, u_grad, pess_strength=1.0, margin=2.0, base_reward=torch.tensor([0.5])).sum().backward()
    assert u_grad.grad is None or torch.allclose(u_grad.grad, torch.zeros_like(u_grad.grad))
    assert r_grad.grad is not None and 0.0 < r_grad.grad[0, 1].item() < 0.5


def test_telescoping_lambda_return_and_beta_aware_td_weights():
    rews = torch.zeros(3, 12)
    vals = torch.full((3, 12), 10.0)
    alphas = torch.tensor([[1.0] * 11, [0.5] * 11, [0.0] * 11])
    assert torch.allclose(telescoping_lambda_return(rews, vals, alphas, gamma=1.0), torch.full((3,), 10.0), atol=1e-5)

    pred = torch.tensor([5.0, 5.0, 5.0, 5.0])
    target = torch.tensor([8.0, 2.0, 8.0, 2.0])
    betas = torch.tensor([-1.0, -1.0, +1.0, +1.0])
    w = beta_aware_td_weights(pred, target, betas, explore_downside_decay=0.85)
    assert torch.allclose(w, torch.tensor([1.0, 1.0, 1.0, 0.15]), atol=1e-5)


def test_randomized_prior_epistemic_contrast():
    torch.manual_seed(7)
    wm = WorldModelEnsemble(
        lambda: WorldModel(
            dim_state=4,
            dim_action=2,
            dim_sim_context=0,
            dim_hiddens=(32, 32),
            pred_residual_state=True,
            physics_prior=RandomizedPrior(4, 2, dim_hidden=32, scale=0.25, freq=3.0),
        ),
        num_members=4,
    )
    opt = torch.optim.Adam(wm.parameters(), lr=3e-3)
    s_id = torch.randn(64, 4) * 0.25
    a_id = torch.randn(64, 2) * 0.25
    ns_id = s_id + 0.05 * torch.cat((a_id, a_id), dim=-1)
    for _ in range(80):
        loss, _, _ = wm.rollout(s_id, a_id.unsqueeze(1), ns_id.unsqueeze(1))
        opt.zero_grad(); loss.backward(); opt.step()

    wm.eval()
    with torch.no_grad():
        u_id = wm(s_id, a_id).state_std.mean().item()
        u_ood = wm(torch.randn(64, 4) * 2.0 + 3.0, torch.randn(64, 2)).state_std.mean().item()
    assert u_ood > 3.0 * u_id
