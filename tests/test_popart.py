import torch
from torch.optim import AdamW

from supermimic_pytorch import (
    Actor,
    Critic,
    PopArt,
    SuperMimic,
    WorldModel,
    WorldModelTrainer
)


def test_popart_e2e():
    torch.manual_seed(0)

    dim_state, dim_action = 8, 2

    # defaults off

    default_critic = Critic(dim_state = dim_state, dim_goal = 0, dim_sim_context = 0, dim_hiddens = (32, 32))
    assert not default_critic.use_popart
    assert default_critic.popart is None

    # exact POP output preservation across large shifts, multi-task masks, freeze & reset

    popart = PopArt(32, 3, beta = 0.2, min_std = 1e-4)
    h = torch.randn(16, 32)
    task_mask = torch.ones(64, 3)
    task_mask[:, 1] = 0.
    w1_before, b1_before = popart.linear.weight[1].clone(), popart.linear.bias[1].clone()

    for scale, shift in ((1e-2, 0.), (1e3, 5e3), (5e2, -2e3)):
        out_before = popart(h).clone()
        popart.update_stats(torch.randn(64, 3) * scale + shift, mask = task_mask)
        torch.testing.assert_close(popart(h), out_before, rtol = 1e-4, atol = 1e-3)

    assert popart.step[0].item() == 3 and popart.step[1].item() == 0 and popart.step[2].item() == 3
    assert popart.mean[1].item() == 0. and popart.std[1].item() == 1.
    assert torch.equal(popart.linear.weight[1], w1_before) and torch.equal(popart.linear.bias[1], b1_before)
    torch.testing.assert_close(popart.denormalize(popart.normalize(out_before)), out_before, rtol = 1e-4, atol = 1e-3)

    mean_frozen = popart.mean.clone()
    popart.freeze().update_stats(torch.randn(64, 3) * 1e4)
    torch.testing.assert_close(popart.mean, mean_frozen)
    out_before_reset = popart.unfreeze()(h).clone()
    popart.reset(preserve_outputs = True)
    torch.testing.assert_close(popart(h), out_before_reset, rtol = 1e-4, atol = 1e-3)
    assert popart.step.sum().item() == 0

    # SuperMimic (EMA critic + critic_loss + actor_loss) & PolicyOptimizer (PPO + WM-BPTT) at 1000x reward scale

    actor = Actor(dim_state, 32, 32, dim_action)
    world_model = WorldModel(
        dim_state = dim_state,
        dim_action = dim_action,
        dim_sim_context = 0,
        dim_hiddens = (32, 32),
        normed_mlp = True,
        pred_reward = True,
        pred_terminal = True
    )
    critic = Critic(
        dim_state = dim_state,
        dim_goal = 0,
        dim_sim_context = 0,
        dim_hiddens = (32, 32),
        normed_mlp = True,
        use_popart = True,
        popart_beta = 0.25
    )

    sm = SuperMimic(
        actor = actor,
        world_model = world_model,
        critic = critic,
        use_ema_critic = True,
        critic_ema_decay = 0.9,
        normalize_actor_loss_by_popart = True
    )
    assert not SuperMimic(actor = actor, world_model = world_model, critic = default_critic).normalize_actor_loss_by_popart

    probe_s = torch.randn(8, dim_state)
    critic_opt = AdamW(critic.parameters(), lr = 3e-3)
    actor_opt = AdamW(actor.parameters(), lr = 1e-3)

    for _ in range(12):
        states = torch.randn(16, 7, dim_state)
        rewards = 1000. * (states[:, :-1, 0] + 2.)
        terminals = torch.zeros(16, 6)

        c_loss = sm.critic_loss(states, rewards, terminals)
        assert torch.isfinite(c_loss)
        critic_opt.zero_grad()
        c_loss.backward()
        critic_opt.step()

        sm.update_ema()
        torch.testing.assert_close(sm.target_critic.popart.mean, sm.critic.popart.mean)
        torch.testing.assert_close(sm.target_critic.popart.std, sm.critic.popart.std)

    assert critic.popart.mean.item() > 500. and critic.popart.std.item() > 100.

    # exact convex EMA equivalence when backbone matches: V_ema_new == decay * V_ema_old + (1 - decay) * V_online
    sm.sync_ema_critic()
    with torch.no_grad():
        torch.testing.assert_close(sm.target_critic(probe_s), sm.critic(probe_s))
        v_ema_old = sm.target_critic(probe_s).clone()
        critic.popart.update_stats(torch.randn(64) * 2000. - 3000.)
        critic.popart.linear.bias.add_(0.5)
        v_online = sm.critic(probe_s).clone()
        sm.update_ema()
        decay = sm.ema_critic.get_current_decay()
        expected = decay * v_ema_old + (1. - decay) * v_online
        torch.testing.assert_close(sm.target_critic(probe_s), expected, rtol = 1e-4, atol = 1e-2)

    rollout = sm(probe_s, num_rollout_timesteps = 4)
    a_loss = sm.actor_loss(rollout.rewards, rollout.terminals, final_state = rollout.states[:, -1])
    assert torch.isfinite(a_loss)
    actor_opt.zero_grad()
    a_loss.backward()
    actor_opt.step()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in actor.parameters())

    wm_trainer = WorldModelTrainer(world_model, lr = 1e-3)
    policy_opt = sm.policy_optimizer(
        method = 'ppo',
        lr = 3e-4,
        critic_lr = 1e-3,
        epochs = 2,
        minibatch_size = 16,
        world_model_trainer = wm_trainer,
        world_model_updates = 2,
        world_model_horizon = 4,
        world_model_batch_size = 16,
        bptt_updates = 2,
        bptt_horizon = 4,
        bptt_batch_size = 16,
        bptt_warmup_steps = 0,
        sync_ema_critic = True
    )

    cur_s = torch.randn(4, dim_state)

    def get_state():
        return cur_s

    def step_env(actions):
        nonlocal cur_s
        next_s = cur_s * 0.9 + 0.1 * torch.randn_like(cur_s)
        rew = 1000. * (next_s[:, 0] + 1.5)
        zeros_b = torch.zeros(4, dtype = torch.bool)
        cur_s = next_s
        return next_s, rew, zeros_b, zeros_b

    stats = policy_opt.step(get_state, step_env, steps = 8)
    assert torch.isfinite(torch.tensor([stats.actor_loss, stats.critic_loss, stats.wm_loss, stats.bptt_loss])).all()
