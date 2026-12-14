import inspect
import math
import torch
from supermimic_pytorch import AnticipatoryContactHead, ContactAuxStats, Critic, future_contact_bins
from supermimic_pytorch.contact_aux import (
    AnticipatoryContactHead as DirectAnticipatoryContactHead,
    ContactAuxStats as DirectContactAuxStats,
    future_contact_bins as direct_future_contact_bins,
)


def test_contact_aux_module_exports():
    assert AnticipatoryContactHead is DirectAnticipatoryContactHead
    assert ContactAuxStats is DirectContactAuxStats
    assert future_contact_bins is direct_future_contact_bins

    import train_microduck
    import train_microduck_standup
    assert 'use_contact_aux' in inspect.signature(train_microduck.train).parameters
    assert 'use_contact_aux' in inspect.signature(train_microduck_standup.train).parameters
    assert train_microduck.NUM_FEET == 2
    assert train_microduck_standup.NUM_BODY_CONTACTS == 8
    assert train_microduck_standup.CONTACT_BODY_NAMES[:2] == ('left_foot', 'right_foot')


def test_future_contact_bins_2d_and_3d():
    ep = torch.zeros(25, 2)
    ep[3, 0] = 1.0
    ep[11, 1] = 1.0
    targets, mask = future_contact_bins(ep, num_bins = 4, bin_width = 5, mode = 'any')
    assert targets.shape == (25, 4, 2)
    assert mask.shape == (25, 4)
    assert targets[0, 0, 0] == 1.0 and targets[0, 0, 1] == 0.0
    assert targets[0, 2, 1] == 1.0 and targets[0, 2, 0] == 0.0
    assert mask[0].all()
    assert not mask[24].any()

    win = torch.zeros(4, 20, 8)
    win[1, 6, 7] = 1.0
    t3, m3 = future_contact_bins(win, num_bins = 4, bin_width = 5, mode = 'any')
    assert t3.shape == (4, 4, 8) and m3.shape == (4, 4)
    assert m3.all()
    assert t3[1, 1, 7] == 1.0 and t3[1, 0, 7] == 0.0


def test_anticipatory_contact_head_feet_only_and_full_body():
    critic = Critic(dim_state = 47, dim_goal = 0, dim_sim_context = 0, dim_hiddens = (128, 128), normed_mlp = True)
    states = torch.randn(8, 47)
    actions = torch.randn(8, 14)
    actor_h = torch.randn(8, 256, requires_grad = True)

    # 1. Gait: 2 feet only
    head_feet = AnticipatoryContactHead(dim = 256, num_actions = 14, num_contacts = 2, num_bins = 4, num_feet = 2, dim_critic = critic.dim_hidden)
    targets_f = torch.randint(0, 2, (8, 4, 2)).float()
    mask = torch.ones(8, 4, dtype = torch.bool)

    assert head_feet(actor_h, actions).shape == (8, 4, 2)
    assert head_feet(critic.latent(states), critic = True).shape == (8, 4, 2)

    loss_a, stats_a = head_feet(actor_h, actions, targets = targets_f, mask = mask, return_stats = True)
    loss_c = head_feet(critic.latent(states), targets = targets_f, mask = mask, critic = True)
    (loss_a + loss_c).backward()
    assert isinstance(stats_a, ContactAuxStats)
    assert actor_h.grad is not None and torch.isfinite(actor_h.grad).all()
    assert math.isnan(stats_a.body_acc)
    assert 0.0 <= stats_a.foot_acc <= 1.0 and len(stats_a.bin_acc) == 4

    # 2. Stand-up: 8 anatomical bodies (2 feet + 6 body pivots), optional mask = None
    actor_h2 = torch.randn(8, 256, requires_grad = True)
    head_body = AnticipatoryContactHead(dim = 256, num_actions = 14, num_contacts = 8, num_bins = 4, bin_width = 5, num_feet = 2, body_loss_share = 0.5, dim_critic = critic.dim_hidden)
    assert head_body.horizon == 20
    actor_ids = {id(p) for p in head_body.actor_parameters()}
    critic_ids = {id(p) for p in head_body.critic_parameters()}
    assert actor_ids.isdisjoint(critic_ids)
    assert actor_ids | critic_ids == {id(p) for p in head_body.parameters()}

    targets_b, mask_b = head_body.targets(torch.randint(0, 2, (8, 20, 8)).float())
    loss_ab, stats_ab = head_body(actor_h2, actions, targets = targets_b, mask = mask_b, return_stats = True)
    loss_cb = head_body(critic.latent(states), targets = targets_b, return_stats = False, critic = True)
    (loss_ab + loss_cb).backward()
    assert actor_h2.grad is not None and torch.isfinite(actor_h2.grad).all()
    assert not math.isnan(stats_ab.body_acc)
    assert 0.0 <= stats_ab.foot_acc <= 1.0 and 0.0 <= stats_ab.body_acc <= 1.0


def test_from_supermimic_and_actor_critic_losses():
    from supermimic_pytorch import HistoryWindow, SuperMimic, WorldModel
    from train_microduck import DIM_PROPRIO, DIM_STATE, NUM_JOINTS, MicroDuckActor

    actor = MicroDuckActor(obs_window = 6, action_window = 3, dim_hidden = 64, depth = 2)
    wm = WorldModel(dim_state = DIM_STATE, dim_action = NUM_JOINTS, dim_sim_context = 0, dim_hiddens = (64, 64))
    critic = Critic(dim_state = DIM_STATE, dim_goal = 0, dim_sim_context = 0, dim_hiddens = (64, 64), normed_mlp = True)
    sm = SuperMimic(
        actor = actor,
        world_model = wm,
        critic = critic,
        state_to_obs = lambda s, _: s[..., :DIM_PROPRIO],
        obs_history = actor.obs_history,
        action_history = actor.action_history,
        obs_normalizer = True,
    )
    head = AnticipatoryContactHead.from_supermimic(sm, num_contacts = 8, num_bins = 4, bin_width = 5, num_feet = 2)
    actor_opt = torch.optim.AdamW([dict(params = actor.parameters()), dict(params = list(head.actor_parameters()), lr = 1e-3)])
    critic_opt = torch.optim.AdamW([dict(params = critic.parameters()), dict(params = list(head.critic_parameters()), lr = 1e-3)])

    states = torch.randn(4, 26, DIM_STATE)
    actions = torch.randn(4, 26, NUM_JOINTS).tanh()
    contacts = torch.randint(0, 2, (4, 26, 8)).float()
    sm.obs_normalizer.update(states[:, 0, :DIM_PROPRIO])

    a_loss, c_loss, stats = head.actor_critic_losses(sm, states, actions, contacts, t0 = 5)
    actor_opt.zero_grad(); a_loss.backward(); actor_opt.step()
    critic_opt.zero_grad(); c_loss.backward(); critic_opt.step()
    assert isinstance(stats, ContactAuxStats) and math.isfinite(stats.loss)


def test_critic_latent_both_mlp_variants():
    states = torch.randn(6, 24)
    for normed in (False, True):
        critic = Critic(dim_state = 24, dim_goal = 0, dim_sim_context = 0, dim_hiddens = (64, 32), normed_mlp = normed)
        h = critic.latent(states)
        assert h.shape == (6, 32)
        assert critic.dim_hidden == 32
        v = critic(states)
        assert v.shape == (6,)
        assert torch.allclose(v, critic.net(states).squeeze(-1), atol = 1e-6)


def test_actor_critic_losses_forwards_sim_context():
    from supermimic_pytorch import SuperMimic, WorldModel
    from train_microduck import DIM_PROPRIO, DIM_STATE, NUM_JOINTS, MicroDuckActor

    seen_ctx = []
    actor = MicroDuckActor(obs_window = 6, action_window = 3, dim_hidden = 64, depth = 2)
    wm = WorldModel(dim_state = DIM_STATE, dim_action = NUM_JOINTS, dim_sim_context = 4, dim_hiddens = (64, 64))
    critic = Critic(dim_state = DIM_STATE, dim_goal = 0, dim_sim_context = 4, dim_hiddens = (64, 64), normed_mlp = True)

    def state_to_obs(s, ctx):
        seen_ctx.append(ctx)
        return s[..., :DIM_PROPRIO]

    sm = SuperMimic(
        actor = actor,
        world_model = wm,
        critic = critic,
        state_to_obs = state_to_obs,
        obs_history = actor.obs_history,
        action_history = actor.action_history,
        obs_normalizer = None,
    )
    head = AnticipatoryContactHead.from_supermimic(sm, num_contacts = 2, num_bins = 4, bin_width = 5, num_feet = 2)
    states = torch.randn(4, 26, DIM_STATE)
    actions = torch.randn(4, 26, NUM_JOINTS).tanh()
    contacts = torch.randint(0, 2, (4, 26, 2)).float()
    sim_ctx = torch.randn(4, 4)

    a_loss, c_loss, stats = head.actor_critic_losses(sm, states, actions, contacts, t0 = 5, sim_context = sim_ctx)
    (a_loss + c_loss).backward()
    assert len(seen_ctx) == 1 and seen_ctx[0] is sim_ctx
    assert isinstance(stats, ContactAuxStats) and math.isfinite(stats.loss)
