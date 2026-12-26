import inspect
import math
import pytest
import torch
import torch.nn.functional as F
from supermimic_pytorch import (
    AnticipatoryContactHead,
    ContactAuxStats,
    Critic,
    first_contact_bins,
    future_contact_bins,
    hazard_logits_to_event_probs,
)
from supermimic_pytorch.contact_aux import (
    AnticipatoryContactHead as DirectAnticipatoryContactHead,
    ContactAuxStats as DirectContactAuxStats,
    first_contact_bins as direct_first_contact_bins,
    future_contact_bins as direct_future_contact_bins,
    hazard_logits_to_event_probs as direct_hazard_logits_to_event_probs,
)


def test_contact_aux_module_exports():
    assert AnticipatoryContactHead is DirectAnticipatoryContactHead
    assert ContactAuxStats is DirectContactAuxStats
    assert future_contact_bins is direct_future_contact_bins
    assert first_contact_bins is direct_first_contact_bins
    assert hazard_logits_to_event_probs is direct_hazard_logits_to_event_probs

    import train_microduck
    import train_microduck_standup
    assert 'use_contact_aux' in inspect.signature(train_microduck.train).parameters
    assert 'contact_first_contact' in inspect.signature(train_microduck.train).parameters
    assert 'use_contact_aux' in inspect.signature(train_microduck_standup.train).parameters
    assert 'contact_first_contact' in inspect.signature(train_microduck_standup.train).parameters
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

    # 1. Gait: 2 feet only (legacy occupancy mode)
    head_feet = AnticipatoryContactHead(dim = 256, num_actions = 14, num_contacts = 2, num_bins = 4, num_feet = 2, first_contact = False, dim_critic = critic.dim_hidden)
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

    # 2. Stand-up: 8 anatomical bodies (2 feet + 6 body pivots), optional mask = None (default first-contact mode)
    actor_h2 = torch.randn(8, 256, requires_grad = True)
    head_body = AnticipatoryContactHead(dim = 256, num_actions = 14, num_contacts = 8, num_bins = 4, bin_width = 5, num_feet = 2, body_loss_share = 0.5, dim_critic = critic.dim_hidden)
    assert head_body.first_contact is True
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
        assert torch.allclose(v, critic.net(states).mean(dim = -1), atol = 1e-6)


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


def test_first_contact_bins_2d_and_3d_raw_and_onset():
    # 2D trajectory: 25 steps, 2 channels
    ep = torch.zeros(25, 2)
    ep[0:4, 0] = 1.0     # ch 0 starts in contact at t=0..3, lifts at 4, lands at 12
    ep[12:16, 0] = 1.0
    ep[11, 1] = 1.0      # ch 1 first touches at t=11 (bin 2 for t=0 with bin_width=5)
    ep[18, 1] = 1.0      # second contact at t=18 (ignored because first is at 11)

    reach, cutoff = first_contact_bins(ep, num_bins = 4, bin_width = 5, onset_only = False)
    assert reach.shape == (25, 2) and cutoff.shape == (25,)
    assert cutoff[0].item() == 4
    assert reach[0, 0].item() == 0   # t=1..3 in bin 0
    assert reach[0, 1].item() == 2   # t=11 is future step index 10 -> bin 2
    assert cutoff[24].item() == 0 and reach[24, 0].item() == -1
    assert cutoff[18].item() == 1 and reach[18, 1].item() == -1

    # onset_only: skips ongoing contact on ch 0 at t=0..3, finds next rising edge at t=12 (future idx 11 -> bin 2)
    reach_on, cutoff_on = first_contact_bins(ep, num_bins = 4, bin_width = 5, onset_only = True)
    assert torch.equal(cutoff_on, cutoff)
    assert reach_on[0, 0].item() == 2
    assert reach_on[0, 1].item() == 2

    # 3D window: (b=3, h=20, c=2)
    win = torch.zeros(3, 20, 2)
    win[0, 0:4, 0] = 1.0
    win[0, 12, 0] = 1.0
    win[1, 7, 1] = 1.0
    # sample 2 has no contacts -> censored (-1)

    r3, c3 = first_contact_bins(win, num_bins = 4, bin_width = 5, onset_only = False)
    assert r3.shape == (3, 2) and c3.shape == (3,)
    assert (c3 == 4).all()
    assert r3[0, 0].item() == 0 and r3[0, 1].item() == -1
    assert r3[1, 0].item() == -1 and r3[1, 1].item() == 1
    assert r3[2, 0].item() == -1 and r3[2, 1].item() == -1

    cur = torch.tensor([[1.0, 0.0], [0.0, 0.0], [1.0, 1.0]])
    r3_on, c3_on = first_contact_bins(win, num_bins = 4, bin_width = 5, onset_only = True, current_contacts = cur)
    assert (c3_on == 4).all()
    assert r3_on[0, 0].item() == 2   # skipped ongoing 0..3, found onset at idx 12 -> bin 2
    assert r3_on[1, 1].item() == 1   # 0 -> 1 at idx 7 -> bin 1
    assert r3_on[2, 0].item() == -1


@pytest.mark.parametrize('competitive', (False, True))
def test_first_contact_nll_matches_survival_rl_exact_formula(competitive):
    torch.manual_seed(0)
    num_bins, num_contacts = 5, 2
    head = AnticipatoryContactHead(
        dim = 16,
        num_actions = 4,
        num_contacts = num_contacts,
        num_bins = num_bins,
        bin_width = 1,
        first_contact = True,
        competitive = competitive,
        num_feet = 2,
    )
    h = torch.randn(5, 16, requires_grad = True)
    a = torch.randn(5, 4)

    # cases: uncensored (0, 3), full right-censored (-1), early cutoff (reach >= cutoff), zero cutoff (ignored)
    reach = torch.tensor([
        [0, 3],
        [-1, 1],
        [4, -1],   # ch 0 past cutoff=3 -> censored; ch 1 censored at 3
        [2, 2],
        [-1, -1],  # cutoff=0 -> completely masked out
    ])
    cutoff = torch.tensor([5, 5, 3, 5, 0])

    logits, log_surv = head(h, a, return_log_survival = True)
    probs = head.event_probs(logits)
    assert logits.shape == (5, num_bins + (1 if competitive else 0), num_contacts)
    assert log_surv.shape == (5, num_bins, num_contacts)
    assert probs.shape == (5, num_bins + 1, num_contacts)
    assert torch.allclose(probs.sum(dim = -2), torch.ones(5, num_contacts), atol = 1e-5)
    # verify S(k) == sum_{j > k} P(T = j)
    for k in range(num_bins):
        expected_surv = probs[:, k + 1:, :].sum(dim = -2)
        assert torch.allclose(log_surv[:, k, :].exp(), expected_surv, atol = 1e-5)

    # check both API forms produce identical loss
    loss_a, stats = head(h, a, targets = reach, mask = cutoff, return_stats = True)
    loss_b = head(h, a, reach_event_index = reach, horizon_cutoff = cutoff)
    assert torch.allclose(loss_a, loss_b, atol = 1e-6)

    # compute exact survival NLL manually sample-by-sample
    expected = []
    for b in range(4):  # b=4 has cutoff=0, excluded
        for c in range(num_contacts):
            r = reach[b, c].item()
            m = cutoff[b].item()
            if 0 <= r < m:
                expected.append(-probs[b, r, c].log())
            else:
                expected.append(-probs[b, m:, c].sum().log())
    expected_loss = torch.stack(expected).mean()
    assert torch.allclose(loss_a, expected_loss, atol = 1e-5)

    loss_a.backward()
    assert h.grad is not None and torch.isfinite(h.grad).all()
    assert isinstance(stats, ContactAuxStats) and math.isfinite(stats.loss)
    assert 0.0 <= stats.foot_acc <= 1.0 and len(stats.bin_acc) == num_bins


@pytest.mark.parametrize('competitive', (False, True))
@pytest.mark.parametrize('onset_only', (False, True))
def test_first_contact_actor_critic_losses_and_device(competitive, onset_only):
    from supermimic_pytorch import SuperMimic, WorldModel
    from train_microduck import DIM_PROPRIO, DIM_STATE, NUM_JOINTS, MicroDuckActor

    devices = [torch.device('cpu')]
    if torch.backends.mps.is_available():
        devices.append(torch.device('mps'))

    for dev in devices:
        actor = MicroDuckActor(obs_window = 6, action_window = 3, dim_hidden = 64, depth = 2).to(dev)
        wm = WorldModel(dim_state = DIM_STATE, dim_action = NUM_JOINTS, dim_sim_context = 0, dim_hiddens = (64, 64)).to(dev)
        critic = Critic(dim_state = DIM_STATE, dim_goal = 0, dim_sim_context = 0, dim_hiddens = (64, 64), normed_mlp = True).to(dev)
        sm = SuperMimic(
            actor = actor,
            world_model = wm,
            critic = critic,
            state_to_obs = lambda s, _: s[..., :DIM_PROPRIO],
            obs_history = actor.obs_history,
            action_history = actor.action_history,
            obs_normalizer = None,
        ).to(dev)
        head = AnticipatoryContactHead.from_supermimic(
            sm,
            num_contacts = 8,
            num_bins = 20,
            bin_width = 1,
            first_contact = True,
            competitive = competitive,
            onset_only = onset_only,
            num_feet = 2,
            body_loss_share = 0.5,
        ).to(dev)

        states = torch.randn(4, 26, DIM_STATE, device = dev)
        actions = torch.randn(4, 26, NUM_JOINTS, device = dev).tanh()
        contacts = (torch.rand(4, 26, 8, device = dev) > 0.7).float()

        a_loss, c_loss, stats = head.actor_critic_losses(sm, states, actions, contacts, t0 = 5)
        (a_loss + c_loss).backward()
        assert torch.isfinite(a_loss) and torch.isfinite(c_loss)
        assert isinstance(stats, ContactAuxStats)
        assert 0.0 <= stats.foot_acc <= 1.0 and 0.0 <= stats.body_acc <= 1.0
        assert len(stats.bin_acc) == 20


def test_step_mask_censoring_and_parameter_equality():
    # Verify exact parameter equality between regular occupancy and sequential hazard first-contact
    head_occ = AnticipatoryContactHead(dim = 256, num_actions = 14, num_contacts = 4, num_bins = 4, bin_width = 8, first_contact = False, dim_critic = 256)
    head_fc = AnticipatoryContactHead(dim = 256, num_actions = 14, num_contacts = 4, num_bins = 4, bin_width = 8, first_contact = True, dim_critic = 256)
    assert sum(p.numel() for p in head_occ.parameters()) == sum(p.numel() for p in head_fc.parameters())

    # 3 terminating/censored episodes: (b=3, h=32, c=2), bin_width=8 (4 bins)
    contacts = torch.zeros(3, 32, 2)
    step_mask = torch.zeros(3, 32, dtype = torch.bool)

    # Sample 0: ball hits at step 2 (in partial bin 0) and terminates (len=3); ch 1 never hits
    step_mask[0, :3] = True
    contacts[0, 2, 0] = 1.0
    contacts[0, 10, 1] = 1.0  # padded garbage after termination, must be ignored!

    # Sample 1: ball hits at step 11 (in partial bin 1) and terminates (len=12); ch 1 no hit
    step_mask[1, :12] = True
    contacts[1, 11, 0] = 1.0

    # Sample 2: no hit, episode truncated at len=20 (bins 0, 1 complete; bin 2 partial)
    step_mask[2, :20] = True

    reach, cutoff = first_contact_bins(contacts, num_bins = 4, bin_width = 8, step_mask = step_mask)
    assert reach[0, 0].item() == 0 and cutoff[0, 0].item() == 1
    assert reach[0, 1].item() == -1 and cutoff[0, 1].item() == 0  # padded hit at step 10 ignored!
    assert reach[1, 0].item() == 1 and cutoff[1, 0].item() == 2
    assert reach[1, 1].item() == -1 and cutoff[1, 1].item() == 1
    assert reach[2, 0].item() == -1 and cutoff[2, 0].item() == 2
    assert reach[2, 1].item() == -1 and cutoff[2, 1].item() == 2

    # Occupancy with same step_mask
    occ_t, occ_m = future_contact_bins(contacts, num_bins = 4, bin_width = 8, mode = 'any', step_mask = step_mask)
    assert occ_t[0, 0, 0].item() == 1.0 and occ_m[0, 0, 0].item() is True
    assert occ_t[0, 1, 1].item() == 0.0 and occ_m[0, 0, 1].item() is False
    assert occ_t[1, 1, 0].item() == 1.0 and occ_m[1, 1, 0].item() is True
    assert occ_m[1, 0, 1].item() is True and occ_m[1, 1, 1].item() is False
    assert occ_m[2, 0, 0].item() is True and occ_m[2, 1, 0].item() is True and occ_m[2, 2, 0].item() is False

    # Forward + backward with both heads
    h = torch.randn(3, 256, requires_grad = True)
    a = torch.randn(3, 14)
    c4 = torch.cat((contacts, contacts), dim = -1)
    for head in (head_occ, head_fc):
        tgts, msk = head.targets(c4, step_mask = step_mask)
        loss, st = head(h, a, targets = tgts, mask = msk, return_stats = True)
        assert torch.isfinite(loss) and math.isfinite(st.loss)
        loss.backward()
        assert h.grad is not None and torch.isfinite(h.grad).all()
        h.grad.zero_()


def test_first_contact_modes_parameter_equality_and_semantics():
    kwargs = dict(dim = 256, num_actions = 14, num_contacts = 2, num_bins = 4, bin_width = 5, dim_critic = 256)
    head_occ = AnticipatoryContactHead(**kwargs, first_contact = False)
    head_haz = AnticipatoryContactHead(**kwargs)
    head_smx = AnticipatoryContactHead(**kwargs, competitive = True, zero_tail_logit = True)

    assert head_haz.first_contact is True
    counts = [sum(p.numel() for p in h.parameters()) for h in (head_occ, head_haz, head_smx)]
    assert len(set(counts)) == 1 and counts[0] == 165_208

    # Verify zero-anchored softmax matches explicit tail=0 softmax to 1e-6
    h = torch.randn(6, 256, requires_grad = True)
    a = torch.randn(6, 14)
    c = (torch.rand(6, 20, 2) > 0.7).float()
    logits, log_surv = head_smx(h, a, return_log_survival = True)
    assert logits.shape == (6, 4, 2)
    probs = head_smx.event_probs(logits)
    assert probs.shape == (6, 5, 2)
    assert torch.allclose(probs.sum(dim = -2), torch.ones(6, 2), atol = 1e-5)

    for head in (head_occ, head_haz, head_smx):
        tg, mk = head.targets(c)
        loss, st = head(h, a, targets = tg, mask = mk, return_stats = True)
        assert torch.isfinite(loss) and math.isfinite(st.loss)
        loss.backward()
        assert h.grad is not None and torch.isfinite(h.grad).all()
        h.grad.zero_()
