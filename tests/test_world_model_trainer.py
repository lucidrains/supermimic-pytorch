import pytest
import torch

from x_mlps_pytorch import MLP

from supermimic_pytorch import (
    LatentWorldModel,
    WorldModel,
    WorldModelEnsemble,
    WorldModelTrainer,
    separate_weight_decayable_params
)


def test_separate_weight_decayable_params():
    wm = WorldModel(
        dim_state = 12,
        dim_action = 4,
        dim_sim_context = 3,
        dim_hiddens = (16, 16),
        normed_mlp = True,
        pred_terminal = True,
        pred_reward = True,
        num_contacts = 2,
        sim_context_dropout = 0.1,
        use_gru = True
    )

    wd_params, no_wd_params = separate_weight_decayable_params(wm.parameters())

    assert len(wd_params) > 0 and len(no_wd_params) > 0
    assert all(p.ndim >= 2 and p.requires_grad for p in wd_params)
    assert all(p.ndim < 2 and p.requires_grad for p in no_wd_params)
    assert len(wd_params) + len(no_wd_params) == sum(1 for p in wm.parameters() if p.requires_grad)

    # verify key 1D params (norm scales, terminal bias, null_sim_context) are excluded from weight decay
    no_wd_ids = {id(p) for p in no_wd_params}
    assert id(wm.to_terminal_pred.bias) in no_wd_ids
    assert id(wm.null_sim_context) in no_wd_ids
    assert id(wm.transition_mlp.layers[0][1].gamma) in no_wd_ids
    assert id(wm.gru.transition.norm.weight) in no_wd_ids


def test_adamw_weight_decay_groups_and_effect():
    torch.manual_seed(0)

    def make_wm():
        torch.manual_seed(0)
        wm = WorldModel(
            dim_state = 8,
            dim_action = 3,
            dim_sim_context = 2,
            dim_hiddens = (32, 32),
            normed_mlp = True,
            pred_terminal = True,
            terminal_init_bias = -4.,
            sim_context_dropout = 0.2
        )
        return wm

    wm_no_wd = make_wm()
    wm_wd = make_wm()

    t_no_wd = WorldModelTrainer(wm_no_wd, lr = 1e-2, weight_decay = 0.)
    t_wd = WorldModelTrainer(wm_wd, lr = 1e-2, weight_decay = 0.5)

    assert isinstance(t_wd.optimizer, torch.optim.AdamW)
    assert len(t_wd.optimizer.param_groups) == 2
    assert t_wd.optimizer.param_groups[0]['weight_decay'] == 0.5
    assert t_wd.optimizer.param_groups[1]['weight_decay'] == 0.

    # with zero-gradient param on 1D bias, verify weight decay shrinks 2D weights significantly
    s = torch.randn(16, 8)
    a = torch.randn(16, 4, 3)
    ns = s[:, None, :] + 0.05 * torch.randn(16, 4, 8)
    ctx = torch.randn(16, 2)

    for _ in range(15):
        t_no_wd(s, a, ns, sim_context = ctx)
        t_wd(s, a, ns, sim_context = ctx)

    trunk_norm_no_wd = sum(p.detach().pow(2).sum() for p in wm_no_wd.transition_mlp.parameters() if p.ndim >= 2).sqrt()
    trunk_norm_wd = sum(p.detach().pow(2).sum() for p in wm_wd.transition_mlp.parameters() if p.ndim >= 2).sqrt()
    assert trunk_norm_wd < trunk_norm_no_wd * 0.95

    # terminal bias had no terminal loss -> no grad, and is in no_wd group -> untouched at -4.0
    assert torch.allclose(wm_wd.to_terminal_pred.bias, torch.tensor([-4.]))


def test_rollout_single_step_dict_and_discrete():
    torch.manual_seed(0)

    # continuous rollout reduces loss on simple linear dynamics
    wm = WorldModel(dim_state = 6, dim_action = 2, dim_sim_context = 0, dim_hiddens = (32, 32), pred_terminal = False)
    trainer = WorldModelTrainer(wm, lr = 3e-3, weight_decay = 1e-2)

    s = torch.randn(32, 6)
    a = torch.randn(32, 4, 2)
    ns = torch.stack([s + 0.1 * (t + 1) for t in range(4)], dim = 1)

    loss_first = trainer(s, a, ns)
    assert torch.is_tensor(loss_first) and loss_first.ndim == 0 and not loss_first.requires_grad

    for _ in range(25):
        loss_last = trainer(s, a, ns)

    assert loss_last < loss_first * 0.5
    assert trainer.steps == 26

    # return_outputs = True
    loss_out, preds, losses = trainer(s, a, ns, return_outputs = True)
    assert torch.isfinite(loss_out) and len(preds) == 4 and len(losses) == 4

    # single-step update
    step_loss = trainer(s, a[:, 0], ns[:, 0])
    assert torch.is_tensor(step_loss) and torch.isfinite(step_loss)

    # structured dict state
    dict_s = dict(pos = torch.randn(8, 4), vel = torch.randn(8, 2))
    dict_ns = dict(pos = torch.randn(8, 3, 4), vel = torch.randn(8, 3, 2))
    dict_loss = trainer(dict_s, torch.randn(8, 3, 2), dict_ns)
    assert torch.isfinite(dict_loss)

    # discrete actions (2D int tensor (b, t))
    wm_disc = WorldModel(dim_state = 6, num_discrete_actions = 4, dim_sim_context = 0, dim_hiddens = (32,), pred_terminal = False)
    t_disc = WorldModelTrainer(wm_disc, lr = 1e-3, weight_decay = 1e-2)
    disc_loss = t_disc(torch.randn(8, 6), torch.randint(0, 4, (8, 5)), torch.randn(8, 5, 6))
    assert torch.isfinite(disc_loss)


def test_cosine_schedule_clamps_after_total_steps():
    wm = WorldModel(dim_state = 4, dim_action = 2, dim_sim_context = 0, dim_hiddens = (16,), pred_terminal = False)
    trainer = WorldModelTrainer(wm, lr = 1e-3, lr_end = 1e-4, total_steps = 5)

    s = torch.randn(4, 4)
    a = torch.randn(4, 3, 2)
    ns = torch.randn(4, 3, 4)

    lrs = [trainer.lr]
    for _ in range(8):
        trainer(s, a, ns)
        lrs.append(trainer.lr)

    assert trainer.steps == 8
    assert lrs[0] == pytest.approx(1e-3)
    # monotonically decays over first 5 steps
    for i in range(5):
        assert lrs[i + 1] <= lrs[i]
    assert lrs[5] == pytest.approx(1e-4, rel = 1e-5)
    # remains clamped at lr_end afterwards (no cosine bounce-back)
    assert lrs[6] == pytest.approx(1e-4, rel = 1e-5)
    assert lrs[7] == pytest.approx(1e-4, rel = 1e-5)
    assert lrs[8] == pytest.approx(1e-4, rel = 1e-5)


def test_latent_world_model_and_ensemble_ema():
    torch.manual_seed(0)

    # frozen autoencoder -> only transition params in optimizer
    lwm_frozen = LatentWorldModel(
        state_encoder = MLP(6, 16, 4),
        state_decoder = MLP(4, 16, 6),
        dim_action = 2,
        dim_sim_context = 0,
        dim_latent = 4,
        dim_hiddens = (16,),
        pred_terminal = False,
        freeze_autoencoder = True
    )
    t_frozen = WorldModelTrainer(lwm_frozen, lr = 1e-3)
    opt_param_ids = {id(p) for p in t_frozen.params}
    for p in lwm_frozen.state_encoder.parameters():
        assert id(p) not in opt_param_ids
    for p in lwm_frozen.target_state_encoder.parameters():
        assert id(p) not in opt_param_ids

    # unfrozen autoencoder -> encoder/decoder in optimizer, target EMA excluded and updated after step
    lwm = LatentWorldModel(
        state_encoder = MLP(6, 16, 4),
        state_decoder = MLP(4, 16, 6),
        dim_action = 2,
        dim_sim_context = 0,
        dim_latent = 4,
        dim_hiddens = (16,),
        pred_terminal = False,
        freeze_autoencoder = False,
        ema_decay = 0.5
    )
    t_lwm = WorldModelTrainer(lwm, lr = 1e-2)
    ema_ids = {id(p) for p in lwm.target_state_encoder.parameters()}
    assert not any(id(p) in ema_ids for p in t_lwm.params)

    ema_before = [p.detach().clone() for p in lwm.target_state_encoder.ema_model.parameters()]
    loss = t_lwm(torch.randn(8, 6), torch.randn(8, 3, 2), torch.randn(8, 3, 6))
    assert torch.isfinite(loss)
    ema_after = [p.detach().clone() for p in lwm.target_state_encoder.ema_model.parameters()]
    assert any(not torch.allclose(a, b) for a, b in zip(ema_before, ema_after, strict = True))

    # WorldModelEnsemble
    ens = WorldModelEnsemble(
        lambda: WorldModel(dim_state = 6, dim_action = 2, dim_sim_context = 0, dim_hiddens = (16,), pred_terminal = False),
        num_members = 2
    )
    t_ens = WorldModelTrainer(ens, lr = 1e-3)
    ens_loss = t_ens(torch.randn(8, 6), torch.randn(8, 3, 2), torch.randn(8, 3, 6))
    assert torch.isfinite(ens_loss)


def test_fit_from_buffer_and_callable():
    StreamReplayBuffer = pytest.importorskip('memmap_replay_buffer').StreamReplayBuffer

    torch.manual_seed(0)
    wm = WorldModel(
        dim_state = 6,
        dim_action = 2,
        dim_sim_context = 0,
        dim_hiddens = (16,),
        pred_terminal = True,
        pred_reward = True,
        num_contacts = 2
    )
    trainer = WorldModelTrainer(wm, lr = 1e-3, lr_end = 1e-4, total_steps = 10)

    buf = StreamReplayBuffer(
        num_streams = 2,
        capacity = 64,
        fields = dict(
            state = ('float', 6),
            action = ('float', 2),
            next_state = ('float', 6),
            terminal = 'float',
            reward = 'float',
            contacts = ('float', 2)
        )
    )
    for _ in range(12):
        for i in range(2):
            buf.store_step(
                i,
                state = torch.randn(6),
                action = torch.randn(2),
                next_state = torch.randn(6),
                terminal = 0.,
                reward = 1.,
                contacts = torch.randint(0, 2, (2,)).float()
            )

    assert trainer.fit(buf, 0, batch_size = 4, horizon = 4) == 0.
    assert trainer.steps == 0

    loss_buf = trainer.fit(
        buf, 3,
        batch_size = 4,
        horizon = 4,
        fields = ('state', 'action', 'next_state', 'terminal', 'reward', 'contacts'),
        reward_scale = 2.0
    )
    assert isinstance(loss_buf, float) and torch.isfinite(torch.tensor(loss_buf))
    assert trainer.steps == 3

    # callable sampler returning dict
    loss_fn_dict = trainer.fit(
        lambda: dict(
            state = torch.randn(4, 6),
            actions = torch.randn(4, 3, 2),
            next_states = torch.randn(4, 3, 6),
            next_terminals = torch.zeros(4, 3),
            next_rewards = torch.ones(4, 3),
            next_contacts = torch.zeros(4, 3, 2)
        ),
        2
    )
    assert isinstance(loss_fn_dict, float) and trainer.steps == 5

    # callable sampler returning tuple
    loss_fn_tuple = trainer.fit(
        lambda: (torch.randn(4, 6), torch.randn(4, 3, 2), torch.randn(4, 3, 6)),
        2
    )
    assert isinstance(loss_fn_tuple, float) and trainer.steps == 7


def test_gru_warmup_and_accelerator():
    Accelerator = pytest.importorskip('accelerate').Accelerator

    wm = WorldModel(
        dim_state = 6,
        dim_action = 2,
        dim_sim_context = 0,
        dim_hiddens = (16,),
        pred_terminal = False,
        use_gru = True
    )
    acc = Accelerator(cpu = True)
    trainer = WorldModelTrainer(wm, lr = 1e-3, lr_end = 1e-4, total_steps = 4, accelerator = acc)

    loss, preds, losses, hidden = trainer(
        torch.randn(4, 6),
        torch.randn(4, 3, 2),
        torch.randn(4, 3, 6),
        past_states = torch.randn(4, 2, 6),
        past_actions = torch.randn(4, 2, 2),
        past_mask = torch.ones(4, 2, dtype = torch.bool),
        return_hidden = True,
        return_outputs = True
    )
    assert torch.isfinite(loss)
    assert len(preds) == 3 and len(losses) == 3
    assert hidden.shape == (4, 16)
    assert trainer.steps == 1
    assert trainer.lr < 1e-3


def test_grad_clipping():
    def make_wm():
        torch.manual_seed(0)
        return WorldModel(dim_state = 4, dim_action = 2, dim_sim_context = 0, dim_hiddens = (16,), pred_terminal = False)

    s = torch.randn(4, 4)
    a = torch.randn(4, 3, 2)
    ns = torch.randn(4, 3, 4) * 100.

    wm_clipped = make_wm()
    t_clipped = WorldModelTrainer(wm_clipped, lr = 1e-3, max_grad_norm = 1.)
    t_clipped(s, a, ns)
    clipped_norm = torch.stack([p.grad.norm() for p in wm_clipped.parameters() if p.grad is not None]).norm()
    assert clipped_norm <= 1. + 1e-4

    wm_unclipped = make_wm()
    t_unclipped = WorldModelTrainer(wm_unclipped, lr = 1e-3, max_grad_norm = None)
    t_unclipped(s, a, ns)
    unclipped_norm = torch.stack([p.grad.norm() for p in wm_unclipped.parameters() if p.grad is not None]).norm()
    assert unclipped_norm > 1.

