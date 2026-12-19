from __future__ import annotations

from einops import rearrange, reduce
import pytest
import torch

from supermimic_pytorch import (
    AnticipatoryContactHead,
    CommanderSpec,
    Critic,
    SkillActor,
    SkillBank,
    SkillCommander,
    SkillMacroWorldModel,
    SkillSpec,
    SuperMimic,
    WorldModel,
    ensure_base_init,
    list_skills,
    load_commander,
    merge_skills,
    save_commander,
    save_skill
)

def make_spec(
    name: str = 'gait',
    *,
    sensor_type: str = 'none',
    dim_sensor: int = 0,
    gru_dim: int = 0,
    entry_upright_min: float = 0.8,
    cmd_mask: tuple[float, ...] = ()
) -> SkillSpec:
    return SkillSpec(
        name = name,
        robot = 'microduck',
        dim_proprio = 34,
        dim_action = 14,
        dim_cmd = 4,
        obs_window = 6,
        action_window = 3,
        dim_hidden = 64,
        depth = 2,
        gru_dim = gru_dim,
        sensor_type = sensor_type,
        dim_sensor = dim_sensor,
        proprio_scale = (1.,) * 3 + (5.,) * 3 + (1.,) * 14 + (10.,) * 14,
        cmd_mask = cmd_mask,
        contact_bodies = ('left_foot', 'right_foot'),
        entry_upright_min = entry_upright_min,
        sensor_cfg = dict(dim_embed = 32) if dim_sensor > 0 else {}
    )

def dummy_enc(spec: SkillSpec | CommanderSpec):
    if spec.dim_sensor <= 0:
        return None
    dim_embed = int(spec.sensor_cfg.get('dim_embed', 32))
    return torch.nn.Sequential(
        torch.nn.Flatten(-2),
        torch.nn.Linear(spec.obs_window * spec.dim_sensor, dim_embed)
    )

def test_shared_trunk_and_zero_init_sensor_port():
    spec_p = make_spec('gait')
    spec_v = make_spec('dodge', sensor_type = 'dummy', dim_sensor = 24)
    assert spec_p.trunk_signature() == spec_v.trunk_signature()

    actor_p = SkillActor(spec_p)
    actor_v = SkillActor(spec_v, sensor_encoder = dummy_enc(spec_v), dim_sensor_embed = 32)
    actor_v.load_trunk_state_dict(actor_p.trunk_state_dict())

    prop = torch.randn(4, 6, 34)
    cmd = torch.randn(4, 6, 4)
    sens = torch.randn(4, 6, 24)
    act = torch.randn(4, 3, 14)

    x_p = torch.cat((
        rearrange(torch.cat((prop, cmd), dim = -1), 'b w d -> b (w d)'),
        rearrange(act, 'b w d -> b (w d)')
    ), dim = -1)
    x_v = torch.cat((
        rearrange(torch.cat((prop, cmd, sens), dim = -1), 'b w d -> b (w d)'),
        rearrange(act, 'b w d -> b (w d)')
    ), dim = -1)

    with torch.no_grad():
        assert torch.allclose(actor_p(x_p), actor_v(x_v), atol = 1e-6)
        assert torch.allclose(actor_p.latent(x_p), actor_v.latent(x_v), atol = 1e-6)

def test_skill_actor_supermimic_and_contact_aux():
    actor = SkillActor(make_spec('gait'))
    wm = WorldModel(dim_state = 51, dim_action = 14, dim_sim_context = 0, dim_hiddens = (64, 64), num_contacts = 2)
    critic = Critic(dim_state = 51, dim_goal = 0, dim_sim_context = 0, dim_hiddens = (64, 64), state_normalizer = wm.state_normalizer)
    sm = SuperMimic(
        actor = actor,
        world_model = wm,
        critic = critic,
        state_to_obs = lambda s, _ = None: torch.cat((s[..., :34], s[..., 47:51]), dim = -1),
        obs_history = actor.obs_history,
        action_history = actor.action_history,
        obs_normalizer = False
    )
    head = AnticipatoryContactHead.from_supermimic(sm, num_contacts = 2, num_bins = 4, bin_width = 5)

    T = 6 + head.horizon + 1
    states = torch.randn(4, T, 51)
    actions = torch.randn(4, T, 14).clamp(-1., 1.)
    contacts = (torch.rand(4, T, 2) > 0.5).float()

    a_loss, c_loss, _ = head.actor_critic_losses(sm, states, actions, contacts, t0 = 6)
    assert torch.isfinite(a_loss) and torch.isfinite(c_loss)
    (a_loss + c_loss).backward()
    assert any(p.grad is not None and p.grad.norm() > 0 for p in actor.parameters())

def test_save_load_list_and_merge_methods(tmp_path):
    specs = [
        make_spec('gait'),
        make_spec('standup', entry_upright_min = 0.),
        make_spec('dodge', sensor_type = 'dummy', dim_sensor = 24)
    ]
    base_trunk, base_hash = ensure_base_init(specs[0], tmp_path, seed = 7)
    assert ensure_base_init(specs[2], tmp_path, seed = 7)[1] == base_hash

    for sp in specs:
        actor = SkillActor(sp, sensor_encoder = dummy_enc(sp), dim_sensor_embed = 32)
        actor.load_trunk_state_dict(base_trunk)
        with torch.no_grad():
            for p in actor.net.parameters():
                p.add_(0.05 * torch.randn_like(p))
        save_skill(tmp_path / sp.name, actor, base_init_hash = base_hash, metrics = dict(score = 1.))

    assert list_skills(tmp_path) == ['dodge', 'gait', 'standup']

    for method in ('linear', 'slerp', 'task_arithmetic', 'ties', 'dare_ties'):
        dirs = [tmp_path / 'gait', tmp_path / 'standup'] if method == 'slerp' else [tmp_path / 'gait', tmp_path / 'standup', tmp_path / 'dodge']
        merged, out = merge_skills(
            dirs,
            tmp_path / f'merged_{method}',
            method = method,
            skills_root = tmp_path,
            dare_drop = 0.2 if method == 'dare_ties' else 0.
        )
        assert (out / 'manifest.json').exists() and (out / 'policy.pt').exists()
        y = merged(torch.randn(2, merged.obs_window * merged.dim_obs_step + merged.dim_act_flat))
        assert y.shape == (2, 14) and torch.isfinite(y).all()

def test_skill_bank_crossfade_cmd_mask_and_blending(tmp_path):
    specs = [
        make_spec('gait', entry_upright_min = 0.8, cmd_mask = (1., 1., 1., 0.)),
        make_spec('standup', entry_upright_min = 0., cmd_mask = (0., 0., 0., 0.)),
        make_spec('dodge', sensor_type = 'dummy', dim_sensor = 24, entry_upright_min = 0.8, cmd_mask = (0., 0., 0., 0.))
    ]
    for sp in specs:
        save_skill(tmp_path / sp.name, SkillActor(sp, sensor_encoder = dummy_enc(sp), dim_sensor_embed = 32))

    bank = SkillBank.from_folder(
        tmp_path,
        ['gait', 'standup', 'dodge'],
        batch_size = 3,
        sensor_encoder_factory = dummy_enc,
        crossfade_steps = 4,
        recovery_crossfade_steps = 10
    )
    p = torch.randn(3, 34)
    c = torch.randn(3, 4)
    s = dict(dummy = torch.randn(3, 24))

    bank.step(p, cmd = c, sensors = s, skill_ids = torch.tensor([1, 0, 0]))
    bank.step(p, cmd = c, sensors = s, skill_ids = torch.tensor([0, 2, 0]))
    assert tuple(bank.fade_counter.tolist()) == (9, 3, 0)
    assert bank.feedback().shape == (3, 7)

    # cmd_mask zeros command inputs for autonomous skills
    bank.reset()
    a_nz = bank.step(torch.zeros(3, 34), cmd = torch.ones(3, 4), sensors = s, skill_ids = torch.tensor([1, 1, 1]))
    bank.reset()
    a_z = bank.step(torch.zeros(3, 34), cmd = torch.zeros(3, 4), sensors = s, skill_ids = torch.tensor([1, 1, 1]))
    assert torch.allclose(a_nz, a_z, atol = 1e-6)

    # soft blending + gated residual
    w = torch.tensor([[0.6, 0.1, 0.3], [0.1, 0.8, 0.1], [0.2, 0.2, 0.6]])
    a_blend = bank.step(
        p, cmd = c, sensors = s,
        skill_weights = w,
        residual = torch.full((3, 14), 0.1),
        residual_gate = torch.tensor([0.5, 0., 1.])
    )
    assert a_blend.shape == (3, 14) and torch.isfinite(a_blend).all() and (a_blend.abs() <= 1. + 1e-6).all()

@pytest.mark.parametrize('num_skills', [3, 5])
@pytest.mark.parametrize('routing', ['discrete', 'soft'])
def test_commander_macro_world_model_bptt_and_io(tmp_path, num_skills: int, routing: str):
    names = tuple(f'skill_{i}' for i in range(num_skills))
    spec = CommanderSpec(
        name = 'cmd',
        robot = 'microduck',
        skill_names = names,
        dim_proprio = 34,
        dim_action = 14,
        obs_window = 4,
        action_window = 2,
        routing = routing,
        dim_hidden = 64,
        depth = 2,
        sensor_type = 'dummy',
        dim_sensor = 16,
        proprio_scale = (1.,) * 34,
        sensor_cfg = dict(dim_embed = 32)
    )
    commander = SkillCommander(spec, sensor_encoder = dummy_enc(spec), dim_sensor_embed = 32)
    dim_state = 47 + spec.dim_feedback + spec.dim_goal + 6
    macro_wm = SkillMacroWorldModel(
        dim_state = dim_state,
        dim_action = spec.dim_macro_action,
        dim_sim_context = 0,
        dim_hiddens = (64, 64),
        num_skills = num_skills,
        routing = routing
    )
    torch.nn.init.normal_(macro_wm.to_state_pred.weight, std = 0.05)
    critic = Critic(dim_state = dim_state, dim_goal = 0, dim_sim_context = 0, dim_hiddens = (64, 64), state_normalizer = macro_wm.state_normalizer)

    def state_to_obs(s, _ = None):
        return torch.cat((
            s[..., :34],
            s[..., 47 : 47 + spec.dim_feedback + spec.dim_goal],
            torch.zeros((*s.shape[:-1], 16))
        ), dim = -1)

    def reward_fn(ns, *_, **__):
        return -reduce(ns[..., :3].square(), '... d -> ...', 'mean')

    sm = SuperMimic(
        actor = commander,
        world_model = macro_wm,
        critic = critic,
        state_to_obs = state_to_obs,
        obs_history = commander.obs_history,
        action_history = commander.action_history,
        obs_normalizer = False,
        reward_fn = reward_fn
    )
    rollout = sm(torch.randn(4, dim_state), num_rollout_timesteps = 5)
    loss = sm.actor_loss(rollout.rewards, final_state = rollout.states[:, -1])
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and p.grad.norm() > 0 for p in commander.parameters())

    save_commander(tmp_path / 'cmd', commander, world_model = macro_wm, metrics = dict(score = 0.9))
    loaded, loaded_spec, _ = load_commander(tmp_path / 'cmd', sensor_encoder_factory = dummy_enc)
    assert loaded_spec.skill_names == names
    x = torch.randn(2, commander.obs_window * commander.dim_obs_step + commander.dim_act_flat)
    with torch.no_grad():
        assert torch.allclose(commander.eval()(x), loaded(x), atol = 1e-6)

def test_microduck_skills_and_gauntlet_smoke(tmp_path):
    from train_microduck_skill import (
        COMMANDERS,
        SPIDER_DIM,
        SPIDER_H,
        SPIDER_W,
        TASKS,
        MicroDuckEnvs,
        SpiderEyesEncoder,
        extract_spider_cues,
        make_sensor_encoder
    )

    enc = SpiderEyesEncoder()
    pano = torch.rand(2, 6, SPIDER_DIM, requires_grad = True)
    enc(pano).sum().backward()
    assert pano.grad is not None and pano.grad.norm() > 0

    img = torch.full((1, 3, SPIDER_H, SPIDER_W), 0.2)
    rear_c = (SPIDER_W // 2) + 5
    img[0, :, 4:6, rear_c - 1 : rear_c + 1] = rearrange(torch.tensor([1., 0.28, 0.03]), 'c -> c 1 1')
    cues = extract_spider_cues(rearrange(img, 'b c h w -> b (c h w)'))
    assert float(cues[0, 0]) > 0.90 and float(cues[0, 2]) < -0.90

    sigs = []
    for name, cls in TASKS.items():
        sp = cls().skill_spec()
        sigs.append(sp.trunk_signature())
        actor = SkillActor(sp, sensor_encoder = make_sensor_encoder(sp), dim_sensor_embed = int(sp.sensor_cfg.get('dim_embed', 128)))
        save_skill(tmp_path / name, actor)
    assert len(set(sigs)) == 1

    ctask = COMMANDERS['gauntlet']()
    ctask.horizon = 6
    bank = SkillBank.from_folder(tmp_path, ['gait', 'standup', 'dodge'], batch_size = 2, sensor_encoder_factory = make_sensor_encoder)
    cspec = ctask.commander_spec(bank, {})
    cmdr = SkillCommander(cspec, sensor_encoder = make_sensor_encoder(cspec), dim_sensor_embed = int(cspec.sensor_cfg.get('dim_embed', 128)))
    envs = MicroDuckEnvs(ctask.compile_model(), ctask, bank = bank, num_envs = 2, seed = 0)
    rew_fn = ctask.make_reward(num_skills = bank.num_skills)

    for _ in range(3):
        a = torch.randn(2, cmdr.dim_action).clamp(-1., 1.)
        ns, sens, _, _, _, _ = envs.step(a, commander = cmdr)
        assert ns.shape == (2, envs.dim_state) and sens.shape == (2, cspec.dim_sensor)
        assert torch.isfinite(rew_fn(torch.from_numpy(ns)[:, None, :], actions = a[:, None, :])).all()

def test_external_task_plugin_and_four_skill_bank(tmp_path):
    from train_microduck_skill import TASKS, MicroDuckEnvs, make_sensor_encoder, resolve_task

    plugin = tmp_path / 'custom_skill.py'
    plugin.write_text(
        'import numpy as np\n'
        'from train_microduck_skill import Task, fall_prob, reset_standing\n'
        'class BowTask(Task):\n'
        '    name = "bow"\n'
        '    horizon = 10\n'
        '    cmd_mask = (0., 0., 0., 0.)\n'
        '    def reset_env(self, model, d, rng, *, env_idx = 0, eval_mode = False):\n'
        '        reset_standing(model, d, rng, eval_mode = eval_mode)\n'
        '        return np.zeros(4, dtype = np.float32)\n'
        '    def reward(self, c, s, **_):\n'
        '        return c.upright\n'
        '    def terminate(self, s, references = None):\n'
        '        return fall_prob(s)\n'
    )

    bow = resolve_task(f'{plugin}:BowTask', TASKS)
    spin = resolve_task('spin', TASKS)
    assert bow.skill_spec().trunk_signature() == spin.skill_spec().trunk_signature()

    envs = MicroDuckEnvs(bow.compile_model(), bow, num_envs = 2, seed = 0)
    ns, _, _, _, _, _ = envs.step(torch.zeros(2, 14).numpy())
    assert ns.shape == (2, envs.dim_state)
    assert torch.isfinite(bow.make_reward()(torch.from_numpy(ns)[:, None, :])).all()

    for t in (resolve_task('gait', TASKS), resolve_task('standup', TASKS), resolve_task('dodge', TASKS), spin, bow):
        sp = t.skill_spec()
        actor = SkillActor(sp, sensor_encoder = make_sensor_encoder(sp), dim_sensor_embed = int(sp.sensor_cfg.get('dim_embed', 128)))
        save_skill(tmp_path / sp.name, actor)

    bank = SkillBank.from_folder(tmp_path, ['gait', 'standup', 'dodge', 'spin', 'bow'], batch_size = 2, sensor_encoder_factory = make_sensor_encoder)
    assert bank.num_skills == 5
    out = bank.step(torch.zeros(2, 34), skill_ids = torch.tensor([3, 4]))
    assert out.shape == (2, 14) and torch.isfinite(out).all()

def test_recurrent_skill_actor_seq_matches_step_and_io(tmp_path):
    from supermimic_pytorch import load_skill

    spec = make_spec('look_rec', sensor_type = 'dummy', dim_sensor = 24, gru_dim = 32)
    actor = SkillActor(spec, sensor_encoder = dummy_enc(spec), dim_sensor_embed = 32).eval()
    assert actor.is_recurrent

    batch, seq_len = 3, 12
    dim_feat = actor.obs_window * actor.dim_obs_step + actor.dim_act_flat
    inputs = torch.randn(batch, seq_len, dim_feat)
    resets = torch.zeros(batch, seq_len, dtype = torch.bool)
    resets[0, 4] = True
    resets[2, 7] = True

    with torch.no_grad():
        seq_out, seq_hidden = actor.forward_seq(inputs, actor.init_hidden(batch), resets)
        hidden = actor.init_hidden(batch)
        step_outs = []

        for t in range(seq_len):
            if resets[:, t].any():
                hidden[:, resets[:, t]] = 0.
            out_t, hidden = actor.step_hidden(inputs[:, t], hidden)
            step_outs.append(out_t)

        step_out = torch.stack(step_outs, dim = 1)

    assert torch.allclose(seq_out, step_out, atol = 1e-5)
    assert torch.allclose(seq_hidden, hidden, atol = 1e-5)

    save_skill(tmp_path / 'look_rec', actor)
    loaded, loaded_spec, _ = load_skill(tmp_path / 'look_rec', sensor_encoder_factory = dummy_enc)
    assert loaded_spec.gru_dim == 32 and loaded.is_recurrent

    with torch.no_grad():
        loaded_out, _ = loaded.forward_seq(inputs, loaded.init_hidden(batch), resets.float())
        assert torch.allclose(seq_out, loaded_out, atol = 1e-6)

    save_skill(tmp_path / 'gait_plain', SkillActor(make_spec('gait_plain')))
    bank = SkillBank.from_folder(tmp_path, ['look_rec', 'gait_plain'], batch_size = 2, sensor_encoder_factory = dummy_enc)
    bank_act = bank.step(
        torch.randn(2, 34),
        sensors = dict(dummy = torch.randn(2, 24)),
        skill_ids = torch.zeros(2, dtype = torch.long)
    )
    assert bank_act.shape == (2, 14) and torch.isfinite(bank_act).all() and bank.hiddens[0].abs().sum() > 0.

    # soft routing zeros hidden state for inactive batch slots

    bank.step(
        torch.randn(2, 34),
        sensors = dict(dummy = torch.randn(2, 24)),
        skill_weights = torch.tensor([[1., 0.], [0., 1.]])
    )
    assert bank.hiddens[0][:, 0].abs().sum() > 0. and bank.hiddens[0][:, 1].abs().sum() == 0.

    bank.reset()
    assert bank.hiddens[0].abs().sum() == 0.

def test_backwalk_skill_and_bidirectional_gait(tmp_path):
    from train_microduck import MicroDuckReward
    from train_microduck_skill import (
        DIM_CORE_STATE,
        TASKS,
        MicroDuckEnvs,
        make_sensor_encoder,
        resolve_task
    )

    assert 'backwalk' in TASKS

    backwalk = resolve_task('backwalk', TASKS)
    gait_fwd = resolve_task('gait', TASKS)
    gait_bidir = resolve_task('gait', TASKS, bidirectional = True)

    assert backwalk.skill_spec().trunk_signature() == gait_fwd.skill_spec().trunk_signature()

    def make_standing_state(vx: float, cmd_x: float) -> torch.Tensor:
        state = torch.zeros(1, 8, DIM_CORE_STATE + 4)
        state[..., 2] = -1.
        state[..., 34] = vx
        state[..., 37] = 0.115
        state[..., 40:42] = 1.
        state[..., 46] = 0.23
        state[..., DIM_CORE_STATE] = cmd_x
        return state

    # backwalk reward prefers negative vx with negative dR/dvx at vx = 0

    bw_rew = backwalk.make_reward()
    r_back = bw_rew(make_standing_state(-0.15, -0.85)).mean()
    r_zero = bw_rew(make_standing_state(0., -0.85)).mean()
    r_fwd = bw_rew(make_standing_state(0.15, -0.85)).mean()
    assert r_back > r_zero > r_fwd

    grad_state = make_standing_state(0., -0.85).requires_grad_(True)
    bw_rew(grad_state).mean().backward()
    assert float(grad_state.grad[..., 34].mean()) < 0.

    # bidirectional gait tracks both signs symmetrically with zero bias at cmd_x = 0

    gait_rew = gait_bidir.make_reward()
    assert gait_rew(make_standing_state(0.15, 0.85)).mean() > gait_rew(make_standing_state(-0.15, 0.85)).mean()
    assert gait_rew(make_standing_state(-0.15, -0.85)).mean() > gait_rew(make_standing_state(0.15, -0.85)).mean()
    assert torch.allclose(
        gait_rew(make_standing_state(0.05, 0.)),
        gait_rew(make_standing_state(-0.05, 0.)),
        atol = 1e-6
    )

    # standalone MicroDuckReward supports negative cmd_x

    base_state = torch.zeros(1, 8, 46)
    base_state[..., 2] = -1.
    base_state[..., 37] = 0.115
    base_state[..., 40:42] = 1.

    neg_state = base_state.clone()
    neg_state[..., 34] = -0.15

    pos_state = base_state.clone()
    pos_state[..., 34] = 0.15

    md_back = MicroDuckReward(command = (-0.15, 0.))
    assert md_back(neg_state).mean() > md_back(base_state).mean() > md_back(pos_state).mean()

    # smoke step & eval metrics in MuJoCo

    for task in (backwalk, gait_bidir):
        envs = MicroDuckEnvs(task.compile_model(), task, num_envs = 4, seed = 0, eval_mode = True)
        for _ in range(4):
            ns, _, _, _, _, _ = envs.step(torch.zeros(4, 14).numpy(), auto_reset = False)
            assert ns.shape == (4, envs.dim_state)
            assert torch.isfinite(task.make_reward()(torch.from_numpy(ns)[:, None, :])).all()

    assert gait_bidir.is_discontinuity(gait_bidir.BIDIR_FLIP_STEP - 1)
    assert not gait_bidir.is_discontinuity(gait_bidir.BIDIR_FLIP_STEP)

    # backwalk plugs into SkillBank alongside gait

    for task in (gait_fwd, backwalk):
        sp = task.skill_spec()
        save_skill(tmp_path / sp.name, SkillActor(sp, sensor_encoder = make_sensor_encoder(sp)))

    bank = SkillBank.from_folder(
        tmp_path,
        ['gait', 'backwalk'],
        batch_size = 2,
        sensor_encoder_factory = make_sensor_encoder
    )
    cmd = torch.tensor([[0.85, 0., 0., 0.], [-0.85, 0., 0., 0.]])
    out = bank.step(torch.zeros(2, 34), cmd = cmd, skill_ids = torch.tensor([0, 1]))
    assert out.shape == (2, 14) and torch.isfinite(out).all()
