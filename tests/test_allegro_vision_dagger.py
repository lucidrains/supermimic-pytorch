import pytest
import torch
import torch.nn.functional as F

from supermimic_pytorch import WelfordNormalizer
from x_ppo import DaggerDistiller, mse_loss

from train_allegro_rotate import (
    AllegroCubeEnvs,
    AllegroHandActor,
    AllegroVisionDaggerEnv,
    AllegroVisionDeployPolicy,
    AllegroVisionStudentActor,
    DIM_OBS,
    DIM_PRIV,
    DIM_PROPRIO,
    MultiViewHandRenderer,
    NUM_JOINTS,
    SHAPES,
    VISION_NUM_VIEWS,
    build_allegro_cube_model,
    ensure_allegro_mjcf,
    make_vision_augment_fn,
)


def test_allegro_vision_student_shapes_grads_and_no_priv_guard():
    torch.manual_seed(0)

    student = AllegroVisionStudentActor(
        obs_window = 3,
        action_window = 2,
        vis_window = 3,
        img_size = 32,
        vision_dim = 16,
        vision_depth = 1,
        vision_dim_proj = 8,
        vision_dim_out = 32,
        vision_downsample_factor = 4,
        dim_hidden = 64,
        depth = 2,
    )

    state = dict(
        proprio = torch.randn(4, 3, DIM_PROPRIO),
        past_act = torch.randn(4, 2, NUM_JOINTS),
        vision = torch.randint(0, 256, (4, 3, VISION_NUM_VIEWS, 3, 32, 32), dtype = torch.uint8),
    )

    action = student(state)
    aux_priv = student.predict_aux(state)

    assert action.shape == (4, NUM_JOINTS)
    assert (action.abs() <= 1.0).all()
    assert aux_priv.shape == (4, DIM_PRIV)

    (action.pow(2).mean() + aux_priv.pow(2).mean()).backward()
    for name, p in student.vision_encoder.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, f'missing grad on {name}'

    # Privileged 59-d state must be rejected if accidentally passed as proprio
    with pytest.raises(AssertionError):
        student(dict(proprio = torch.randn(4, 3, DIM_OBS), past_act = state['past_act'], vision = state['vision']))


def test_allegro_3cam_dagger_distill_end_to_end():
    torch.manual_seed(0)
    dev = torch.device('cpu')

    mj_model, obj_target_pos = build_allegro_cube_model(ensure_allegro_mjcf())
    envs = AllegroCubeEnvs(mj_model, obj_target_pos, num_envs = 2, horizon = 20, seed = 0)
    mv_renderer = MultiViewHandRenderer(mj_model, obj_target_pos, img_size = 32)

    try:
        teacher = AllegroHandActor(obs_window = 3, action_window = 2, dim_hidden = 64, depth = 2).to(dev).eval()
        teacher_norm = WelfordNormalizer(DIM_OBS).to(dev)
        teacher_norm.update(torch.as_tensor(envs.states, device = dev))
        teacher_norm.freeze()

        student = AllegroVisionStudentActor(
            obs_window = 3,
            action_window = 2,
            vis_window = 3,
            img_size = 32,
            vision_dim = 16,
            vision_depth = 1,
            vision_dim_proj = 8,
            vision_dim_out = 32,
            vision_downsample_factor = 4,
            dim_hidden = 64,
            depth = 2,
        ).to(dev)
        student.init_proprio_norm_from_teacher(teacher_norm)

        dagger_env = AllegroVisionDaggerEnv(envs, mv_renderer, teacher_norm, obs_window = 3, action_window = 2, device = dev)
        optimizer = torch.optim.AdamW(student.parameters(), lr = 1e-3)

        distiller = DaggerDistiller(
            student,
            teacher,
            env = dagger_env,
            optimizer = optimizer,
            student_state_fn = lambda obs, info, step: dict(proprio = obs['proprio'], past_act = obs['past_act'], vision = obs['vision']),
            teacher_obs_fn = lambda obs, info, step: obs['teacher_feat'],
            aux_obs_fn = lambda obs, info, step: obs['priv'],
            aux_layer = 'aux_feat',
            aux_loss_fn = lambda feat, target: F.smooth_l1_loss(student.aux_priv_head(feat), target, reduction = 'none').mean(dim = -1),
            aux_loss_weight = 0.5,
            student_layer = 'net.layers.1',
            teacher_layer = 'net.layers.1',
            rep_align_weight = 0.25,
            loss_fn = mse_loss,
            buffer_size = 32,
            buffer_device = 'cpu',
            history_windows = dict(proprio = 3, vision = 3),
            augment_fn = make_vision_augment_fn(),
            batch_size = 4,
            epochs = 1,
            device = dev,
        )

        bc_stats = distiller.pretrain(steps = 4, epochs = 1, return_loss_breakdown = True)
        assert bc_stats['labeled'] == 8 and bc_stats['beta'] == 1.0
        assert torch.isfinite(bc_stats['loss_breakdown'].loss)
        assert torch.isfinite(bc_stats['loss_breakdown'].alignment)
        assert torch.isfinite(bc_stats['loss_breakdown'].aux)

        # uint8 3-camera frames stored at 1x frame memory
        uint8_bufs = [b for b in distiller.state_buffers if b.dtype == torch.uint8]
        assert len(uint8_bufs) == 1 and uint8_bufs[0].shape == (32, VISION_NUM_VIEWS, 3, 32, 32)

        step_stats = distiller.step(collect_steps = 4, epochs = 1, sample = False, beta = 0.5, student_noise = 0.02, return_loss_breakdown = True)
        assert step_stats['labeled'] == 8 and step_stats['beta'] == 0.5
        assert torch.isfinite(step_stats['loss_breakdown'].loss)

        # Deployable policy takes ONLY 32-d proprio + 3-camera RGB (no privileged state)
        deploy = AllegroVisionDeployPolicy(student, batch_size = 2, device = dev)
        vis_np = mv_renderer.render_batch(envs.datas)
        act = deploy(torch.as_tensor(envs.states[:, :DIM_PROPRIO], device = dev), vis_np)
        assert act.shape == (2, NUM_JOINTS) and torch.isfinite(act).all()
    finally:
        envs.close()
        mv_renderer.close()


@pytest.mark.parametrize('shape', SHAPES)
def test_allegro_all_shapes_build_step_and_render(shape):
    mj_model, obj_target_pos = build_allegro_cube_model(ensure_allegro_mjcf(), shape = shape)
    assert obj_target_pos.shape == (3,) and float(obj_target_pos[2]) > 0.03

    envs = AllegroCubeEnvs(mj_model, obj_target_pos, num_envs = 2, horizon = 20, seed = 0, reset_noise_scale = 0.0)
    mv = MultiViewHandRenderer(mj_model, obj_target_pos, img_size = 32)
    try:
        envs.reset_all(clean = True)
        _, next_s, next_c, term, _, _, _ = envs.step(torch.zeros((2, NUM_JOINTS)).numpy(), auto_reset = False)
        assert next_s.shape == (2, DIM_OBS) and not term.any()
        assert torch.isfinite(torch.as_tensor(next_s)).all()
        assert next_c.shape == (2, 5)
        frames = mv.render_batch(envs.datas)
        assert frames.shape == (2, VISION_NUM_VIEWS, 3, 32, 32) and frames.dtype.name == 'uint8'
    finally:
        envs.close()
        mv.close()


def test_allegro_unknown_shape_rejected():
    with pytest.raises(AssertionError, match = 'unknown shape'):
        build_allegro_cube_model(ensure_allegro_mjcf(), shape = 'cylinder')
