from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from train_ruka_hand import palm_basis
from train_video_ruka import (
    MultiClipRukaEnvs,
    RetargetedClip,
    gather_clip_seq,
    gaussian_smooth_temporal,
    interpolate_missing_frames,
    resolve_video_paths,
)
from wilor_hand_vit import (
    MANO_TO_OPENPOSE,
    MANOLayer,
    WiLoR,
    rot6d_to_rotmat,
)

def test_rot6d_to_rotmat_properties():
    torch.manual_seed(0)
    R = rot6d_to_rotmat(torch.randn(16, 6))
    assert R.shape == (16, 3, 3)

    eye = torch.eye(3).expand(16, 3, 3)
    assert torch.allclose(R.transpose(-1, -2) @ R, eye, atol = 1e-5)
    assert torch.allclose(torch.linalg.det(R), torch.ones(16), atol = 1e-5)

    # Batched (B, 16, 6) -> (B, 16, 3, 3)
    R_batched = rot6d_to_rotmat(torch.randn(2, 16, 6))
    assert R_batched.shape == (2, 16, 3, 3)

def test_mano_canonical_invariance():
    torch.manual_seed(1)
    mano = MANOLayer()
    mano.v_template.copy_(torch.randn(778, 3) * 0.05)
    mano.shapedirs.copy_(torch.randn(778, 3, 10) * 0.002)
    mano.posedirs.copy_(torch.randn(135, 778 * 3) * 0.001)
    J_reg = torch.zeros(16, 778)
    for j in range(16):
        J_reg[j, j] = 1.0
    mano.J_regressor.copy_(J_reg)
    mano.lbs_weights.copy_(torch.softmax(torch.randn(778, 16), dim = -1))

    hand_pose = rot6d_to_rotmat(torch.randn(4 * 15, 6)).view(4, 15, 3, 3)
    betas = torch.randn(4, 10) * 0.1
    R_cam = rot6d_to_rotmat(torch.randn(4, 6)).view(4, 1, 3, 3)
    I = torch.eye(3).view(1, 1, 3, 3).expand(4, 1, 3, 3)

    verts_cam, kp_cam = mano(R_cam, hand_pose, betas)
    _, kp_can = mano(I, hand_pose, betas)

    assert verts_cam.shape == (4, 778, 3) and kp_cam.shape == (4, 21, 3) and len(MANO_TO_OPENPOSE) == 21
    unrotated = torch.einsum('b i j, b k j -> b k i', R_cam[:, 0].transpose(-1, -2), kp_cam - kp_cam[:, :1])
    assert torch.allclose(unrotated, kp_can - kp_can[:, :1], atol = 1e-4)

def test_tiny_wilor_forward():
    model = WiLoR(dim = 64, depth = 2, heads = 4).eval()
    with torch.no_grad():
        out = model(torch.randint(0, 255, (2, 256, 256, 3), dtype = torch.uint8), return_canonical = True)

    assert out['pred_keypoints_3d'].shape == (2, 21, 3)
    assert out['pred_keypoints_3d_canonical'].shape == (2, 21, 3)
    assert out['pred_vertices'].shape == (2, 778, 3)
    assert out['global_orient'].shape == (2, 3, 3)
    assert out['hand_pose'].shape == (2, 15, 3, 3)
    assert out['betas'].shape == (2, 10) and out['pred_cam'].shape == (2, 3)
    assert torch.allclose(out['pred_keypoints_3d_canonical'][:, 0], torch.zeros(2, 3), atol = 1e-6)

    # verify end-to-end differentiability through ViT + RefineNet + MANO
    model.train()
    out_grad = model(torch.rand(1, 3, 256, 256), return_canonical = False)
    out_grad['pred_keypoints_3d'].square().mean().backward()
    assert model.backbone.to_pose.weight.grad is not None
    assert model.refine_net.to_pose_delta.weight.grad is not None

def test_interpolate_and_smooth_temporal():
    t = np.linspace(0.0, 1.0, 11, dtype = np.float32)[:, None]
    arr = np.repeat(t, 3, axis = 1)
    valid = np.ones(11, dtype = bool)
    valid[3:6] = False
    corrupted = arr.copy()
    corrupted[3:6] = 999.0

    assert np.allclose(interpolate_missing_frames(corrupted, valid), arr, atol = 1e-5)

    noisy = arr + np.array([0., 0.2, -0.2, 0.2, -0.2, 0.2, -0.2, 0.2, -0.2, 0.2, 0.], dtype = np.float32)[:, None]
    smoothed = gaussian_smooth_temporal(noisy, sigma = 1.0)
    assert smoothed.shape == arr.shape
    assert np.abs(np.diff(smoothed, axis = 0)).mean() < np.abs(np.diff(noisy, axis = 0)).mean()

def test_palm_basis_orthonormal_and_proper_alignment():
    R1 = palm_basis(np.array([0.1, 0.2, 1.0], np.float32), np.array([1.0, 0.3, 0.2], np.float32))
    R2 = palm_basis(np.array([-0.3, 0.9, 0.1], np.float32), np.array([0.2, -0.1, 0.95], np.float32))
    R_align = R1 @ R2.T
    assert np.allclose(R_align.T @ R_align, np.eye(3), atol = 1e-5)
    assert math.isclose(float(np.linalg.det(R_align)), 1.0, abs_tol = 1e-5)

def test_resolve_video_paths(tmp_path):
    (tmp_path / 'a.mp4').write_bytes(b'x')
    (tmp_path / 'b.mov').write_bytes(b'x')
    (tmp_path / 'ignore.txt').write_bytes(b'x')
    sub = tmp_path / 'sub'
    sub.mkdir()
    (sub / 'c.mp4').write_bytes(b'x')

    assert [p.name for p in resolve_video_paths(tmp_path)] == ['a.mp4', 'b.mov', 'c.mp4']
    assert [p.name for p in resolve_video_paths(str(tmp_path / '*.mp4'))] == ['a.mp4']

def test_gather_clip_seq_respects_boundaries():
    seq = torch.arange(10, dtype = torch.float32).unsqueeze(-1)
    frame_clip_end = torch.tensor([4, 4, 4, 4, 4, 9, 9, 9, 9, 9], dtype = torch.long)
    gathered = gather_clip_seq(seq, frame_clip_end, torch.tensor([3, 7]), length = 4).squeeze(-1)
    assert torch.equal(gathered[0], torch.tensor([3., 4., 4., 4.]))
    assert torch.equal(gathered[1], torch.tensor([7., 8., 9., 9.]))

def test_multiclip_ruka_envs_boundaries():
    mujoco = pytest.importorskip('mujoco')
    xml = """
    <mujoco model="tiny_hand">
      <option timestep="0.0041667"/>
      <worldbody>
        <body name="link1" pos="0 0 0">
          <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
          <joint name="j1" type="hinge" axis="0 1 0" range="-1 1" limited="true"/>
          <joint name="j2" type="hinge" axis="1 0 0" range="-1 1" limited="true"/>
        </body>
      </worldbody>
      <actuator>
        <motor name="a1" joint="j1" gear="0.3" ctrllimited="true" ctrlrange="-1 1"/>
        <motor name="a2" joint="j2" gear="0.3" ctrllimited="true" ctrlrange="-1 1"/>
      </actuator>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)

    def make_clip(name: str, val: float, n: int) -> RetargetedClip:
        q = np.full((n, 2), val, dtype = np.float32)
        return RetargetedClip(
            name = name, video_path = Path(f'{name}.mp4'), qpos = q, qvel = np.zeros_like(q),
            tips = np.zeros((n, 5, 3), np.float32), kp2d = np.zeros((n, 21, 2), np.float32),
            bboxes = np.zeros((n, 4), np.float32), detected = np.ones(n, bool), fps = 30.0, mean_bone_cos = 0.99,
        )

    env = MultiClipRukaEnvs(
        model, [make_clip('c1', 0.2, 20), make_clip('c2', -0.5, 25)],
        np.zeros(4, np.float32), np.ones(4, np.float32), torch.device('cpu'), num_envs = 4, horizon = 10, goal_window = 4,
    )
    assert torch.allclose(env.goal_windows[18], torch.full((4, 2), 0.2), atol = 1e-6)
    assert torch.allclose(env.goal_windows[19], torch.full((4, 2), 0.2), atol = 1e-6)
    assert torch.allclose(env.goal_windows[20], torch.full((4, 2), -0.5), atol = 1e-6)

    next_states, dones = env.step(np.zeros((4, 2), np.float32))
    assert next_states.shape == (4, 4) and dones.shape == (4,)
