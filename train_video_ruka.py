# /// script
# requires-python = ">= 3.10"
# dependencies = [
#     "supermimic-pytorch",
#     "ultralytics>=8.3",
#     "dill",
#     "huggingface-hub",
#     "memmap-replay-buffer>=0.3.0",
#     "mujoco>=3.2",
#     "ema-pytorch>=0.8.3",
#     "einops>=0.8.1",
#     "einx>=0.4.0",
#     "x-mlps-pytorch>=0.6.14",
#     "fire",
#     "imageio",
#     "imageio-ffmpeg",
#     "matplotlib",
#     "numpy",
#     "pillow",
#     "tqdm",
# ]
# ///

from __future__ import annotations

import os
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')

import glob
import hashlib
import json
import math
import time
import webbrowser
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import einx
import fire
import imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw
from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch import Tensor, as_tensor
from torch.nn import SiLU
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from ema_pytorch import EMA
from memmap_replay_buffer import StreamReplayBuffer
from torch_einops_utils import temp_eval

from supermimic_pytorch import (
    AnalyticalReward,
    Critic,
    ForwardKinematics,
    HistoryWindow,
    SuperMimic,
    WorldModel,
    WorldModelTrainer
)

from train_ruka_hand import (
    FINGER_SPANS,
    MAX_EVAL_REWARD,
    RETARGET_BONES,
    SUBSTEPS,
    TIP_BODIES,
    TrackingActor,
    add_banner,
    build_ruka_model,
    cosine_anneal,
    default,
    exists,
    make_reward,
    norm_stats,
    palm_basis,
    save_curves,
    select_device,
    step_optimizer
)

from wilor_hand_vit import (
    DEFAULT_WILOR_CACHE,
    FOCAL_LENGTH,
    IMAGE_SIZE,
    WILOR_HF_REPO,
    WiLoR
)

# constants

VIDEO_EXTS = {'.mp4', '.mov', '.avi', '.mkv', '.webm', '.m4v'}

HAND_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17)
)

FINGER_COLORS = (
    (245, 158, 11),
    (239, 68, 68),
    (16, 185, 129),
    (59, 130, 246),
    (168, 85, 247)
)

# helpers

def ensure_wilor_checkpoints(cache_dir: str | Path = DEFAULT_WILOR_CACHE, repo_id = WILOR_HF_REPO) -> tuple[Path, Path]:
    from huggingface_hub import hf_hub_download

    root = Path(cache_dir).expanduser().resolve()
    paths = []

    for name in ('wilor_final.ckpt', 'detector.pt'):
        dst = root / 'pretrained_models' / name
        if not dst.exists():
            hf_hub_download(repo_id = repo_id, subfolder = 'pretrained_models', filename = name, local_dir = str(root))
        paths.append(dst)

    return tuple(paths)

def cam_crop_to_full(cam: np.ndarray, center: np.ndarray, size: np.ndarray, img_size: np.ndarray, focal = FOCAL_LENGTH) -> np.ndarray:
    bs = size * cam[:, 0] + 1e-9
    tx = 2. * (center[:, 0] - img_size[:, 0] * 0.5) / bs + cam[:, 1]
    ty = 2. * (center[:, 1] - img_size[:, 1] * 0.5) / bs + cam[:, 2]
    tz = 2. * focal / bs
    return np.stack((tx, ty, tz), axis = -1).astype(np.float32)

def project_np(pts: np.ndarray, transl: np.ndarray, focal: float, center: np.ndarray) -> np.ndarray:
    shifted = pts + transl[:, None, :]
    xy = shifted[..., :2] / np.maximum(shifted[..., 2:3], 1e-6)
    return (xy * focal + center[:, None, :]).astype(np.float32)

def crop_hand_patch(rgb: np.ndarray, center: np.ndarray, size: float, flip: bool, patch_size = IMAGE_SIZE) -> np.ndarray:
    import cv2

    img = rgb
    cx, cy = float(center[0]), float(center[1])

    down = (size / float(patch_size)) * 0.5
    if down > 1.1:
        sigma = (down - 1.) * 0.5
        k = max(3, int(round(sigma * 6)) | 1)
        img = cv2.GaussianBlur(img, (k, k), sigmaX = sigma, sigmaY = sigma)

    if flip:
        img = img[:, ::-1, :]
        cx = rgb.shape[1] - cx - 1.

    half = patch_size * 0.5
    src = np.array(((cx, cy), (cx, cy + size * 0.5), (cx + size * 0.5, cy)), dtype = np.float32)
    dst = np.array(((half, half), (half, patch_size), (patch_size, half)), dtype = np.float32)
    return cv2.warpAffine(img, cv2.getAffineTransform(src, dst), (patch_size, patch_size), flags = cv2.INTER_LINEAR)

def bbox_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = max(0., min(float(a[2]), float(b[2])) - max(float(a[0]), float(b[0]))) * \
            max(0., min(float(a[3]), float(b[3])) - max(float(a[1]), float(b[1])))
    area_a = max(0., float(a[2] - a[0])) * max(0., float(a[3] - a[1]))
    area_b = max(0., float(b[2] - b[0])) * max(0., float(b[3] - b[1]))
    return inter / (area_a + area_b - inter + 1e-6)

def interpolate_missing_frames(arr: np.ndarray, valid: np.ndarray) -> np.ndarray:
    out = np.asarray(arr, dtype = np.float32).copy()
    idx = np.nonzero(valid)[0]
    if len(idx) == 0 or len(idx) == len(out):
        return out

    flat = out.reshape(len(out), -1)
    t_all = np.arange(len(out), dtype = np.float32)
    t_ok = idx.astype(np.float32)

    for d in range(flat.shape[1]):
        flat[:, d] = np.interp(t_all, t_ok, flat[idx, d])

    return flat.reshape(out.shape)

def gaussian_smooth_temporal(arr: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0. or len(arr) < 3:
        return np.asarray(arr, dtype = np.float32)

    radius = max(1, int(math.ceil(3. * sigma)))
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    kernel /= kernel.sum()

    flat = np.asarray(arr, dtype = np.float64).reshape(len(arr), -1)
    padded = np.pad(flat, ((radius, radius), (0, 0)), mode = 'edge')
    out = np.column_stack([np.convolve(padded[:, d], kernel, mode = 'valid') for d in range(flat.shape[1])])
    return out.reshape(arr.shape).astype(np.float32)

def video_cache_key(video_path: Path, hand_side: str, mirror_left: bool, frame_stride: int, smooth_sigma: float) -> str:
    st = video_path.stat()
    tag = f'{video_path.resolve()}:{st.st_size}:{int(st.st_mtime)}:{hand_side}:{mirror_left}:{frame_stride}:{smooth_sigma:.2f}'
    return f'{video_path.stem}_{hashlib.sha1(tag.encode()).hexdigest()[:10]}'

def resolve_video_paths(videos: str | Path | Sequence[str | Path]) -> list[Path]:
    if isinstance(videos, Path):
        items = [str(videos)]
    elif isinstance(videos, str):
        items = [s.strip() for s in videos.split(',') if s.strip()]
    else:
        items = [str(v) for v in videos]

    found, seen = [], set()

    def add(p: Path):
        rp = p.expanduser().resolve()
        if rp.is_file() and rp not in seen:
            seen.add(rp)
            found.append(rp)

    for item in items:
        expanded = os.path.expanduser(item)
        p = Path(expanded)
        if p.is_dir():
            for child in sorted(p.rglob('*')):
                if child.suffix.lower() in VIDEO_EXTS:
                    add(child)
        elif p.is_file():
            add(p)
        else:
            for match in sorted(glob.glob(expanded, recursive = True)):
                mp = Path(match)
                if mp.is_file() and mp.suffix.lower() in VIDEO_EXTS:
                    add(mp)

    return found

# WiLoR video extraction & overlay

class WiLoRVideoExtractor:
    def __init__(
        self,
        device = 'auto',
        cache_dir: str | Path = DEFAULT_WILOR_CACHE,
        repo_id = WILOR_HF_REPO,
        hand_conf = 0.3,
        rescale_factor = 2.5,
        batch_size = 16,
        use_fp16: bool | None = None
    ):
        from ultralytics import YOLO

        self.device = select_device() if device == 'auto' else torch.device(device)
        self.hand_conf = hand_conf
        self.rescale_factor = rescale_factor
        self.batch_size = batch_size

        fp16 = default(use_fp16, self.device.type == 'cuda')
        dtype = torch.float16 if (fp16 and self.device.type in ('cuda', 'mps')) else torch.float32
        ckpt_path, det_path = ensure_wilor_checkpoints(cache_dir, repo_id)

        self.model = WiLoR.from_checkpoint(ckpt_path, device = self.device, dtype = dtype)
        self.detector = YOLO(str(det_path))

    def _pick_hand(self, boxes, classes, confs, side: str, prev_box):
        target = 1 if side == 'right' else 0
        cands = [i for i, c in enumerate(classes) if side == 'auto' or int(round(c)) == target]
        if not cands:
            return None

        if exists(prev_box):
            score, best = max((bbox_iou(boxes[i], prev_box) + 0.15 * float(confs[i]), i) for i in cands)
            if score > 0.05:
                return best

        return max(cands, key = lambda i: float((boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])) * float(confs[i]))

    @torch.no_grad()
    def extract_video(
        self,
        video_path: str | Path,
        *,
        hand_side = 'auto',
        mirror_left_to_right = True,
        max_frames: int | None = None,
        frame_stride = 1,
        smooth_sigma = 0.8,
        cache_path: Path | None = None
    ) -> dict[str, np.ndarray]:
        video_path = Path(video_path)
        if exists(cache_path) and cache_path.exists():
            return dict(np.load(cache_path, allow_pickle = False))

        t0 = time.time()
        reader = imageio.get_reader(str(video_path))
        src_fps = float(reader.get_meta_data().get('fps', 30.))
        frames = []

        for i, frame in enumerate(reader):
            if i % frame_stride != 0:
                continue
            frames.append(np.asarray(frame[..., :3], dtype = np.uint8))
            if exists(max_frames) and len(frames) >= max_frames:
                break
        reader.close()

        T = len(frames)
        H, W = frames[0].shape[:2]
        assert T >= 2, f'video {video_path} has too few frames ({T})'
        img_size = np.array((W, H), dtype = np.float32)

        # stage 1: batched YOLO hand detection

        raw_dets = []
        with tqdm(total = T, desc = f'YOLO hand detect ({video_path.name})', unit = 'frame', leave = False) as pbar:
            for s in range(0, T, self.batch_size):
                batch_bgr = [f[:, :, ::-1].copy() for f in frames[s : s + self.batch_size]]
                for res in self.detector.predict(batch_bgr, conf = self.hand_conf, device = self.device.type, verbose = False):
                    if res.boxes is None or len(res.boxes) == 0:
                        raw_dets.append((np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32)))
                    else:
                        raw_dets.append((
                            res.boxes.xyxy.cpu().numpy().astype(np.float32),
                            res.boxes.cls.cpu().numpy().astype(np.float32),
                            res.boxes.conf.cpu().numpy().astype(np.float32)
                        ))
                pbar.update(len(batch_bgr))

        side = hand_side
        if side == 'auto':
            right_n = sum(int((cls == 1).sum()) for _, cls, _ in raw_dets)
            left_n = sum(int((cls == 0).sum()) for _, cls, _ in raw_dets)
            side = 'right' if right_n >= left_n else 'left'

        boxes = np.zeros((T, 4), np.float32)
        is_right = np.ones(T, np.float32)
        conf = np.zeros(T, np.float32)
        detected = np.zeros(T, bool)

        prev = None
        for t, (b, c, p) in enumerate(raw_dets):
            idx = self._pick_hand(b, c, p, side, prev)
            if exists(idx):
                boxes[t], is_right[t], conf[t], detected[t] = b[idx], float(round(c[idx])), float(p[idx]), True
                prev = b[idx]

        det_idx = np.nonzero(detected)[0]
        assert len(det_idx) > 0, f'WiLoR detector found 0 {side} hands in {video_path} (conf={self.hand_conf})'

        # stage 2: batched WiLoR ViT-H 3D hand reconstruction

        kp3d_cam = np.zeros((T, 21, 3), np.float32)
        kp3d_can = np.zeros((T, 21, 3), np.float32)
        kp2d = np.zeros((T, 21, 2), np.float32)
        global_orient = np.broadcast_to(np.eye(3, dtype = np.float32), (T, 3, 3)).copy()
        hand_pose = np.broadcast_to(np.eye(3, dtype = np.float32), (T, 15, 3, 3)).copy()
        betas = np.zeros((T, 10), np.float32)
        cam_t_full = np.zeros((T, 3), np.float32)
        scaled_focal = self.model.focal_length / IMAGE_SIZE * max(W, H)

        with tqdm(total = len(det_idx), desc = f'WiLoR ViT-H 3D ({video_path.name})', unit = 'frame', leave = False) as pbar:
            for s in range(0, len(det_idx), self.batch_size):
                chunk = det_idx[s : s + self.batch_size]
                centers = (boxes[chunk, 2:4] + boxes[chunk, 0:2]) * 0.5
                sizes = (self.rescale_factor * (boxes[chunk, 2:4] - boxes[chunk, 0:2])).max(axis = -1)
                rights = (is_right[chunk] > 0.5).astype(np.float32)

                patches = np.stack([
                    crop_hand_patch(frames[t], c, float(sz), flip = r < 0.5)
                    for t, c, sz, r in zip(chunk, centers, sizes, rights)
                ])
                preds = self.model(torch.from_numpy(patches))
                out = {k: v.cpu().numpy().astype(np.float32) for k, v in preds.items()}

                k3_cam = out['pred_keypoints_3d']
                k3_can = out['pred_keypoints_3d_canonical']
                pcam = out['pred_cam']
                pcam[:, 1] *= 2. * rights - 1.

                left = rights < 0.5
                if np.any(left):
                    k3_cam[left, :, 0] *= -1.
                    if not mirror_left_to_right:
                        k3_can[left, :, 0] *= -1.

                cam_t = cam_crop_to_full(pcam, centers, sizes, np.broadcast_to(img_size, (len(chunk), 2)), scaled_focal)
                kp2d[chunk] = project_np(k3_cam, cam_t, scaled_focal, np.broadcast_to(img_size * 0.5, (len(chunk), 2)))
                kp3d_cam[chunk] = k3_cam
                kp3d_can[chunk] = k3_can
                cam_t_full[chunk] = cam_t
                global_orient[chunk] = out['global_orient']
                hand_pose[chunk] = out['hand_pose']
                betas[chunk] = out['betas']
                pbar.update(len(chunk))

        kp3d_cam = gaussian_smooth_temporal(interpolate_missing_frames(kp3d_cam, detected), smooth_sigma)
        kp3d_can = gaussian_smooth_temporal(interpolate_missing_frames(kp3d_can, detected), smooth_sigma)
        kp2d = interpolate_missing_frames(kp2d, detected)
        boxes = interpolate_missing_frames(boxes, detected)
        cam_t_full = interpolate_missing_frames(cam_t_full, detected)

        result = dict(
            keypoints_3d_canonical = kp3d_can,
            keypoints_3d_cam = kp3d_cam,
            keypoints_2d = kp2d,
            bboxes = boxes,
            global_orient = global_orient,
            hand_pose = hand_pose,
            betas = betas,
            cam_t = cam_t_full,
            mano_rest_joints = self.model.mano.rest_joints().cpu().numpy().astype(np.float32),
            is_right = is_right,
            conf = conf,
            detected = detected,
            fps = np.array(src_fps / frame_stride, np.float32),
            frame_size = np.array((H, W), np.int32)
        )

        if exists(cache_path):
            cache_path.parent.mkdir(parents = True, exist_ok = True)
            np.savez_compressed(cache_path, **result)

        dt = time.time() - t0
        tqdm.write(f'[WiLoR] {video_path.name}: {T} frames ({len(det_idx)}/{T} = {100. * len(det_idx) / T:.1f}%) side={side} in {dt:.1f}s ({T / max(dt, 1e-6):.1f} fps)')
        return result

def draw_wilor_overlay(frame_rgb: np.ndarray, kp2d: np.ndarray, bbox: np.ndarray | None = None, detected = True) -> np.ndarray:
    img = Image.fromarray(frame_rgb.copy())
    draw = ImageDraw.Draw(img)

    if exists(bbox) and bbox[2] > bbox[0] and bbox[3] > bbox[1]:
        color = (34, 197, 94) if detected else (234, 179, 8)
        draw.rectangle(tuple(map(float, bbox)), outline = color, width = 3)

    pts = [(float(x), float(y)) for x, y in kp2d]
    for i, (a, b) in enumerate(HAND_EDGES):
        edge_color = FINGER_COLORS[i // 4] if i < 20 else (226, 232, 240)
        draw.line((pts[a], pts[b]), fill = edge_color, width = 3)

    for j, (x, y) in enumerate(pts):
        r = 4 if j in (0, 4, 8, 12, 16, 20) else 3
        fill = (255, 255, 255) if j == 0 else FINGER_COLORS[(j - 1) // 4]
        draw.ellipse((x - r, y - r, x + r, y + r), fill = fill, outline = (15, 23, 42), width = 1)

    return np.asarray(img)

# differentiable MuJoCo RUKA-v2 retargeting

def align_keypoints_to_ruka_frame(
    model: mujoco.MjModel,
    keypoints_3d: np.ndarray,
    mano_rest_joints: np.ndarray | None = None
) -> np.ndarray:
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    body_pos = lambda name: data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)]

    R_ruka = palm_basis(
        np.mean([body_pos(rt) - body_pos(rm) for rm, rt, _, _ in FINGER_SPANS], axis = 0),
        body_pos('mcp') - body_pos('mcp_4')
    )

    if exists(mano_rest_joints):
        ref = np.asarray(mano_rest_joints, dtype = np.float32)
    else:
        open_idx = int(np.argmax(sum(np.linalg.norm(keypoints_3d[:, ht] - keypoints_3d[:, hm], axis = -1) for _, _, hm, ht in FINGER_SPANS)))
        ref = keypoints_3d[open_idx]

    R_hum = palm_basis(
        np.mean([ref[ht] - ref[hm] for _, _, hm, ht in FINGER_SPANS], axis = 0),
        ref[5] - ref[17]
    )

    pts = np.asarray(keypoints_3d, dtype = np.float32)
    return ((pts - pts[:, :1]) @ (R_ruka @ R_hum.T).T).astype(np.float32)

def retarget_keypoints_to_ruka(
    model: mujoco.MjModel,
    keypoints_3d: np.ndarray,
    *,
    mano_rest_joints: np.ndarray | None = None,
    fps = 30.,
    retarget_steps = 300,
    retarget_lr = 0.05,
    retarget_smooth_weight = 0.12,
    device: torch.device | str = 'cpu',
    cache_path: Path | None = None
) -> dict[str, np.ndarray]:
    if exists(cache_path) and cache_path.exists():
        return dict(np.load(cache_path, allow_pickle = False))

    dev = torch.device(device)
    pts_ruka = align_keypoints_to_ruka_frame(model, keypoints_3d, mano_rest_joints = mano_rest_joints)

    tracked = sorted({b for a, b, _, _ in RETARGET_BONES for b in (a, b)})
    b2i = {name: i for i, name in enumerate(tracked)}
    orig_idx = [b2i[a] for a, _, _, _ in RETARGET_BONES]
    task_idx = [b2i[b] for _, b, _, _ in RETARGET_BONES]
    hum_orig = [a for _, _, a, _ in RETARGET_BONES]
    hum_task = [b for _, _, _, b in RETARGET_BONES]

    fk = ForwardKinematics.from_mujoco(model, tracked_body_names = tracked).to(dev)
    target_dirs = F.normalize(as_tensor(pts_ruka[:, hum_task] - pts_ruka[:, hum_orig], dtype = torch.float32, device = dev), dim = -1)
    low = as_tensor(model.jnt_range[:, 0], dtype = torch.float32, device = dev)
    high = as_tensor(model.jnt_range[:, 1], dtype = torch.float32, device = dev)

    q = torch.zeros((len(pts_ruka), model.nq), device = dev, requires_grad = True)
    opt = torch.optim.Adam([q], lr = retarget_lr)
    final_cos = 0.

    pbar = tqdm(range(retarget_steps), desc = f'Retarget FK -> RUKA-v2 ({len(pts_ruka)}f)', unit = 'step', leave = False)
    for step in pbar:
        pos = fk(q)['body_pos']
        pred_dirs = F.normalize(pos[:, task_idx] - pos[:, orig_idx], dim = -1)
        cos_sim = (pred_dirs * target_dirs).sum(dim = -1)
        loss = (1. - cos_sim).mean() + (q[1:] - q[:-1]).square().mean() * retarget_smooth_weight

        opt.zero_grad()
        loss.backward()
        opt.step()

        with torch.no_grad():
            q.clamp_(low, high)
        final_cos = float(cos_sim.mean().item())
        if (step + 1) % 25 == 0 or step == retarget_steps - 1:
            pbar.set_postfix(cos = f'{final_cos:.4f}')

    q_ref = q.detach().cpu().numpy().astype(np.float32)
    qvel_ref = np.gradient(q_ref, 1. / float(fps), axis = 0).astype(np.float32)
    tips_ref = ForwardKinematics.from_mujoco(model, tracked_body_names = TIP_BODIES)(as_tensor(q_ref))['body_pos'].numpy().astype(np.float32)

    out = dict(
        qpos = q_ref,
        qvel = qvel_ref,
        tips = tips_ref,
        pts_ruka = pts_ruka,
        mean_bone_cos = np.array(final_cos, dtype = np.float32),
        fps = np.array(fps, dtype = np.float32)
    )

    if exists(cache_path):
        cache_path.parent.mkdir(parents = True, exist_ok = True)
        np.savez_compressed(cache_path, **out)

    tqdm.write(f'[retarget] {len(q_ref)} frames -> RUKA-v2 {model.nq}-DOF | mean bone cos={final_cos:.4f}')
    return out

# clips & boundary-safe multi-clip MuJoCo environment

@dataclass
class RetargetedClip:
    name: str
    video_path: Path
    qpos: np.ndarray
    qvel: np.ndarray
    tips: np.ndarray
    kp2d: np.ndarray
    bboxes: np.ndarray
    detected: np.ndarray
    fps: float
    mean_bone_cos: float
    source_start: int = 0

    @property
    def num_frames(self) -> int:
        return len(self.qpos)

    def slice(self, start: int, end: int, suffix = '') -> RetargetedClip:
        return RetargetedClip(
            name = f'{self.name}{suffix}',
            video_path = self.video_path,
            qpos = self.qpos[start:end].copy(),
            qvel = self.qvel[start:end].copy(),
            tips = self.tips[start:end].copy(),
            kp2d = self.kp2d[start:end].copy(),
            bboxes = self.bboxes[start:end].copy(),
            detected = self.detected[start:end].copy(),
            fps = self.fps,
            mean_bone_cos = self.mean_bone_cos,
            source_start = self.source_start + start
        )

def gather_clip_seq(seq: Tensor, frame_clip_end: Tensor, starts: Tensor, length: int) -> Tensor:
    offsets = torch.arange(length, device = seq.device)
    clamped = starts.clamp(max = len(frame_clip_end) - 1)
    ends = frame_clip_end[clamped]
    indices = torch.minimum(einx.add('b, l -> b l', clamped, offsets), ends.unsqueeze(-1))
    return seq[indices]

class MultiClipRukaEnvs:
    def __init__(
        self,
        model: mujoco.MjModel,
        clips: Sequence[RetargetedClip],
        mean: np.ndarray,
        std: np.ndarray,
        device: torch.device,
        num_envs = 16,
        horizon = 96,
        goal_window = 8,
        rsi_pos_noise = 0.03,
        rsi_vel_scale_min = 0.5,
        is_eval = False
    ):
        assert len(clips) > 0, 'need at least one clip'
        self.model = model
        self.clips = list(clips)
        self.mean = mean
        self.std = std
        self.device = device
        self.rsi_pos_noise = rsi_pos_noise
        self.rsi_vel_scale_min = rsi_vel_scale_min
        self.is_eval = is_eval

        self.num_envs = 1 if is_eval else num_envs
        self.qpos = np.concatenate([c.qpos for c in self.clips], axis = 0).astype(np.float32)
        self.qvel = np.concatenate([c.qvel for c in self.clips], axis = 0).astype(np.float32)
        self.tips_np = np.concatenate([c.tips for c in self.clips], axis = 0).astype(np.float32)
        self.total_frames = len(self.qpos)

        self.refs = as_tensor(self.qpos, device = device)
        self.tips = as_tensor(self.tips_np, device = device)

        gw = HistoryWindow(goal_window, model.nq, future = True, pad_mode = 'replicate')
        goal_chunks, clip_starts, valid_starts = [], [], []
        frame_clip_end = np.empty(self.total_frames, dtype = np.int64)

        offset = 0
        for clip in self.clips:
            n = clip.num_frames
            clip_starts.append(offset)
            frame_clip_end[offset : offset + n] = offset + n - 1

            c_goals = gw(self.refs[offset + 1 : offset + n][None])[0]
            goal_chunks.append(torch.cat((c_goals, c_goals[-1:]), dim = 0))

            max_local = max(1, n - min(horizon, n - 2) - 1)
            valid_starts.extend(range(offset, offset + max_local))
            offset += n

        self.clip_starts = np.asarray(clip_starts, dtype = np.int64)
        self.frame_clip_end_np = frame_clip_end
        self.frame_clip_end = as_tensor(frame_clip_end, device = device)
        self.valid_starts = np.asarray(valid_starts, dtype = np.int64)
        self.goal_windows = torch.cat(goal_chunks, dim = 0)

        self.horizon = (self.clips[0].num_frames - 1) if is_eval else horizon
        self.datas = [mujoco.MjData(model) for _ in range(self.num_envs)]
        self.frames = np.zeros(self.num_envs, dtype = np.int64)
        self.steps = np.zeros(self.num_envs, dtype = np.int64)
        self.states = np.zeros((self.num_envs, 2 * model.nq), dtype = np.float32)

        for i in range(self.num_envs):
            self.reset(i)

    def reset(self, index: int, *, clip_idx: int | None = None):
        frame = int(self.clip_starts[default(clip_idx, 0)]) if self.is_eval else int(np.random.choice(self.valid_starts))
        data = self.datas[index]
        mujoco.mj_resetData(self.model, data)

        noise = 0. if self.is_eval else np.random.normal(0., self.rsi_pos_noise, self.model.nq)
        vel_scale = 1. if self.is_eval else np.random.uniform(self.rsi_vel_scale_min, 1.)
        data.qpos[:] = np.clip(self.qpos[frame] + noise, self.model.jnt_range[:, 0], self.model.jnt_range[:, 1])
        data.qvel[:] = self.qvel[frame] * vel_scale
        mujoco.mj_forward(self.model, data)

        self.frames[index] = frame
        self.steps[index] = 0
        self.states[index] = np.concatenate((data.qpos, data.qvel))

    def normalize(self, states: np.ndarray | None = None) -> np.ndarray:
        return (default(states, self.states) - self.mean) / self.std

    def goals(self) -> Tensor:
        return self.goal_windows[as_tensor(self.frames, device = self.device)]

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        next_states = np.empty_like(self.states)
        dones = np.zeros(self.num_envs, dtype = bool)

        for i, data in enumerate(self.datas):
            data.ctrl[:] = np.clip(actions[i], -1., 1.)
            mujoco.mj_step(self.model, data, nstep = SUBSTEPS)
            next_states[i] = np.concatenate((data.qpos, data.qvel))
            self.frames[i] += 1
            self.steps[i] += 1

            clip_end = int(self.frame_clip_end_np[min(self.frames[i] - 1, self.total_frames - 1)])
            if self.steps[i] >= self.horizon or self.frames[i] >= clip_end:
                dones[i] = True
                if not self.is_eval:
                    self.reset(i)
            else:
                self.states[i] = next_states[i]

        return next_states, dones

# evaluation & 3-panel visualization

@torch.no_grad()
def evaluate_clip(
    model: mujoco.MjModel,
    clip: RetargetedClip,
    mean: np.ndarray,
    std: np.ndarray,
    actor: TrackingActor,
    raw_reward_fn: AnalyticalReward,
    device: torch.device,
    goal_window = 8
) -> dict:
    env = MultiClipRukaEnvs(model, [clip], mean, std, device, goal_window = goal_window, is_eval = True)
    env.reset(0, clip_idx = 0)
    caches = (None, actor.action_history.init_cache(1, device = device))
    states, actions = [], []

    for _ in range(env.horizon):
        act, caches = actor.step_policy(as_tensor(env.normalize(), device = device), env.goals(), caches)
        next_state, _ = env.step(act.cpu().numpy())
        states.append(next_state[0])
        actions.append(act[0].cpu().numpy())

    states_arr = np.asarray(states, dtype = np.float32)
    states_t = as_tensor(states_arr, device = device)[None]
    actions_t = as_tensor(np.asarray(actions, dtype = np.float32), device = device)[None]
    ref_q = env.refs[1 : env.horizon + 1][None]
    ref_tips = env.tips[1 : env.horizon + 1][None]

    rewards = raw_reward_fn(states_t, dict(joint_pos = ref_q, body_pos = ref_tips), actions = actions_t)
    pred_tips = raw_reward_fn.state_transforms[0](states_t)['body_pos']

    return dict(
        name = clip.name,
        track = float(rewards.mean().item() / MAX_EVAL_REWARD),
        q_rmse = float((states_t[..., :model.nq] - ref_q).square().mean().sqrt().item()),
        tip_mm = float((pred_tips - ref_tips).norm(dim = -1).mean().item() * 1000.),
        qpos = states_arr[:, :model.nq]
    )

@torch.no_grad()
def evaluate_clips(
    model: mujoco.MjModel,
    clips: Sequence[RetargetedClip],
    mean: np.ndarray,
    std: np.ndarray,
    actor: TrackingActor,
    raw_reward_fn: AnalyticalReward,
    device: torch.device,
    goal_window = 8
) -> dict:
    per_clip = [evaluate_clip(model, c, mean, std, actor, raw_reward_fn, device, goal_window = goal_window) for c in clips]
    return dict(
        track = float(np.mean([r['track'] for r in per_clip])),
        q_rmse = float(np.mean([r['q_rmse'] for r in per_clip])),
        tip_mm = float(np.mean([r['tip_mm'] for r in per_clip])),
        per_clip = per_clip
    )

def smooth_hand_crops(frames: list[np.ndarray], bboxes: np.ndarray, render_size: int, ema = 0.85) -> list[np.ndarray]:
    H, W = frames[0].shape[:2]
    valid = (bboxes[:, 2] > bboxes[:, 0]) & (bboxes[:, 3] > bboxes[:, 1])

    if np.any(valid):
        b = bboxes[valid]
        side = float(min(H, W, max(np.percentile(np.maximum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]), 90) * 2.1, min(H, W) * 0.45)))
        cx, cy = float(np.median(0.5 * (b[:, 0] + b[:, 2]))), float(np.median(0.5 * (b[:, 1] + b[:, 3])))
    else:
        cx, cy, side = W * 0.5, H * 0.5, float(min(H, W))

    s = int(round(min(side, W, H)))
    half = side * 0.5
    crops = []

    for i, frame in enumerate(frames):
        if i < len(bboxes) and valid[i]:
            tx, ty = float(0.5 * (bboxes[i, 0] + bboxes[i, 2])), float(0.5 * (bboxes[i, 1] + bboxes[i, 3]))
            cx = tx if i == 0 else ema * cx + (1. - ema) * tx
            cy = ty if i == 0 else ema * cy + (1. - ema) * ty

        x1 = int(round(max(0., min(W - s, cx - half))))
        y1 = int(round(max(0., min(H - s, cy - half))))
        crops.append(np.asarray(Image.fromarray(frame[y1 : y1 + s, x1 : x1 + s]).resize((render_size, render_size), Image.Resampling.BILINEAR)))

    return crops

def render_wilor_comparison_frames(
    model: mujoco.MjModel,
    clip: RetargetedClip,
    q_mimic: np.ndarray,
    metrics: dict,
    *,
    frame_stride = 1,
    render_size = 360
) -> list[np.ndarray]:
    reader = imageio.get_reader(str(clip.video_path))
    n = len(q_mimic)
    needed = {(clip.source_start + 1 + i) * frame_stride for i in range(n)}
    max_src = max(needed)

    raw_map = {}
    for idx, frame in enumerate(reader):
        if idx in needed:
            raw_map[idx] = np.asarray(frame[..., :3], dtype = np.uint8)
        if idx >= max_src:
            break
    reader.close()

    overlay_raw = [
        draw_wilor_overlay(raw_map[(clip.source_start + 1 + i) * frame_stride], clip.kp2d[1 + i], clip.bboxes[1 + i], bool(clip.detected[1 + i]))
        for i in range(n)
    ]
    overlay_crops = smooth_hand_crops(overlay_raw, clip.bboxes[1 : 1 + n], render_size)

    renderer = mujoco.Renderer(model, height = render_size, width = render_size)
    data = mujoco.MjData(model)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.015, -0.005, 0.125]
    cam.distance, cam.elevation, cam.azimuth = 0.34, -8, 90

    def render_seq(qs: np.ndarray, desc: str) -> list[np.ndarray]:
        out = []
        for q in tqdm(qs, desc = desc, unit = 'frame', leave = False):
            data.qpos[:] = q
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera = cam)
            out.append(renderer.render())
        return out

    label = clip.name.replace('_eval', '')
    p1 = add_banner(overlay_crops, f'Video + WiLoR ViT-H ({label})', f'3D MANO keypoints ({100. * clip.detected.mean():.0f}% det)', (22, 163, 74))
    p2 = add_banner(render_seq(clip.qpos[1 : 1 + n], f'Render RUKA ref ({label})'), 'WiLoR -> RUKA-v2 Reference', f'Differentiable FK (cos {clip.mean_bone_cos:.3f})', (100, 116, 139))
    p3 = add_banner(
        render_seq(q_mimic, f'Render SuperMimic ({label})'),
        'SuperMimic Policy (MuJoCo Torque)',
        f'Track: {metrics["track"]:.3f} | Tips: {metrics["tip_mm"]:.1f} mm | RMSE: {metrics["q_rmse"]:.3f} rad',
        (37, 99, 235)
    )
    renderer.close()

    divider = np.full((p1[0].shape[0], 4, 3), (15, 23, 42), dtype = np.uint8)
    return [np.concatenate((a, divider, b, divider, c), axis = 1) for a, b, c in zip(p1, p2, p3)]

def write_video_and_webp(frames: list[np.ndarray], stem_path: Path, *, fps = 30, webp_quality = 80):
    imageio.mimsave(
        stem_path.with_suffix('.mp4'),
        frames,
        fps = fps,
        codec = 'libx264',
        pixelformat = 'yuv420p',
        macro_block_size = 1,
        output_params = ['-movflags', '+faststart']
    )
    Image.fromarray(frames[0]).save(
        stem_path.with_suffix('.webp'),
        save_all = True,
        append_images = [Image.fromarray(f) for f in frames[2::2]],
        duration = int(2000 / max(1, fps)),
        loop = 0,
        quality = webp_quality
    )

def write_html_report(out_path: Path, clip_stems: list[str], final: dict) -> Path:
    blocks = ['<video src="video_wilor_vs_ruka_supermimic.mp4" autoplay loop muted playsinline controls></video>']
    if len(clip_stems) > 1:
        cards = ''.join(
            f'<figure><figcaption>{stem.removeprefix("clip_")}</figcaption>'
            f'<video src="{stem}.mp4" autoplay loop muted playsinline controls></video></figure>'
            for stem in clip_stems
        )
        blocks.append(f'<h2>Per-Clip Held-Out Rollouts</h2><div class="grid">{cards}</div>')

    html = f'''<!doctype html>
<html><head><meta charset="utf-8"><title>WiLoR -> RUKA-v2 SuperMimic</title>
<style>
  body {{ margin: 0; padding: 28px; background: #0f172a; color: #e2e8f0; font: 15px/1.5 system-ui, sans-serif; }}
  main {{ max-width: 1120px; margin: 0 auto; }}
  h1 {{ margin: 0 0 6px; font-size: 20px; }}
  h2 {{ margin: 28px 0 12px; font-size: 16px; color: #94a3b8; }}
  .stats {{ color: #94a3b8; margin-bottom: 20px; }}
  .stats b {{ color: #f8fafc; }}
  video, img {{ width: 100%; border-radius: 8px; background: #020617; display: block; }}
  img {{ margin-top: 20px; max-width: 780px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 16px; }}
  figure {{ margin: 0; }}
  figcaption {{ font-size: 13px; color: #94a3b8; margin-bottom: 6px; }}
</style></head><body><main>
  <h1>Video &rarr; WiLoR &rarr; RUKA-v2 SuperMimic Policy</h1>
  <div class="stats">Held-out: <b>track {final["track"]:.3f}</b> &middot; <b>tips {final["tip_mm"]:.1f} mm</b> &middot; <b>q_rmse {final["q_rmse"]:.3f} rad</b></div>
  {"".join(blocks)}
  <h2>Convergence</h2>
  <img src="convergence.png" alt="Convergence">
</main></body></html>
'''
    report = out_path / 'report.html'
    report.write_text(html)
    return report

# stage 1: extract & retarget video batch

def extract_and_retarget_videos(
    video_paths: Sequence[Path],
    model: mujoco.MjModel,
    cache_dir: Path,
    *,
    wilor_cache_dir: Path = DEFAULT_WILOR_CACHE,
    hand_side = 'auto',
    mirror_left_to_right = True,
    hand_conf = 0.3,
    wilor_batch_size = 16,
    use_fp16: bool | None = None,
    frame_stride = 1,
    max_frames: int | None = None,
    smooth_sigma = 0.8,
    min_detect_frac = 0.4,
    min_clip_frames = 24,
    retarget_steps = 300,
    retarget_lr = 0.05,
    retarget_smooth_weight = 0.12,
    device: torch.device | str = 'auto'
) -> list[RetargetedClip]:
    extractor = None
    clips = []

    video_iter = tqdm(video_paths, desc = 'Videos -> WiLoR -> RUKA-v2', unit = 'video') if len(video_paths) > 1 else video_paths

    for vp in video_iter:
        key = video_cache_key(vp, hand_side, mirror_left_to_right, frame_stride, smooth_sigma)
        if exists(max_frames):
            key = f'{key}_max{max_frames}'

        wilor_npz = cache_dir / 'wilor' / f'{key}.npz'
        ret_npz = cache_dir / 'retarget' / f'{key}_ruka_s{retarget_steps}.npz'

        if wilor_npz.exists():
            wilor_data = dict(np.load(wilor_npz, allow_pickle = False))
            tqdm.write(f'[cache] loaded WiLoR keypoints for {vp.name} ({len(wilor_data["detected"])} frames)')
        else:
            if not exists(extractor):
                extractor = WiLoRVideoExtractor(
                    device = device,
                    cache_dir = wilor_cache_dir,
                    hand_conf = hand_conf,
                    batch_size = wilor_batch_size,
                    use_fp16 = use_fp16
                )
            try:
                wilor_data = extractor.extract_video(
                    vp,
                    hand_side = hand_side,
                    mirror_left_to_right = mirror_left_to_right,
                    max_frames = max_frames,
                    frame_stride = frame_stride,
                    smooth_sigma = smooth_sigma,
                    cache_path = wilor_npz
                )
            except AssertionError as err:
                tqdm.write(f'[skip] {vp.name}: {err}')
                continue

        det = wilor_data['detected'].astype(bool)
        if float(det.mean()) < min_detect_frac or len(det) < min_clip_frames:
            tqdm.write(f'[skip] {vp.name}: det_frac={det.mean():.2f} or frames={len(det)} below threshold')
            continue

        ret = retarget_keypoints_to_ruka(
            model,
            wilor_data['keypoints_3d_canonical'],
            mano_rest_joints = wilor_data.get('mano_rest_joints'),
            fps = float(wilor_data['fps']),
            retarget_steps = retarget_steps,
            retarget_lr = retarget_lr,
            retarget_smooth_weight = retarget_smooth_weight,
            device = 'cpu',
            cache_path = ret_npz
        )

        clips.append(RetargetedClip(
            name = vp.stem,
            video_path = vp,
            qpos = ret['qpos'],
            qvel = ret['qvel'],
            tips = ret['tips'],
            kp2d = wilor_data['keypoints_2d'],
            bboxes = wilor_data['bboxes'],
            detected = det,
            fps = float(wilor_data['fps']),
            mean_bone_cos = float(ret['mean_bone_cos'])
        ))

    assert len(clips) > 0, 'no valid hand clips extracted; check --videos or --hand_side / --hand_conf'
    return clips

# stage 2: SuperMimic training

def train(
    videos: str | None = None,
    eval_videos: str | None = None,
    out_dir = './results_video_ruka',
    cache_dir: str | None = None,
    wilor_cache_dir = str(DEFAULT_WILOR_CACHE),
    extract_only = False,
    seed = 42,
    device = 'auto',
    hand_side = 'auto',
    mirror_left_to_right = True,
    hand_conf = 0.3,
    wilor_batch_size = 16,
    use_fp16: bool | None = None,
    frame_stride = 1,
    max_frames: int | None = None,
    smooth_sigma = 0.8,
    min_detect_frac = 0.4,
    min_clip_frames = 24,
    actuator_gear = 0.32,
    joint_damping = 0.015,
    joint_armature = 0.002,
    retarget_steps = 300,
    retarget_lr = 0.05,
    retarget_smooth_weight = 0.12,
    split_frac = 0.75,
    num_iterations = 60,
    num_envs = 16,
    env_horizon = 96,
    rsi_pos_noise = 0.03,
    rsi_vel_scale_min = 0.5,
    warmup_steps = 128,
    warmup_wm_updates = 300,
    collect_steps = 16,
    buffer_capacity = 64_000,
    action_noise_start = 0.08,
    action_noise_end = 0.02,
    obs_window = 2,
    action_window = 1,
    goal_window = 8,
    actor_dim_hidden = 256,
    actor_depth = 3,
    wm_dim_hiddens = (512, 512, 512),
    critic_dim_hiddens = (256, 256),
    num_explorative_rollouts = 2,
    dim_explorative_latent = 4,
    explorative_latent_scale_start = 0.25,
    explorative_latent_scale_end = 0.03,
    joint_reward_std = 0.25,
    joint_reward_weight = 2.0,
    tip_reward_std = 0.018,
    tip_reward_weight = 3.0,
    joint_limit_margin = 0.02,
    joint_limit_weight = -0.5,
    action_smoothness_weight = -0.01,
    batch_size = 256,
    wm_horizon = 8,
    wm_rollout_loss_decay = 0.8,
    wm_state_noise_scale = 0.005,
    imag_horizon = 16,
    wm_updates = 20,
    policy_updates = 6,
    critic_updates = 4,
    wm_lr = 6e-4,
    wm_lr_end = 1e-4,
    wm_weight_decay = 1e-2,
    actor_lr = 4e-4,
    actor_lr_end = 3e-5,
    critic_lr = 3e-4,
    weight_decay = 1e-5,
    grad_clip_norm = 1.0,
    actor_grad_clip_value = 0.1,
    ema_actor_decay = 0.96,
    critic_ema_decay = 0.99,
    discount_factor = 0.99,
    gae_lam = 0.95,
    eval_every = 4,
    use_critic = True,
    save_video = True,
    open_video = True
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = select_device() if device == 'auto' else torch.device(device)

    out_path = Path(out_dir)
    out_path.mkdir(parents = True, exist_ok = True)
    cache_root = Path(default(cache_dir, str(out_path / 'cache')))

    model, _, default_vid_path = build_ruka_model(
        cache_root,
        actuator_gear = actuator_gear,
        joint_damping = joint_damping,
        joint_armature = joint_armature
    )

    train_video_paths = resolve_video_paths(default(videos, str(default_vid_path)))
    assert len(train_video_paths) > 0, f'no video files found matching: {videos}'

    extract_kwargs = dict(
        wilor_cache_dir = Path(wilor_cache_dir),
        hand_side = hand_side,
        mirror_left_to_right = mirror_left_to_right,
        hand_conf = hand_conf,
        wilor_batch_size = wilor_batch_size,
        use_fp16 = use_fp16,
        frame_stride = frame_stride,
        max_frames = max_frames,
        smooth_sigma = smooth_sigma,
        min_detect_frac = min_detect_frac,
        min_clip_frames = min_clip_frames,
        retarget_steps = retarget_steps,
        retarget_lr = retarget_lr,
        retarget_smooth_weight = retarget_smooth_weight,
        device = dev
    )

    print(f'[pipeline] processing {len(train_video_paths)} video(s) -> WiLoR -> RUKA-v2 ({dev})', flush = True)
    raw_clips = extract_and_retarget_videos(train_video_paths, model, cache_root, **extract_kwargs)

    manifest = dict(
        videos = [
            dict(name = c.name, path = str(c.video_path), frames = c.num_frames, fps = c.fps, detect_frac = float(c.detected.mean()), mean_bone_cos = c.mean_bone_cos)
            for c in raw_clips
        ]
    )
    (out_path / 'manifest.json').write_text(json.dumps(manifest, indent = 2))

    if extract_only:
        print(f'[extract_only] cached {len(raw_clips)} retargeted clip(s) under {cache_root}', flush = True)
        return manifest

    if exists(eval_videos):
        train_clips = raw_clips
        eval_clips = extract_and_retarget_videos(resolve_video_paths(eval_videos), model, cache_root, **extract_kwargs)
    else:
        train_clips, eval_clips = [], []
        for c in raw_clips:
            split = int(c.num_frames * split_frac)
            if split >= 16 and (c.num_frames - split) >= 16:
                train_clips.append(c.slice(0, split, '_train'))
                eval_clips.append(c.slice(split, c.num_frames, '_eval'))
            else:
                train_clips.append(c)
                eval_clips.append(c)

    nq = model.nq
    dim_state = 2 * nq
    mean, std = norm_stats(
        np.concatenate([c.qpos for c in train_clips], axis = 0),
        np.concatenate([c.qvel for c in train_clips], axis = 0)
    )

    train_envs = MultiClipRukaEnvs(
        model, train_clips, mean, std, dev,
        num_envs = num_envs, horizon = env_horizon, goal_window = goal_window,
        rsi_pos_noise = rsi_pos_noise, rsi_vel_scale_min = rsi_vel_scale_min
    )

    # models

    active_latent_dim = dim_explorative_latent if num_explorative_rollouts > 1 else 0

    actor = TrackingActor(
        dim_state, nq, nq,
        obs_window = obs_window, action_window = action_window, goal_window = goal_window,
        dim_hidden = actor_dim_hidden, depth = actor_depth, dim_latent = active_latent_dim
    ).to(dev)
    ema_actor = EMA(actor, beta = ema_actor_decay, include_online_model = False, update_after_step = 0, update_every = 1).to(dev)

    world_model = WorldModel(
        dim_state = dim_state, dim_action = nq, dim_sim_context = 0,
        dim_hiddens = wm_dim_hiddens, activation = SiLU(), normed_mlp = True, pred_terminal = False,
        rollout_loss_decay = wm_rollout_loss_decay, state_noise_scale = wm_state_noise_scale
    ).to(dev)

    critic = Critic(
        dim_state = dim_state, dim_goal = nq, dim_sim_context = 0,
        dim_hiddens = critic_dim_hiddens, activation = SiLU(), normed_mlp = True
    ).to(dev) if use_critic else None

    reward_fn = make_reward(
        model, as_tensor(mean, device = dev), as_tensor(std, device = dev),
        joint_std = joint_reward_std, joint_weight = joint_reward_weight,
        tip_std = tip_reward_std, tip_weight = tip_reward_weight,
        joint_limit_margin = joint_limit_margin, joint_limit_weight = joint_limit_weight,
        action_smoothness_weight = action_smoothness_weight
    ).to(dev)
    raw_reward_fn = make_reward(model).to(dev)

    supermimic = SuperMimic(
        actor = actor, world_model = world_model, critic = critic,
        use_ema_critic = use_critic, critic_ema_decay = critic_ema_decay,
        obs_history = actor.obs_history, action_history = actor.action_history, goal_window = actor.goal_window,
        reward_fn = reward_fn, discount_factor = discount_factor,
        num_explorative_rollouts = num_explorative_rollouts,
        dim_explorative_latent = active_latent_dim,
        explorative_latent_scale = explorative_latent_scale_start if active_latent_dim > 0 else 0.
    ).to(dev)

    # optimizers & replay buffer

    wm_trainer = WorldModelTrainer(
        world_model,
        lr = wm_lr,
        weight_decay = wm_weight_decay,
        lr_end = wm_lr_end,
        total_steps = warmup_wm_updates + num_iterations * wm_updates,
        max_grad_norm = grad_clip_norm
    )
    actor_opt = AdamW(actor.parameters(), lr = actor_lr, betas = (0.9, 0.95), weight_decay = weight_decay)
    actor_sched = CosineAnnealingLR(actor_opt, T_max = max(1, num_iterations * policy_updates), eta_min = actor_lr_end)
    critic_opt = AdamW(critic.parameters(), lr = critic_lr, weight_decay = weight_decay) if use_critic else None

    buffer = StreamReplayBuffer(
        num_streams = train_envs.num_envs,
        capacity = buffer_capacity,
        fields = dict(state = ('float', dim_state), action = ('float', nq), next_state = ('float', dim_state), frame = 'int')
    )

    caches = (None, actor.action_history.init_cache(train_envs.num_envs, device = dev))
    total_steps = 0
    history = []
    best_track = -float('inf')
    start_time = time.time()

    def collect(steps: int, noise = 0., random = False):
        nonlocal caches, total_steps

        with temp_eval(actor), torch.no_grad():
            for _ in range(steps):
                norm_states = train_envs.normalize()
                frames = train_envs.frames.copy()

                act, caches = actor.step_policy(
                    as_tensor(norm_states, device = dev), train_envs.goals(),
                    caches, noise = noise, random = random
                )
                act_np = act.cpu().numpy()
                next_states, dones = train_envs.step(act_np)
                norm_next = train_envs.normalize(next_states)

                for i in range(train_envs.num_envs):
                    buffer.store_step(i, state = norm_states[i], action = act_np[i], next_state = norm_next[i], frame = int(frames[i]))
                    if dones[i]:
                        buffer.end_episode(i)

                total_steps += train_envs.num_envs

                if dones.any():
                    done_t = as_tensor(dones, device = dev)
                    caches = (actor.obs_history.reset(caches[0], done_t), actor.action_history.reset(caches[1], done_t))

    def log_eval(iteration: int, wm_loss: float) -> dict:
        with temp_eval(ema_actor.ema_model):
            metrics = evaluate_clips(model, eval_clips, mean, std, ema_actor.ema_model, raw_reward_fn, dev, goal_window = goal_window)

        history.append((total_steps, metrics['track'], metrics['tip_mm'], metrics['q_rmse']))
        tqdm.write(
            f'[Video->WiLoR->SuperMimic] iter {iteration:2d} | steps {total_steps:5d} | wm {wm_loss:.5f} | '
            f'track {metrics["track"]:.3f} | q_rmse {metrics["q_rmse"]:.3f} rad | '
            f'tips {metrics["tip_mm"]:5.1f} mm | {time.time() - start_time:.1f}s'
        )
        return metrics

    # warmup & training loop

    tqdm.write(
        f'using device: {dev} | train: {len(train_clips)} clip(s) ({sum(c.num_frames for c in train_clips)} frames) | '
        f'eval: {len(eval_clips)} clip(s) ({sum(c.num_frames for c in eval_clips)} frames)'
    )

    with tqdm(total = warmup_steps, desc = 'Warmup collect (random)', unit = 'step', leave = False) as pbar:
        for _ in range(warmup_steps):
            collect(1, random = True)
            pbar.update(1)

    with tqdm(total = 1, desc = f'Warmup world model ({warmup_wm_updates} updates)', bar_format = '{desc} | elapsed {elapsed}', leave = False):
        init_wm_loss = wm_trainer.fit(buffer, warmup_wm_updates, batch_size = batch_size, horizon = wm_horizon)

    last_metrics = log_eval(0, init_wm_loss)
    ckpt_path = out_path / 'supermimic_video_ruka_actor.pt'

    pbar = tqdm(range(1, num_iterations + 1), desc = 'Train SuperMimic policy', unit = 'iter')
    pbar.set_postfix(wm = f'{init_wm_loss:.4f}', track = f'{last_metrics["track"]:.3f}', tips = f'{last_metrics["tip_mm"]:.1f}mm')

    for iteration in pbar:
        frac = (iteration - 1) / max(1, num_iterations - 1)
        cur_noise = action_noise_start + (action_noise_end - action_noise_start) * frac

        collect(collect_steps, noise = cur_noise)
        wm_loss = wm_trainer.fit(buffer, wm_updates, batch_size = batch_size, horizon = wm_horizon)

        actor.train()
        latent_scale = cosine_anneal(explorative_latent_scale_start, explorative_latent_scale_end, frac) if active_latent_dim > 0 else 0.

        for _ in range(policy_updates):
            seed_batch = buffer.sample(batch_size, horizon = 2, to_named_tuple = ('state', 'action', 'frame'), device = dev)
            starts = torch.minimum(seed_batch.frame[:, -1].long() + 1, train_envs.frame_clip_end[seed_batch.frame[:, -1].long()])

            goals = gather_clip_seq(train_envs.refs, train_envs.frame_clip_end, starts, imag_horizon + goal_window)
            refs = dict(
                joint_pos = gather_clip_seq(train_envs.refs, train_envs.frame_clip_end, starts, imag_horizon),
                body_pos = gather_clip_seq(train_envs.tips, train_envs.frame_clip_end, starts, imag_horizon)
            )
            critic_goals = goals[:, :imag_horizon + 1]

            rollout = supermimic(
                seed_batch.state[:, -1],
                actor_goals = goals,
                references = refs,
                past_obs = seed_batch.state[:, :-1],
                past_actions = seed_batch.action[:, :-1],
                num_rollout_timesteps = imag_horizon,
                explorative_latent_scale = latent_scale
            )

            loss_kwargs = dict(final_state = rollout.states[:, -1], final_goal = critic_goals[:, -1]) if use_critic else dict()
            step_optimizer(actor_opt, supermimic.actor_loss(rollout.rewards, **loss_kwargs), actor.parameters(), max_norm = grad_clip_norm, clip_value = actor_grad_clip_value)
            actor_sched.step()
            ema_actor.update()

            if use_critic:
                for _ in range(critic_updates):
                    critic_loss = supermimic.critic_loss(rollout.states, rollout.rewards, goals = critic_goals, lam = gae_lam)
                    step_optimizer(critic_opt, critic_loss, critic.parameters(), max_norm = grad_clip_norm)
                    supermimic.update_ema()

        if iteration % eval_every == 0 or iteration == num_iterations:
            last_metrics = log_eval(iteration, wm_loss)
            if last_metrics['track'] > best_track:
                best_track = last_metrics['track']
                torch.save(
                    dict(
                        actor_state_dict = ema_actor.ema_model.state_dict(),
                        mean = mean, std = std, nq = nq,
                        obs_window = obs_window, action_window = action_window, goal_window = goal_window,
                        actor_dim_hidden = actor_dim_hidden, actor_depth = actor_depth, dim_latent = active_latent_dim
                    ),
                    ckpt_path
                )

        pbar.set_postfix(wm = f'{wm_loss:.4f}', track = f'{last_metrics["track"]:.3f}', tips = f'{last_metrics["tip_mm"]:.1f}mm')

    if ckpt_path.exists():
        saved = torch.load(ckpt_path, map_location = dev, weights_only = False)
        ema_actor.ema_model.load_state_dict(saved['actor_state_dict'])

    with temp_eval(ema_actor.ema_model):
        final = evaluate_clips(model, eval_clips, mean, std, ema_actor.ema_model, raw_reward_fn, dev, goal_window = goal_window)

    if save_video:
        save_curves(
            out_path / 'convergence.png',
            'Video -> WiLoR (Imperial) -> RUKA-v2 SuperMimic Policy (Held-Out)',
            [('WiLoR -> SuperMimic', '#1d4ed8', '-', history, final)]
        )
        all_reel, clip_stems = [], []
        render_pairs = list(zip(eval_clips, final['per_clip']))
        render_iter = tqdm(render_pairs, desc = 'Render eval comparison clips', unit = 'clip') if len(render_pairs) > 1 else render_pairs
        for clip, res in render_iter:
            stem = 'video_wilor_vs_ruka_supermimic' if len(eval_clips) == 1 else f'clip_{clip.name}'
            frames = render_wilor_comparison_frames(model, clip, res['qpos'], res, frame_stride = frame_stride)
            write_video_and_webp(frames, out_path / stem, fps = max(1, int(round(clip.fps))))
            all_reel.extend(frames)
            clip_stems.append(stem)
        if len(eval_clips) > 1 and all_reel:
            write_video_and_webp(all_reel, out_path / 'video_wilor_vs_ruka_supermimic', fps = max(1, int(round(eval_clips[0].fps))))
        report = write_html_report(out_path, clip_stems, final)
        if open_video:
            webbrowser.open(report.resolve().as_uri())

    summary = dict(
        manifest = manifest,
        history = history,
        final = dict(
            track = final['track'],
            q_rmse = final['q_rmse'],
            tip_mm = final['tip_mm'],
            per_clip = [{k: v for k, v in r.items() if k != 'qpos'} for r in final['per_clip']]
        )
    )
    (out_path / 'metrics.json').write_text(json.dumps(summary, indent = 2))
    print(f'[final held-out] track={final["track"]:.3f} | q_rmse={final["q_rmse"]:.3f} rad | tips={final["tip_mm"]:.1f} mm -> {out_path}', flush = True)
    return summary

def main(
    videos: str | None = None,
    eval_videos: str | None = None,
    out_dir = './results_video_ruka',
    cache_dir: str | None = None,
    hand_side = 'auto',
    num_iterations = 60,
    extract_only = False,
    open_video = True,
    **kwargs
):
    train(
        videos = videos,
        eval_videos = eval_videos,
        out_dir = out_dir,
        cache_dir = cache_dir,
        hand_side = hand_side,
        num_iterations = num_iterations,
        extract_only = extract_only,
        open_video = open_video,
        **kwargs
    )

if __name__ == '__main__':
    fire.Fire(main)
