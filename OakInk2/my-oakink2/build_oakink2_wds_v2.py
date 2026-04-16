#!/usr/bin/env python3
"""
Build OakInk2 lowdim WebDataset shards directly from OakInk2 MANO npz files.

Each sample corresponds to one frame and contains:
- image.jpg
- lowdim.npy
- meta.json

Usage:
python OakInk2/my-oakink2/build_oakink2_wds_v2.py \
    --data_root /share_data/guantianrui/datasets/OakInk-v2/ \
    --mano_dir /share_data/guantianrui/datasets/OakInk-v2/Mano_Poses \
    --output /share_data/zhangtingrui/datasets/oakink2_no_resize/oakink2 \
    --use_full_pose \
    --no_resize
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import tarfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
VIS_DIR = REPO_ROOT / "vis"
if str(VIS_DIR) not in sys.path:
    sys.path.insert(0, str(VIS_DIR))

from mano_render import (  # type: ignore
    generate_mano_mesh,
    get_cached_mano_layers,
    parse_intrinsics,
    project_points,
    rot6_to_rotmat,
    rotmat_to_axisangle,
)


DEFAULT_CAMERA_SERIAL = "104422070969"
OAKINK2_ORIGINAL_WIDTH = 848
OAKINK2_ORIGINAL_HEIGHT = 480
LOWDIM_DIM = 148
HAND_POSE_DIM = 45
STATE_HAND_DIM = HAND_POSE_DIM * 2
STATE_WRIST_DIM = 18
SHAPE_DIM_PER_HAND = 10
STATE_SHAPE_DIM = SHAPE_DIM_PER_HAND * 2
EXTRINSIC_DIM = 16
INTRINSIC_DIM = 4


def sanitize_key(text: str) -> str:
    return "".join(char if char.isalnum() or char in ("-", "_") else "_" for char in str(text))


def make_npy_bytes(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, np.asarray(array), allow_pickle=False)
    return buffer.getvalue()


def make_json_bytes(payload: Dict) -> bytes:
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def make_jpeg_bytes(image_rgb: np.ndarray) -> bytes:
    image_rgb = np.asarray(image_rgb)
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"Expected RGB image with shape [H, W, 3], got {image_rgb.shape}")
    if image_rgb.dtype != np.uint8:
        image_rgb = image_rgb.astype(np.uint8)
    ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError("Failed to encode image as JPEG")
    return encoded.tobytes()


def normalize_output_pattern(output: str) -> str:
    if "%" in output:
        parent = os.path.dirname(output)
        if parent:
            os.makedirs(parent, exist_ok=True)
        return output
    if output.endswith(os.sep) or os.path.isdir(output):
        os.makedirs(output, exist_ok=True)
        return os.path.join(output, "shard-%06d.tar")
    if output.endswith(".tar"):
        parent = os.path.dirname(output)
        if parent:
            os.makedirs(parent, exist_ok=True)
        return output[:-4] + "-%06d.tar"
    parent = os.path.dirname(output)
    if parent:
        os.makedirs(parent, exist_ok=True)
    return output + "-%06d.tar"


def extract_images_from_tar(
    tar_path: str,
    episode_name: str,
    T: int,
    img_size: int = 384,
    no_resize: bool = False,
) -> np.ndarray:
    """Extract RGB frames from an OakInk2 tar file and align to length T."""
    fallback_height = OAKINK2_ORIGINAL_HEIGHT if no_resize else img_size
    fallback_width = OAKINK2_ORIGINAL_WIDTH if no_resize else img_size
    images = np.zeros((T, fallback_height, fallback_width, 3), dtype=np.uint8)

    try:
        with tarfile.open(tar_path, "r") as tar:
            members = [member for member in tar.getmembers() if member.isfile()]

            serial_to_members: Dict[str, List[tarfile.TarInfo]] = {}
            for member in members:
                name = member.name
                if episode_name not in name:
                    continue
                filename = os.path.basename(name)
                ext = os.path.splitext(filename)[1].lower()
                if ext not in (".png", ".jpg", ".jpeg"):
                    continue
                try:
                    rel = name.split(episode_name, 1)[1].lstrip("/")
                    serial_id = rel.split("/", 1)[0] if "/" in rel else None
                except Exception:
                    serial_id = None
                if not serial_id:
                    continue
                serial_to_members.setdefault(serial_id, []).append(member)

            if not serial_to_members:
                print(f"Found 0 images for episode {episode_name} (no serial dirs detected)")
                return images

            if DEFAULT_CAMERA_SERIAL not in serial_to_members:
                print(
                    f"Camera serial {DEFAULT_CAMERA_SERIAL} not found for episode {episode_name}. "
                    f"Available: {sorted(serial_to_members.keys())}"
                )
                return images

            episode_members = serial_to_members[DEFAULT_CAMERA_SERIAL]
            pairs: List[Tuple[int, tarfile.TarInfo]] = []
            for member in episode_members:
                filename = os.path.basename(member.name)
                try:
                    frame_id = int(os.path.splitext(filename)[0])
                except ValueError:
                    continue
                pairs.append((frame_id, member))
            pairs.sort(key=lambda item: item[0])

            print(
                f"Found {len(pairs)} images for episode {episode_name} with serial {DEFAULT_CAMERA_SERIAL}"
            )

            loaded_frames: List[np.ndarray] = []
            for _, member in pairs[:T]:
                try:
                    extracted = tar.extractfile(member)
                    if extracted is None:
                        continue
                    img_data = extracted.read()
                    img = Image.open(io.BytesIO(img_data)).convert("RGB")
                    if no_resize:
                        frame = np.array(img, dtype=np.uint8)
                    else:
                        frame = np.array(
                            img.resize((img_size, img_size), Image.LANCZOS),
                            dtype=np.uint8,
                        )
                    loaded_frames.append(frame)
                except Exception as exc:
                    print(f"Error loading image {member.name}: {exc}")
                    continue

            if loaded_frames:
                frame_height, frame_width = loaded_frames[0].shape[:2]
                images = np.zeros((T, frame_height, frame_width, 3), dtype=np.uint8)
                for i, frame in enumerate(loaded_frames):
                    if frame.shape[:2] != (frame_height, frame_width):
                        raise ValueError(
                            f"Inconsistent frame shape in {tar_path}: "
                            f"expected {(frame_height, frame_width)}, got {frame.shape[:2]}"
                        )
                    images[i] = frame

                if len(loaded_frames) < T:
                    last_valid_idx = len(loaded_frames) - 1
                    for i in range(len(loaded_frames), T):
                        images[i] = images[last_valid_idx]

    except Exception as exc:
        print(f"Error processing tar file {tar_path}: {exc}")

    return images


def scale_intrinsics(intrinsics: np.ndarray, original_size: Tuple[int, int], target_size: int) -> np.ndarray:
    original_width, original_height = original_size
    scale_x = target_size / original_width
    scale_y = target_size / original_height

    scaled_intrinsics = np.asarray(intrinsics, dtype=np.float32).copy()
    scaled_intrinsics[:, 0] *= scale_x
    scaled_intrinsics[:, 1] *= scale_y
    scaled_intrinsics[:, 2] *= scale_x
    scaled_intrinsics[:, 3] *= scale_y
    return scaled_intrinsics


def load_mano_data(mano_file: str) -> Dict[str, np.ndarray]:
    data = np.load(mano_file)
    return {
        "global_rots": data["global_rots"],
        "pose_coeffs": data["pose_coeffs"],
        "trans": data["trans"],
        "betas": data["betas"],
        "extrinsics": data["extrinsics"],
        "intrinsics": data["intrinsics"],
        "frame_ids": data["frame_ids"],
    }


def axis_angle_to_rotmat(axis_angle: np.ndarray) -> np.ndarray:
    aa = np.asarray(axis_angle, dtype=np.float32)
    angle = float(np.linalg.norm(aa))
    if angle < 1e-8:
        return np.eye(3, dtype=np.float32)
    axis = aa / angle
    x, y, z = float(axis[0]), float(axis[1]), float(axis[2])
    c = np.cos(angle)
    s = np.sin(angle)
    C = 1.0 - c
    return np.array(
        [
            [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
        ],
        dtype=np.float32,
    )


def rotation_matrix_to_6d(rot_matrix: np.ndarray) -> np.ndarray:
    R = np.asarray(rot_matrix, dtype=np.float32)
    return np.concatenate([R[:, 0], R[:, 1]], axis=0).astype(np.float32)


def normalize_mano_pose_to_45d(pose_coeff: np.ndarray) -> np.ndarray:
    pose = np.asarray(pose_coeff, dtype=np.float32).reshape(-1)
    if pose.shape[0] == HAND_POSE_DIM:
        return pose
    if pose.shape[0] == 15:
        out = np.zeros((HAND_POSE_DIM,), dtype=np.float32)
        out[:15] = pose
        return out
    raise ValueError(f"Unsupported MANO pose_coeff dimension: {pose.shape[0]}")


def normalize_pose_sequence_to_45d(pose_coeffs: np.ndarray) -> np.ndarray:
    pose_coeffs = np.asarray(pose_coeffs, dtype=np.float32)
    return np.stack([normalize_mano_pose_to_45d(row) for row in pose_coeffs], axis=0)


def normalize_shape_sequence(
    betas: np.ndarray, num_frames: int, hand_name: str, episode_name: str
) -> np.ndarray:
    shape = np.asarray(betas, dtype=np.float32)
    if shape.ndim == 1:
        if shape.shape[0] != SHAPE_DIM_PER_HAND:
            raise ValueError(
                f"Invalid {hand_name} betas for episode {episode_name}: "
                f"expected ({SHAPE_DIM_PER_HAND},), got {shape.shape}"
            )
        return np.repeat(shape[None, :], num_frames, axis=0)

    if shape.ndim == 2:
        if shape.shape == (1, SHAPE_DIM_PER_HAND):
            return np.repeat(shape, num_frames, axis=0)
        if shape.shape == (num_frames, SHAPE_DIM_PER_HAND):
            return shape.astype(np.float32, copy=False)

    raise ValueError(
        f"Unsupported {hand_name} betas shape for episode {episode_name}: "
        f"expected ({SHAPE_DIM_PER_HAND},), (1, {SHAPE_DIM_PER_HAND}), or "
        f"({num_frames}, {SHAPE_DIM_PER_HAND}), got {shape.shape}"
    )


def compute_joint_visibility_stats(
    side: str,
    pose: np.ndarray,
    translation: np.ndarray,
    rotation_6d: np.ndarray,
    shape: np.ndarray,
    extrinsic: np.ndarray,
    intrinsic: np.ndarray,
    image_shape: Tuple[int, int, int],
    mano_layers,
) -> Tuple[int, int]:
    rotmat = rot6_to_rotmat(np.asarray(rotation_6d, dtype=np.float32))
    axis_angle = rotmat_to_axisangle(rotmat)
    _, joints_world = generate_mano_mesh(
        mano_layers[side],
        np.asarray(pose, dtype=np.float32),
        axis_angle,
        np.asarray(translation, dtype=np.float32),
        np.asarray(shape, dtype=np.float32),
    )
    if joints_world is None:
        raise ValueError(f"MANO joints are unavailable for side={side}")

    extrinsic_arr = np.asarray(extrinsic, dtype=np.float32)
    extrinsic_4x4 = extrinsic_arr.reshape(4, 4) if extrinsic_arr.shape == (16,) else extrinsic_arr
    if extrinsic_4x4.shape != (4, 4):
        raise ValueError(f"Invalid extrinsic shape: {extrinsic_arr.shape}")

    parsed_intrinsic = parse_intrinsics(intrinsic)
    if parsed_intrinsic is None:
        raise ValueError(f"Invalid intrinsic shape: {np.asarray(intrinsic).shape}")
    fx, fy, cx, cy = parsed_intrinsic

    R_wc = extrinsic_4x4[:3, :3]
    t_wc = extrinsic_4x4[:3, 3]
    joints_cam = (R_wc @ joints_world.T).T + t_wc.reshape(1, 3)
    uv = project_points(joints_cam, fx, fy, cx, cy)

    image_height, image_width = image_shape[:2]
    visible = (
        (joints_cam[:, 2] > 1e-6)
        & (uv[:, 0] >= 0)
        & (uv[:, 0] < image_width)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < image_height)
    )
    visible_count = int(np.count_nonzero(visible))
    invisible_count = int(np.count_nonzero(~visible))
    return visible_count, invisible_count


def compute_frame_visibility_and_presence(
    left_pose: np.ndarray,
    right_pose: np.ndarray,
    left_wrist: np.ndarray,
    right_wrist: np.ndarray,
    left_shape: np.ndarray,
    right_shape: np.ndarray,
    extrinsics: np.ndarray,
    intrinsics: np.ndarray,
    image_shape: Tuple[int, int, int],
    mano_layers,
    visibility_threshold: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Use MANO projection instead of annotation data."""
    num_frames = int(np.asarray(left_pose).shape[0])
    presence = np.zeros((num_frames,), dtype=np.int8)
    left_visible_counts = np.zeros((num_frames,), dtype=np.int16)
    right_visible_counts = np.zeros((num_frames,), dtype=np.int16)

    for idx in range(num_frames):
        left_visible, left_invisible = compute_joint_visibility_stats(
            side="left",
            pose=left_pose[idx],
            translation=left_wrist[idx, :3],
            rotation_6d=left_wrist[idx, 3:],
            shape=left_shape[idx],
            extrinsic=extrinsics[idx],
            intrinsic=intrinsics[idx],
            image_shape=image_shape,
            mano_layers=mano_layers,
        )
        right_visible, right_invisible = compute_joint_visibility_stats(
            side="right",
            pose=right_pose[idx],
            translation=right_wrist[idx, :3],
            rotation_6d=right_wrist[idx, 3:],
            shape=right_shape[idx],
            extrinsic=extrinsics[idx],
            intrinsic=intrinsics[idx],
            image_shape=image_shape,
            mano_layers=mano_layers,
        )
        left_visible_counts[idx] = left_visible
        right_visible_counts[idx] = right_visible
        left_present = left_invisible < visibility_threshold
        right_present = right_invisible < visibility_threshold
        presence[idx] = (1 if left_present else 0) + (2 if right_present else 0)

    return presence, left_visible_counts, right_visible_counts


def apply_presence_mask(
    state_hand: np.ndarray, state_wrist: np.ndarray, presence: int
) -> Tuple[np.ndarray, np.ndarray]:
    masked_hand = np.asarray(state_hand, dtype=np.float32).reshape(STATE_HAND_DIM).copy()
    masked_wrist = np.asarray(state_wrist, dtype=np.float32).reshape(STATE_WRIST_DIM).copy()

    if presence == 1:
        masked_hand[45:90] = 0.0
        masked_wrist[3:6] = 0.0
        masked_wrist[12:18] = 0.0
    elif presence == 2:
        masked_hand[0:45] = 0.0
        masked_wrist[0:3] = 0.0
        masked_wrist[6:12] = 0.0
    elif presence == 0:
        masked_hand[:] = 0.0
        masked_wrist[:] = 0.0
    elif presence == 3:
        pass
    else:
        raise ValueError(f"presence must be 0/1/2/3, got {presence}")

    return masked_hand, masked_wrist


def build_lowdim_vector(
    state_hand: np.ndarray,
    state_wrist: np.ndarray,
    state_shape: np.ndarray,
    extrinsic: np.ndarray,
    intrinsic: np.ndarray,
    presence: int,
) -> np.ndarray:
    masked_hand, masked_wrist = apply_presence_mask(state_hand, state_wrist, presence)
    lowdim = np.concatenate(
        [
            masked_wrist.astype(np.float32, copy=False),
            masked_hand.astype(np.float32, copy=False),
            np.asarray(state_shape, dtype=np.float32).reshape(STATE_SHAPE_DIM),
            np.asarray(extrinsic, dtype=np.float32).reshape(EXTRINSIC_DIM),
            np.asarray(intrinsic, dtype=np.float32).reshape(INTRINSIC_DIM),
        ],
        axis=0,
    ).astype(np.float32, copy=False)
    if lowdim.shape != (LOWDIM_DIM,):
        raise ValueError(f"Invalid lowdim shape: expected ({LOWDIM_DIM},), got {lowdim.shape}")
    return lowdim


def find_episode_tar_file(tar_files: Sequence[Path], episode_name: str) -> Optional[Path]:
    for tar_path in tar_files:
        if tar_path.stem == episode_name:
            return tar_path
    for tar_path in tar_files:
        if episode_name in tar_path.stem:
            return tar_path
    return None


def build_episode_index(dataset_root: str, mano_dir: str, suffix: str) -> List[Dict[str, object]]:
    data_dir = os.path.join(dataset_root, "data")
    tar_files = list(Path(data_dir).glob("*.tar"))
    left_files = sorted(Path(mano_dir).glob(f"*_left_{suffix}.npz"))

    print(f"Found {len(left_files)} left hand files")

    episodes: List[Dict[str, object]] = []
    for left_file in left_files:
        episode_name = left_file.stem.replace(f"_left_{suffix}", "")
        right_file = Path(mano_dir) / f"{episode_name}_right_{suffix}.npz"
        if not right_file.exists():
            print(f"Warning: No right hand file for episode {episode_name}")
            continue

        tar_file = find_episode_tar_file(tar_files, episode_name)
        if tar_file is None:
            print(f"Warning: No tar file found for episode {episode_name}")
            continue

        episodes.append(
            {
                "name": episode_name,
                "left_mano": left_file,
                "right_mano": right_file,
                "tar_file": tar_file,
            }
        )

    return episodes


def build_oakink2_lowdim_wds(
    dataset_root: str,
    mano_dir: str,
    output: str,
    use_pca: bool = True,
    img_size: int = 384,
    no_resize: bool = False,
    maxcount: int = 10000,
    visibility_threshold: int = 20,
) -> None:
    try:
        import webdataset as wds
    except ImportError as exc:
        raise ImportError("webdataset is required to build shards. Please install `webdataset`.") from exc

    print("Building OakInk2 lowdim WebDataset...")
    print(f"Dataset root: {dataset_root}")
    print(f"MANO data dir: {mano_dir}")
    print(f"Output: {output}")
    print(f"Use PCA input: {use_pca}")
    print(f"Resize images: {not no_resize}")
    print(f"Image size: {img_size}")
    print(f"Max samples per shard: {maxcount}")
    print(f"Visibility threshold: invisible joints >= {visibility_threshold}")

    mano_layers = get_cached_mano_layers()
    if mano_layers is None:
        raise RuntimeError(
            "MANO layers are unavailable. Please ensure manopth and MANO models are configured."
        )

    suffix = "pca" if use_pca else "full"
    episodes = build_episode_index(dataset_root, mano_dir, suffix)
    print(f"Processing {len(episodes)} complete episodes")
    if not episodes:
        print("No complete episodes found!")
        return

    output_pattern = normalize_output_pattern(output)
    print(f"Writing WebDataset shards to: {output_pattern}")

    total_written = 0
    with wds.ShardWriter(output_pattern, maxcount=maxcount) as sink:
        for episode_idx, ep in enumerate(episodes):
            ep_name = str(ep["name"])
            print(f"Processing episode {episode_idx + 1}/{len(episodes)}: {ep_name}")

            left_data = load_mano_data(str(ep["left_mano"]))
            right_data = load_mano_data(str(ep["right_mano"]))

            left_frame_ids = np.asarray(left_data["frame_ids"]).reshape(-1)
            right_frame_ids = np.asarray(right_data["frame_ids"]).reshape(-1)
            if left_frame_ids.shape[0] != right_frame_ids.shape[0]:
                raise ValueError(
                    f"Left/right frame count mismatch for episode {ep_name}: "
                    f"{left_frame_ids.shape[0]} vs {right_frame_ids.shape[0]}"
                )
            if not np.array_equal(left_frame_ids, right_frame_ids):
                raise ValueError(f"Left/right frame_ids mismatch for episode {ep_name}")

            T = int(left_frame_ids.shape[0])
            if T <= 0:
                print(f"  Skip {ep_name}: no frames")
                continue

            print(
                f"  MANO frame_ids range: {int(left_frame_ids[0])} - {int(left_frame_ids[-1])} "
                f"(total: {T} frames)"
            )

            left_pose = normalize_pose_sequence_to_45d(left_data["pose_coeffs"])
            right_pose = normalize_pose_sequence_to_45d(right_data["pose_coeffs"])
            state_hand = np.concatenate([left_pose, right_pose], axis=1).astype(np.float32)
            left_shape = normalize_shape_sequence(left_data["betas"], T, "left", ep_name)
            right_shape = normalize_shape_sequence(right_data["betas"], T, "right", ep_name)
            state_shape = np.concatenate([left_shape, right_shape], axis=1).astype(np.float32)

            left_wrist = np.zeros((T, 9), dtype=np.float32)
            right_wrist = np.zeros((T, 9), dtype=np.float32)
            for t in range(T):
                left_wrist[t, :3] = np.asarray(left_data["trans"][t], dtype=np.float32)
                left_wrist[t, 3:] = rotation_matrix_to_6d(
                    axis_angle_to_rotmat(left_data["global_rots"][t])
                )
                right_wrist[t, :3] = np.asarray(right_data["trans"][t], dtype=np.float32)
                right_wrist[t, 3:] = rotation_matrix_to_6d(
                    axis_angle_to_rotmat(right_data["global_rots"][t])
                )

            state_wrist = np.concatenate(
                [left_wrist[:, :3], right_wrist[:, :3], left_wrist[:, 3:], right_wrist[:, 3:]],
                axis=1,
            ).astype(np.float32)

            cam_extr_flat = np.asarray(left_data["extrinsics"], dtype=np.float32).reshape(T, EXTRINSIC_DIM)
            raw_intrinsics = np.asarray(left_data["intrinsics"], dtype=np.float32).reshape(T, INTRINSIC_DIM)
            if no_resize:
                cam_intr_flat = raw_intrinsics
            else:
                cam_intr_flat = scale_intrinsics(
                    raw_intrinsics,
                    original_size=(OAKINK2_ORIGINAL_WIDTH, OAKINK2_ORIGINAL_HEIGHT),
                    target_size=img_size,
                )

            images = extract_images_from_tar(
                str(ep["tar_file"]),
                ep_name,
                T,
                img_size=img_size,
                no_resize=no_resize,
            )
            presence_codes, left_visible_counts, right_visible_counts = compute_frame_visibility_and_presence(
                left_pose=left_pose,
                right_pose=right_pose,
                left_wrist=left_wrist,
                right_wrist=right_wrist,
                left_shape=left_shape,
                right_shape=right_shape,
                extrinsics=cam_extr_flat,
                intrinsics=cam_intr_flat,
                image_shape=tuple(int(x) for x in images.shape[1:]),
                mano_layers=mano_layers,
                visibility_threshold=visibility_threshold,
            )

            episode_written = 0
            key_prefix = sanitize_key(ep_name)
            for order_idx in range(T):
                frame_id = int(left_frame_ids[order_idx])
                presence = int(presence_codes[order_idx])
                image_height, image_width = images[order_idx].shape[:2]
                left_visible_joint_count = int(left_visible_counts[order_idx])
                right_visible_joint_count = int(right_visible_counts[order_idx])
                lowdim = build_lowdim_vector(
                    state_hand=state_hand[order_idx],
                    state_wrist=state_wrist[order_idx],
                    state_shape=state_shape[order_idx],
                    extrinsic=cam_extr_flat[order_idx],
                    intrinsic=cam_intr_flat[order_idx],
                    presence=presence,
                )

                sample_key = f"{key_prefix}_{frame_id:06d}"
                meta = {
                    "dataset_name": "oakink2",
                    "episode_name": ep_name,
                    "episode_idx": int(episode_idx),
                    "frame_idx": frame_id,
                    "presence": presence,
                    "h": int(image_height),
                    "w": int(image_width),
                    "left_visible_joint_count": left_visible_joint_count,
                    "right_visible_joint_count": right_visible_joint_count,
                    "visible_joint_count": left_visible_joint_count + right_visible_joint_count,
                    "frame_order_idx": int(order_idx),
                    "sample_key": sample_key,
                    "source_mano_suffix": suffix,
                }

                sink.write(
                    {
                        "__key__": sample_key,
                        "image.jpg": make_jpeg_bytes(images[order_idx]),
                        "lowdim.npy": make_npy_bytes(lowdim),
                        "meta.json": make_json_bytes(meta),
                    }
                )
                total_written += 1
                episode_written += 1

            print(f"  Wrote {episode_written} samples")

    print(f"Done. Episodes: {len(episodes)}, Total samples: {total_written}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build OakInk2 lowdim WebDataset shards")
    parser.add_argument(
        "--data_root",
        type=str,
        required=True,
        help="OakInk2 dataset root directory",
    )
    parser.add_argument(
        "--mano_dir",
        type=str,
        required=True,
        help="Directory containing processed MANO data (.npz files)",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output shard pattern, directory, or .tar prefix",
    )
    parser.add_argument(
        "--use_pca",
        action="store_true",
        help="Use 15-dim PCA MANO input and zero-pad to 45 dims per hand",
    )
    parser.add_argument(
        "--use_full_pose",
        action="store_true",
        help="Use 45-dim MANO pose input",
    )
    parser.add_argument(
        "--img_size",
        type=int,
        default=384,
        help="Target image size (default: 384)",
    )
    parser.add_argument(
        "--no_resize",
        action="store_true",
        help="Keep original image resolution and original camera intrinsics",
    )
    parser.add_argument(
        "--maxcount",
        type=int,
        default=10000,
        help="Maximum samples per output shard",
    )
    parser.add_argument(
        "--visibility-threshold",
        type=int,
        default=18,
        help="A hand is marked absent when invisible joint count is >= this threshold",
    )

    args = parser.parse_args()

    if args.use_pca and args.use_full_pose:
        raise ValueError("Cannot use both --use_pca and --use_full_pose")
    if args.img_size <= 0:
        raise ValueError("--img_size must be positive")
    if args.maxcount <= 0:
        raise ValueError("--maxcount must be positive")
    if args.visibility_threshold < 0:
        raise ValueError("--visibility-threshold must be >= 0")

    use_pca = True
    if args.use_full_pose:
        use_pca = False
    elif args.use_pca:
        use_pca = True

    build_oakink2_lowdim_wds(
        dataset_root=args.data_root,
        mano_dir=args.mano_dir,
        output=args.output,
        use_pca=use_pca,
        img_size=args.img_size,
        no_resize=args.no_resize,
        maxcount=args.maxcount,
        visibility_threshold=args.visibility_threshold,
    )


if __name__ == "__main__":
    main()
