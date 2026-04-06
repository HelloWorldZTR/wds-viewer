#!/usr/bin/env python3
"""
Build EgoDex WebDataset shards with frame-level hand presence labels.

Each sample corresponds to one timestep t and contains:
- image.jpg: current RGB frame
- state_hand.npy / state_wrist.npy / state_shape.npy
- action_hand.npy / action_wrist.npy / action_shape.npy
- extrinsic.npy / intrinsic.npy
- presence.npy: frame-level presence code (0=none, 1=left, 2=right, 3=both)
- meta.json: episode/frame metadata

This script exports the full EgoDex dataset and does not include instruction data.
"""

from __future__ import annotations

import argparse
import io
import json
import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import h5py

try:
    import decord
    _HAS_DECORD = True
except Exception:
    decord = None
    _HAS_DECORD = False


FPS = 30
IMG_SIZE = 384
HAND_POSE_DIM = 45
HAND_DIM = HAND_POSE_DIM * 2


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


def rotmat_to_rot6(R: np.ndarray) -> np.ndarray:
    R = np.asarray(R, dtype=np.float32)
    return np.concatenate([R[:, 0], R[:, 1]], axis=0).astype(np.float32)


def forward_fill_rows(a: np.ndarray) -> np.ndarray:
    if a is None or a.size == 0:
        return a
    out = a.copy()
    last = out[0]
    for i in range(out.shape[0]):
        if i > 0 and np.allclose(out[i], 0):
            out[i] = last
        else:
            last = out[i]
    return out


def list_task_dirs(data_root: str) -> List[Tuple[str, str]]:
    task_dirs: List[Tuple[str, str]] = []
    for part_name in ["part1", "part2", "part3", "part4", "part5", "extra"]:
        part_dir = os.path.join(data_root, part_name)
        if not os.path.isdir(part_dir):
            continue
        for task_name in sorted(os.listdir(part_dir)):
            task_path = os.path.join(part_dir, task_name)
            if os.path.isdir(task_path):
                task_dirs.append((part_name, task_name))
    return task_dirs


def load_video_files(task_dir: str) -> List[str]:
    video_files: List[str] = []
    for filename in sorted(os.listdir(task_dir)):
        if filename.endswith(".mp4") and os.path.isfile(os.path.join(task_dir, filename)):
            video_files.append(filename[:-4])
    return video_files


def _scale_intrinsics(
    intrinsics: np.ndarray,
    original_size: Tuple[int, int],
    target_size: Tuple[int, int],
) -> np.ndarray:
    if intrinsics.size == 0:
        return intrinsics

    original_width, original_height = original_size
    target_width, target_height = target_size

    scale_x = target_width / max(float(original_width), 1.0)
    scale_y = target_height / max(float(original_height), 1.0)

    scaled_intrinsics = intrinsics.copy()
    scaled_intrinsics[:, 0] *= scale_x
    scaled_intrinsics[:, 2] *= scale_x
    scaled_intrinsics[:, 4] *= scale_y
    scaled_intrinsics[:, 5] *= scale_y
    return scaled_intrinsics


def _read_intrinsics_from_hdf5(
    f: h5py.File,
    T: int,
    original_size: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    def build_K_from_fx_fy_cx_cy(fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
        return np.array(
            [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        ).reshape(9)

    def get_scalar(path: str) -> Optional[float]:
        parts = path.split("/")
        try:
            if len(parts) == 2:
                group_name, key = parts
                if group_name in f and key in f[group_name]:
                    return float(np.asarray(f[group_name][key][()]).reshape(()))
            elif len(parts) == 1 and parts[0] in f:
                return float(np.asarray(f[parts[0]][()]).reshape(()))
        except Exception:
            return None
        return None

    candidate_paths = [("camera", "intrinsic")]
    for group_name, key in candidate_paths:
        if group_name in f and key in f[group_name]:
            arr = np.asarray(f[group_name][key][:], dtype=np.float32)
            if arr.ndim == 2 and arr.shape == (3, 3):
                flat = np.tile(arr.reshape(1, 9), (T, 1))
            elif arr.ndim == 3 and arr.shape[1:] == (3, 3):
                if arr.shape[0] >= T:
                    flat = arr[:T].reshape(T, 9)
                elif arr.shape[0] > 0:
                    reps = int(np.ceil(T / arr.shape[0]))
                    flat = np.tile(arr, (reps, 1, 1))[:T].reshape(T, 9)
                else:
                    flat = np.zeros((T, 9), dtype=np.float32)
            else:
                flat = np.zeros((T, 9), dtype=np.float32)
            if original_size is not None:
                flat = _scale_intrinsics(flat, original_size, (IMG_SIZE, IMG_SIZE))
            return flat.astype(np.float32)

    for prefix in ("intrinsics/", ""):
        fx = get_scalar(prefix + "fx")
        fy = get_scalar(prefix + "fy")
        cx = get_scalar(prefix + "cx")
        cy = get_scalar(prefix + "cy")
        if fx is not None and fy is not None and cx is not None and cy is not None:
            flat = np.tile(build_K_from_fx_fy_cx_cy(fx, fy, cx, cy).reshape(1, 9), (T, 1))
            if original_size is not None:
                flat = _scale_intrinsics(flat, original_size, (IMG_SIZE, IMG_SIZE))
            return flat.astype(np.float32)

    return np.zeros((T, 9), dtype=np.float32)


def get_hand_confidence(hdf5_path: str, hand_name: str, T: int) -> Optional[np.ndarray]:
    if not os.path.isfile(hdf5_path):
        return None

    try:
        with h5py.File(hdf5_path, "r") as f:
            if "confidences" not in f:
                return None

            confidences_group = f["confidences"]
            if hand_name == "leftHand":
                joint_names = [
                    "leftHand",
                    "leftThumbKnuckle",
                    "leftThumbIntermediateBase",
                    "leftThumbIntermediateTip",
                    "leftThumbTip",
                    "leftIndexFingerKnuckle",
                    "leftIndexFingerIntermediateBase",
                    "leftIndexFingerIntermediateTip",
                    "leftIndexFingerTip",
                    "leftMiddleFingerKnuckle",
                    "leftMiddleFingerIntermediateBase",
                    "leftMiddleFingerIntermediateTip",
                    "leftMiddleFingerTip",
                    "leftRingFingerKnuckle",
                    "leftRingFingerIntermediateBase",
                    "leftRingFingerIntermediateTip",
                    "leftRingFingerTip",
                    "leftLittleFingerKnuckle",
                    "leftLittleFingerIntermediateBase",
                    "leftLittleFingerIntermediateTip",
                    "leftLittleFingerTip",
                ]
            elif hand_name == "rightHand":
                joint_names = [
                    "rightHand",
                    "rightThumbKnuckle",
                    "rightThumbIntermediateBase",
                    "rightThumbIntermediateTip",
                    "rightThumbTip",
                    "rightIndexFingerKnuckle",
                    "rightIndexFingerIntermediateBase",
                    "rightIndexFingerIntermediateTip",
                    "rightIndexFingerTip",
                    "rightMiddleFingerKnuckle",
                    "rightMiddleFingerIntermediateBase",
                    "rightMiddleFingerIntermediateTip",
                    "rightMiddleFingerTip",
                    "rightRingFingerKnuckle",
                    "rightRingFingerIntermediateBase",
                    "rightRingFingerIntermediateTip",
                    "rightRingFingerTip",
                    "rightLittleFingerKnuckle",
                    "rightLittleFingerIntermediateBase",
                    "rightLittleFingerIntermediateTip",
                    "rightLittleFingerTip",
                ]
            else:
                return None

            joint_confidences: List[np.ndarray] = []
            for joint_name in joint_names:
                if joint_name in confidences_group:
                    confidence_data = np.asarray(confidences_group[joint_name][:], dtype=np.float32)
                    if confidence_data.shape[0] > T:
                        confidence_data = confidence_data[:T]
                    elif confidence_data.shape[0] < T:
                        pad_len = T - confidence_data.shape[0]
                        if confidence_data.shape[0] > 0:
                            pad_value = confidence_data[-1]
                            confidence_data = np.concatenate(
                                [confidence_data, np.full((pad_len,), pad_value, dtype=np.float32)],
                                axis=0,
                            )
                        else:
                            confidence_data = np.zeros((T,), dtype=np.float32)
                    joint_confidences.append(confidence_data)
                else:
                    joint_confidences.append(np.zeros((T,), dtype=np.float32))

            if not joint_confidences:
                return None
            return np.stack(joint_confidences, axis=1).astype(np.float32)
    except Exception as exc:
        print(f"    Failed to read confidence from {hdf5_path}: {exc}")
        return None


def load_hdf5_data(
    hdf5_path: str,
    original_size: Optional[Tuple[int, int]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not os.path.isfile(hdf5_path):
        return (
            np.zeros((0, 32), dtype=np.float32),
            np.zeros((0, 16), dtype=np.float32),
            np.zeros((0, 9), dtype=np.float32),
        )

    try:
        with h5py.File(hdf5_path, "r") as f:
            left_hand_transforms = (
                f["transforms/leftHand"][:]
                if "transforms" in f and "leftHand" in f["transforms"]
                else None
            )
            right_hand_transforms = (
                f["transforms/rightHand"][:]
                if "transforms" in f and "rightHand" in f["transforms"]
                else None
            )
            camera_transforms = (
                f["transforms/camera"][:]
                if "transforms" in f and "camera" in f["transforms"]
                else None
            )
            if left_hand_transforms is None or right_hand_transforms is None or camera_transforms is None:
                return (
                    np.zeros((0, 32), dtype=np.float32),
                    np.zeros((0, 16), dtype=np.float32),
                    np.zeros((0, 9), dtype=np.float32),
                )

            T = left_hand_transforms.shape[0]
            left_hand_flat = left_hand_transforms.reshape(T, 16)
            right_hand_flat = right_hand_transforms.reshape(T, 16)

            camera_flat = np.zeros((T, 16), dtype=np.float32)
            for i in range(T):
                world2cam = camera_transforms[i].reshape(4, 4)
                try:
                    cam2world = np.linalg.inv(world2cam)
                except np.linalg.LinAlgError:
                    cam2world = np.linalg.pinv(world2cam)
                camera_flat[i] = cam2world.astype(np.float32).reshape(16)

            hand_transforms = np.concatenate([left_hand_flat, right_hand_flat], axis=1).astype(np.float32)
            camera_intr = _read_intrinsics_from_hdf5(f, T, original_size)
            return hand_transforms, camera_flat.astype(np.float32), camera_intr.astype(np.float32)
    except Exception as exc:
        print(f"Failed to load HDF5 file {hdf5_path}: {exc}")
        return (
            np.zeros((0, 32), dtype=np.float32),
            np.zeros((0, 16), dtype=np.float32),
            np.zeros((0, 9), dtype=np.float32),
        )


def load_mano_data(mano_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not os.path.isfile(mano_path):
        return (
            np.zeros((0, HAND_POSE_DIM), dtype=np.float32),
            np.zeros((0, 6), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
        )

    try:
        data = np.load(mano_path, allow_pickle=True).item()
        if "full_pose" in data:
            pose = np.asarray(data["full_pose"], dtype=np.float32)
        else:
            pose_coeff = np.asarray(data.get("pose_coeff", np.zeros((0, 15), dtype=np.float32)), dtype=np.float32)
            if pose_coeff.shape[0] > 0:
                pose = np.zeros((pose_coeff.shape[0], HAND_POSE_DIM), dtype=np.float32)
                pose[:, : min(15, pose_coeff.shape[1])] = pose_coeff[:, :15]
            else:
                pose = np.zeros((0, HAND_POSE_DIM), dtype=np.float32)

        aa3 = np.asarray(data.get("global_rot", np.zeros((0, 3), dtype=np.float32)), dtype=np.float32)
        t3 = np.asarray(data.get("trans", np.zeros((0, 3), dtype=np.float32)), dtype=np.float32)

        if aa3.size > 0:
            rot6 = np.zeros((aa3.shape[0], 6), dtype=np.float32)
            for i in range(aa3.shape[0]):
                rot6[i] = rotmat_to_rot6(axis_angle_to_rotmat(aa3[i]))
        else:
            rot6 = np.zeros((0, 6), dtype=np.float32)

        return pose, rot6, t3
    except Exception as exc:
        print(f"Failed to load MANO file {mano_path}: {exc}")
        return (
            np.zeros((0, HAND_POSE_DIM), dtype=np.float32),
            np.zeros((0, 6), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
        )


def _load_video_segment_with_decord(
    video_path: str,
    start_idx: int,
    end_idx: int,
    backend: str,
    gpu_id: int,
) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int]], Optional[str]]:
    if not _HAS_DECORD:
        return None, None, None

    contexts: List[Tuple[str, object]] = []
    if backend in ("auto", "decord"):
        try:
            contexts.append(("decord-gpu", decord.gpu(gpu_id)))
        except Exception:
            pass
        try:
            contexts.append(("decord-cpu", decord.cpu(0)))
        except Exception:
            pass

    target_len = max(0, end_idx - start_idx)
    for backend_name, ctx in contexts:
        try:
            vr = decord.VideoReader(video_path, ctx=ctx)
            num_frames = len(vr)
            if num_frames <= 0:
                continue

            first_frame = vr[0].asnumpy()
            original_size = (int(first_frame.shape[1]), int(first_frame.shape[0]))

            if target_len == 0:
                return np.zeros((0, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8), original_size, backend_name

            if start_idx >= num_frames:
                return (
                    np.zeros((target_len, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8),
                    original_size,
                    backend_name,
                )

            actual_end = min(end_idx, num_frames)
            frame_indices = list(range(start_idx, actual_end))
            if not frame_indices:
                frames_nhwc = np.zeros((0, original_size[1], original_size[0], 3), dtype=np.uint8)
            else:
                frames_nhwc = vr.get_batch(frame_indices).asnumpy()

            resized = np.stack(
                [cv2.resize(frame, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA) for frame in frames_nhwc],
                axis=0,
            ).astype(np.uint8) if frames_nhwc.shape[0] > 0 else np.zeros((0, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)

            if resized.shape[0] < target_len:
                pad = np.zeros((target_len - resized.shape[0], IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
                resized = np.concatenate([resized, pad], axis=0)

            return resized, original_size, backend_name
        except Exception:
            continue

    return None, None, None


def _load_video_segment_with_opencv(
    video_path: str,
    start_idx: int,
    end_idx: int,
) -> Tuple[np.ndarray, Tuple[int, int], str]:
    target_len = max(0, end_idx - start_idx)
    if not os.path.isfile(video_path):
        return np.zeros((target_len, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8), (IMG_SIZE, IMG_SIZE), "missing"

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return np.zeros((target_len, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8), (IMG_SIZE, IMG_SIZE), "opencv"

    original_size = (
        int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or IMG_SIZE,
        int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or IMG_SIZE,
    )

    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, float(start_idx))
    except Exception:
        pass

    frames: List[np.ndarray] = []
    try:
        for _ in range(target_len):
            ret, frame = cap.read()
            if not ret or frame is None:
                frames.append(np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8))
                continue
            if frame.ndim == 2:
                frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
            elif frame.shape[2] == 3:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            else:
                frame = np.repeat(frame[:, :, :1], 3, axis=2)
            frames.append(cv2.resize(frame, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA).astype(np.uint8))
    finally:
        cap.release()

    if not frames:
        return np.zeros((0, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8), original_size, "opencv"
    return np.stack(frames, axis=0), original_size, "opencv"


def decode_video_frames(
    video_path: str,
    start_idx: int,
    end_idx: int,
    backend: str,
    gpu_id: int,
) -> Tuple[np.ndarray, Tuple[int, int], str]:
    target_len = max(0, end_idx - start_idx)
    if target_len == 0:
        return np.zeros((0, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8), (IMG_SIZE, IMG_SIZE), "empty"

    if backend in ("auto", "decord"):
        frames, original_size, used_backend = _load_video_segment_with_decord(
            video_path=video_path,
            start_idx=start_idx,
            end_idx=end_idx,
            backend=backend,
            gpu_id=gpu_id,
        )
        if frames is not None and original_size is not None and used_backend is not None:
            return frames, original_size, used_backend
        if backend == "decord":
            raise RuntimeError(f"Failed to decode {video_path} with decord GPU/CPU")

    return _load_video_segment_with_opencv(video_path, start_idx, end_idx)


def extract_wrist_from_mano(
    left_rot6: np.ndarray,
    left_t3: np.ndarray,
    right_rot6: np.ndarray,
    right_t3: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    T = max(
        left_rot6.shape[0] if left_rot6.size > 0 else 0,
        right_rot6.shape[0] if right_rot6.size > 0 else 0,
        left_t3.shape[0] if left_t3.size > 0 else 0,
        right_t3.shape[0] if right_t3.size > 0 else 0,
    )
    if T == 0:
        return np.zeros((0, 12), dtype=np.float32), np.zeros((0, 6), dtype=np.float32)

    def pad_to_length(arr: np.ndarray, target_len: int, dim: int) -> np.ndarray:
        if arr.size == 0:
            return np.zeros((target_len, dim), dtype=np.float32)
        out = np.asarray(arr, dtype=np.float32)
        if out.shape[0] < target_len:
            pad = np.zeros((target_len - out.shape[0], out.shape[1]), dtype=np.float32)
            out = np.concatenate([out, pad], axis=0)
        elif out.shape[0] > target_len:
            out = out[:target_len]
        return out

    left_rot6_aligned = pad_to_length(left_rot6, T, 6)
    left_t3_aligned = pad_to_length(left_t3, T, 3)
    right_rot6_aligned = pad_to_length(right_rot6, T, 6)
    right_t3_aligned = pad_to_length(right_t3, T, 3)

    rot6_combined = np.concatenate([left_rot6_aligned, right_rot6_aligned], axis=1)
    t3_combined = np.concatenate([left_t3_aligned, right_t3_aligned], axis=1)
    return rot6_combined, t3_combined


def align_rows(a: np.ndarray, target_len: int, cols: int) -> np.ndarray:
    if a.shape[0] == target_len:
        return a.astype(np.float32)
    out = np.zeros((target_len, cols), dtype=np.float32)
    use = min(target_len, a.shape[0])
    if use > 0:
        out[:use] = a[:use]
    return out


def intrinsic_matrix_to_4d(camera_intr: np.ndarray, valid_T: int) -> np.ndarray:
    if camera_intr.shape[0] < valid_T + 1:
        intr_eff = np.tile(np.zeros((9,), dtype=np.float32), (valid_T, 1))
    else:
        intr_eff = camera_intr[:-1].astype(np.float32)

    intr_4d = np.zeros((valid_T, 4), dtype=np.float32)
    for i in range(valid_T):
        if intr_eff[i, 0] != 0 or intr_eff[i, 4] != 0:
            intr_4d[i, 0] = intr_eff[i, 0]
            intr_4d[i, 1] = intr_eff[i, 4]
            intr_4d[i, 2] = intr_eff[i, 2]
            intr_4d[i, 3] = intr_eff[i, 5]
        else:
            intr_4d[i] = np.array([384.0, 384.0, 192.0, 192.0], dtype=np.float32)
    return intr_4d


def build_presence(
    hdf5_path: str,
    T: int,
    valid_T: int,
    left_pose: np.ndarray,
    right_pose: np.ndarray,
) -> np.ndarray:
    presence_per_frame = np.zeros((valid_T,), dtype=np.int8)
    left_confidence = get_hand_confidence(hdf5_path, "leftHand", T)
    right_confidence = get_hand_confidence(hdf5_path, "rightHand", T)

    for frame_idx in range(valid_T):
        left_present = 0
        right_present = 0

        if left_pose.size > 0 and left_confidence is not None:
            low_conf_count = int(np.sum(left_confidence[frame_idx] < 0.1))
            if low_conf_count < 8:
                left_present = 1
        elif left_pose.size > 0:
            left_present = 1

        if right_pose.size > 0 and right_confidence is not None:
            low_conf_count = int(np.sum(right_confidence[frame_idx] < 0.1))
            if low_conf_count < 8:
                right_present = 2
        elif right_pose.size > 0:
            right_present = 2

        presence_per_frame[frame_idx] = np.int8(left_present + right_present)

    return presence_per_frame


def make_npy_bytes(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    return buffer.getvalue()


def make_json_bytes(payload: Dict) -> bytes:
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def make_jpeg_bytes(image_rgb: np.ndarray) -> bytes:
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


def sanitize_key(text: str) -> str:
    return text.replace("\\", "_").replace("/", "_").replace(" ", "_")


def collect_all_episodes(data_root: str) -> List[Dict[str, str]]:
    episodes: List[Dict[str, str]] = []
    task_dirs = list_task_dirs(data_root)
    print(f"Found {len(task_dirs)} task directories")
    for part_name, task_name in task_dirs:
        task_dir = os.path.join(data_root, part_name, task_name)
        video_files = load_video_files(task_dir)
        print(f"  {part_name}/{task_name}: {len(video_files)} videos")
        for video_id in video_files:
            episodes.append(
                {
                    "part": part_name,
                    "task": task_name,
                    "episode_id": video_id,
                }
            )
    return episodes


def build_egodex_wds(
    data_root: str,
    output: str,
    image_backend: str = "auto",
    gpu_id: int = 0,
    maxcount: int = 10000,
) -> None:
    if np is None or cv2 is None or h5py is None:
        raise ImportError("numpy, opencv-python, and h5py are required to build EgoDex WebDataset shards.")
    if image_backend == "decord" and not _HAS_DECORD:
        raise ImportError("decord is required when --image_backend decord is requested.")

    try:
        import webdataset as wds
    except ImportError as exc:
        raise ImportError("webdataset is required to build shards. Please install `webdataset`.") from exc

    output_pattern = normalize_output_pattern(output)
    episodes_to_process = collect_all_episodes(data_root)

    print(f"Writing WebDataset shards to: {output_pattern}")
    total_episodes = 0
    total_samples = 0

    with wds.ShardWriter(output_pattern, maxcount=maxcount) as sink:
        for episode_info in episodes_to_process:
            part_name = episode_info["part"]
            task_name = episode_info["task"]
            episode_id = episode_info["episode_id"]

            task_dir = os.path.join(data_root, part_name, task_name)
            video_path = os.path.join(task_dir, f"{episode_id}.mp4")
            hdf5_path = os.path.join(task_dir, f"{episode_id}.hdf5")
            mano_left_path = os.path.join(data_root, "mano", "left_hand", part_name, task_name, f"{episode_id}.npy")
            mano_right_path = os.path.join(data_root, "mano", "right_hand", part_name, task_name, f"{episode_id}.npy")

            hand_transforms, camera_extr, _ = load_hdf5_data(hdf5_path)
            if hand_transforms.shape[0] == 0:
                print(f"Skip {part_name}/{task_name}/{episode_id}: empty HDF5 payload")
                continue

            T = hand_transforms.shape[0]
            if T <= 1:
                print(f"Skip {part_name}/{task_name}/{episode_id}: insufficient frames ({T})")
                continue

            images_full, original_size, used_backend = decode_video_frames(
                video_path=video_path,
                start_idx=0,
                end_idx=T,
                backend=image_backend,
                gpu_id=gpu_id,
            )
            _, _, camera_intr = load_hdf5_data(hdf5_path, original_size)

            L_pose, L_rot6, L_t3 = load_mano_data(mano_left_path)
            R_pose, R_rot6, R_t3 = load_mano_data(mano_right_path)

            L_pose_full = forward_fill_rows(align_rows(L_pose, T, HAND_POSE_DIM))
            R_pose_full = forward_fill_rows(align_rows(R_pose, T, HAND_POSE_DIM))

            wrist_rot6, wrist_t3 = extract_wrist_from_mano(L_rot6, L_t3, R_rot6, R_t3)
            wrist_rot6_aligned = forward_fill_rows(align_rows(wrist_rot6, T, 12))
            wrist_t3_aligned = forward_fill_rows(align_rows(wrist_t3, T, 6))

            state_hand_full = np.concatenate([L_pose_full, R_pose_full], axis=1).astype(np.float32)
            state_wrist_full = np.concatenate([wrist_t3_aligned, wrist_rot6_aligned], axis=1).astype(np.float32)

            valid_T = T - 1
            if valid_T <= 0:
                print(f"Skip {part_name}/{task_name}/{episode_id}: invalid effective length")
                continue

            if images_full.shape[0] < T:
                pad = np.zeros((T - images_full.shape[0], IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
                images_full = np.concatenate([images_full, pad], axis=0)
            elif images_full.shape[0] > T:
                images_full = images_full[:T]

            state_hand_eff = state_hand_full[:-1]
            state_wrist_eff = state_wrist_full[:-1]
            action_hand_eff = state_hand_full[1:]
            action_wrist_eff = state_wrist_full[1:]
            image_eff = images_full[:-1]
            presence_eff = build_presence(hdf5_path, T, valid_T, L_pose, R_pose)

            if camera_extr.shape[0] >= T:
                extr_eff = camera_extr[:-1].astype(np.float32)
            else:
                extr_eff = np.tile(np.eye(4, dtype=np.float32).reshape(1, 16), (valid_T, 1))
            intrinsic_eff = intrinsic_matrix_to_4d(camera_intr, valid_T)
            shape_eff = np.zeros((valid_T, 20), dtype=np.float32)

            episode_name = f"{part_name}_{task_name}_{episode_id}"
            key_prefix = sanitize_key(episode_name)
            episode_idx = total_episodes

            for frame_idx in range(valid_T):
                meta = {
                    "episode_name": episode_name,
                    "frame_idx": frame_idx,
                    "episode_idx": episode_idx,
                    "part": part_name,
                    "task": task_name,
                    "episode_id": episode_id,
                    "source_video_path": video_path,
                    "source_hdf5_path": hdf5_path,
                    "source_left_mano_path": mano_left_path,
                    "source_right_mano_path": mano_right_path,
                }
                sink.write(
                    {
                        "__key__": f"{key_prefix}_{frame_idx:06d}",
                        "image.jpg": make_jpeg_bytes(image_eff[frame_idx]),
                        "state_hand.npy": make_npy_bytes(state_hand_eff[frame_idx]),
                        "state_wrist.npy": make_npy_bytes(state_wrist_eff[frame_idx]),
                        "state_shape.npy": make_npy_bytes(shape_eff[frame_idx]),
                        "action_hand.npy": make_npy_bytes(action_hand_eff[frame_idx]),
                        "action_wrist.npy": make_npy_bytes(action_wrist_eff[frame_idx]),
                        "action_shape.npy": make_npy_bytes(shape_eff[frame_idx]),
                        "extrinsic.npy": make_npy_bytes(extr_eff[frame_idx]),
                        "intrinsic.npy": make_npy_bytes(intrinsic_eff[frame_idx]),
                        "presence.npy": make_npy_bytes(np.asarray(presence_eff[frame_idx], dtype=np.int8)),
                        "meta.json": make_json_bytes(meta),
                    }
                )
                total_samples += 1

            total_episodes += 1
            print(
                f"Episode {total_episodes}: {episode_name} | samples={valid_T} | "
                f"backend={used_backend} | presence unique={np.unique(presence_eff).tolist()}"
            )

    print(f"Done. Episodes: {total_episodes}, Total samples: {total_samples}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build full EgoDex WebDataset shards")
    parser.add_argument("--data_root", type=str, default="/share_data/datasets/EgoDex", help="EgoDex root directory")
    parser.add_argument("--output", type=str, required=True, help="Output shard pattern, .tar prefix, or directory")
    parser.add_argument(
        "--image_backend",
        type=str,
        choices=["auto", "decord", "opencv"],
        default="auto",
        help="Video decoding backend",
    )
    parser.add_argument("--gpu_id", type=int, default=0, help="GPU id used by decord")
    parser.add_argument("--maxcount", type=int, default=10000, help="Maximum samples per output shard")
    args = parser.parse_args()

    build_egodex_wds(
        data_root=args.data_root,
        output=args.output,
        image_backend=args.image_backend,
        gpu_id=args.gpu_id,
        maxcount=args.maxcount,
    )


if __name__ == "__main__":
    main()
