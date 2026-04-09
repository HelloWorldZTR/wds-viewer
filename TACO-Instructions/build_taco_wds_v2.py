#!/usr/bin/env python3
"""
Note: this is the newer 148-dim version.

Use the following command to export no resized version
```bash
python TACO-Instructions/build_taco_wds_v2.py \
    --data_root /share_data/guantianrui/datasets/taco/ \
    --use_full_pose \
    --no_resize \
    --output /share_data/zhangtingrui/datasets/taco_no_resize/taco
```
Build TACO WebDataset shards with frame-level hand presence labels.

Each sample corresponds to one timestep t and contains:
- image.jpg: current RGB frame
- lowdim.py
- meta.json: episode/frame metadata

"""

import argparse
import io
import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import webdataset as wds
import cv2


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


def collect_mano_pairs(root_dir: str) -> List[Tuple[str, Optional[str], Optional[str]]]:
    """Scan for *_left_mano.npy and *_right_mano.npy and pair by basename."""
    left_map: Dict[str, str] = {}
    right_map: Dict[str, str] = {}
    for cur_root, _, files in os.walk(root_dir):
        for filename in files:
            if not filename.endswith("_mano.npy"):
                continue
            path = os.path.join(cur_root, filename)
            if filename.endswith("_left_mano.npy"):
                base = filename[: -len("_left_mano.npy")]
                left_map[base] = path
            elif filename.endswith("_right_mano.npy"):
                base = filename[: -len("_right_mano.npy")]
                right_map[base] = path
    keys = sorted(set(left_map.keys()) | set(right_map.keys()))
    return [(key, left_map.get(key), right_map.get(key)) for key in keys]


def load_mano_npy(npy_path: str) -> Dict:
    return np.load(npy_path, allow_pickle=True).item()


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


def load_intrinsics(path: str) -> Optional[Tuple[float, float, float, float]]:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            txt = handle.read()
        nums = [float(x) for x in txt.replace(",", " ").split() if x.strip()]
        if len(nums) >= 9:
            fx, _, cx = nums[0], nums[1], nums[2]
            _, fy, cy = nums[3], nums[4], nums[5]
            return fx, fy, cx, cy
    except Exception:
        pass
    return None


def ensure_T(arr: Optional[np.ndarray], T: int, dim: int) -> np.ndarray:
    if arr is None or arr.size == 0:
        return np.zeros((T, dim), dtype=np.float32)
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 1:
        a = a.reshape(1, -1)
    if a.shape[0] < T:
        pad = np.zeros((T - a.shape[0], a.shape[1]), dtype=np.float32)
        a = np.concatenate([a, pad], axis=0)
    elif a.shape[0] > T:
        a = a[:T]
    if a.shape[1] != dim:
        out = np.zeros((T, dim), dtype=np.float32)
        use = min(dim, a.shape[1])
        out[:, :use] = a[:, :use]
        a = out
    return a


def resolve_mano_root(data_root: str) -> str:
    """Return the directory that contains *_mano.npy files."""
    if any(
        fname.endswith("_mano.npy")
        for fname in os.listdir(data_root)
        if os.path.isfile(os.path.join(data_root, fname))
    ):
        return data_root
    candidate = os.path.join(data_root, "Mano_Poses")
    if os.path.isdir(candidate):
        return candidate
    return data_root


def parse_triple_and_session_from_filename(file_path: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    if not file_path:
        return None, None
    base = os.path.basename(file_path)
    stem, _ = os.path.splitext(base)
    tokens = stem.split("_")
    if len(tokens) < 3:
        return None, None
    triple_token = tokens[0]
    triple_dir = triple_token if triple_token.startswith("(") else f"({triple_token})"
    session = f"{tokens[1]}_{tokens[2]}"
    return triple_dir, session


def load_episode_extrinsics(data_root: str, any_side_path: Optional[str], T: int) -> np.ndarray:
    """Load egocentric 4x4 extrinsics and align to T."""
    triple_dir, session = parse_triple_and_session_from_filename(any_side_path)
    if triple_dir is None or session is None:
        return np.zeros((T, 16), dtype=np.float32)
    extr_path = os.path.join(
        data_root, "Egocentric_Camera_Parameters", triple_dir, session, "egocentric_frame_extrinsic.npy"
    )
    try:
        extr = np.load(extr_path, allow_pickle=True)
        if extr.ndim == 3 and extr.shape[1:] == (4, 4):
            extr_flat = extr.reshape(extr.shape[0], 16).astype(np.float32)
        elif extr.ndim == 2 and extr.shape[1] == 16:
            extr_flat = extr.astype(np.float32)
        else:
            return np.zeros((T, 16), dtype=np.float32)
        if extr_flat.shape[0] < T:
            pad = np.zeros((T - extr_flat.shape[0], 16), dtype=np.float32)
            extr_flat = np.concatenate([extr_flat, pad], axis=0)
        elif extr_flat.shape[0] > T:
            extr_flat = extr_flat[:T]
        return forward_fill_rows(extr_flat)
    except Exception:
        return np.zeros((T, 16), dtype=np.float32)


def load_episode_intrinsics(data_root: str, any_side_path: Optional[str], T: int, no_resize: bool, img_size: int = 384) -> np.ndarray:
    """Load camera intrinsics and scale them for resized square images."""
    triple_dir, session = parse_triple_and_session_from_filename(any_side_path)
    if triple_dir is None or session is None:
        raise ValueError(f"Failed to parse triple_dir or session from {any_side_path}")

    intr_path = os.path.join(
        data_root, "Egocentric_Camera_Parameters", triple_dir, session, "egocentric_intrinsic.txt"
    )
    K = load_intrinsics(intr_path)
    if K is None:
        raise ValueError(f"Failed to load camera intrinsics from {intr_path}")

    fx, fy, cx, cy = K
    original_width = 1920.0
    original_height = 1080.0

    if no_resize:
        scale_x = 1.0
        scale_y = 1.0
    else:
        scale_x = img_size / original_width
        scale_y = img_size / original_height

    intrinsics_per_frame = np.full(
        (T, 4),
        [fx * scale_x, fy * scale_y, cx * scale_x, cy * scale_y],
        dtype=np.float32,
    )
    return intrinsics_per_frame


def load_episode_images(data_root: str, any_side_path: Optional[str], T: int, no_resize: bool, img_size: int = 384) -> np.ndarray:
    """Load RGB frames for an episode and align to length T."""
    triple_dir, session = parse_triple_and_session_from_filename(any_side_path)
    if triple_dir is None or session is None:
        return np.zeros((T, img_size, img_size, 3), dtype=np.uint8)

    vid_path = os.path.join(data_root, "Egocentric_RGB_Videos", triple_dir, session, "color.mp4")
    if not os.path.isfile(vid_path):
        return np.zeros((T, img_size, img_size, 3), dtype=np.uint8)

    cap = cv2.VideoCapture(vid_path)
    frames: List[np.ndarray] = []
    if not cap.isOpened():
        return np.zeros((T, img_size, img_size, 3), dtype=np.uint8)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame is None:
                continue
            if frame.ndim == 2:
                frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
            elif frame.shape[2] == 3:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            else:
                frame = np.repeat(frame[:, :, :1], 3, axis=2)
            if no_resize:
                img = frame
            else:
                img = cv2.resize(frame, (img_size, img_size), interpolation=cv2.INTER_AREA)
            frames.append(np.clip(img, 0, 255).astype(np.uint8))
    finally:
        cap.release()

    if len(frames) == 0:
        return np.zeros((T, img_size, img_size, 3), dtype=np.uint8)

    imgs = np.stack(frames, axis=0)
    if imgs.shape[0] < T:
        if no_resize:
            img = imgs[0]
            pad_height = img.shape[0]
            pad_width = img.shape[1]
        else:
            pad_height = img_size
            pad_width = img_size
        pad = np.zeros((T - imgs.shape[0], pad_height, pad_width, 3), dtype=np.uint8)
        imgs = np.concatenate([imgs, pad], axis=0)
    elif imgs.shape[0] > T:
        imgs = imgs[:T]

    out = imgs.copy()
    for i in range(1, T):
        if not out[i].any():
            out[i] = out[i - 1]
    return out


def get_sequence_length(primary: Optional[np.ndarray], fallback: Optional[np.ndarray]) -> int:
    if isinstance(primary, np.ndarray) and primary.ndim == 2:
        return primary.shape[0]
    if isinstance(fallback, np.ndarray) and fallback.ndim == 2:
        return fallback.shape[0]
    return 0


def build_frame_presence(Tl: int, Tr: int, T: int) -> np.ndarray:
    left_exists = (np.arange(T) < Tl).astype(np.int8)
    right_exists = (np.arange(T) < Tr).astype(np.int8)
    return (left_exists + 2 * right_exists).astype(np.int8) # 0=none, 1=left, 2=right, 3=both


def make_npy_bytes(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    return buffer.getvalue()


def make_json_bytes(payload: Dict) -> bytes:
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def make_jpeg_bytes(image_rgb: np.ndarray) -> bytes:
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".jpg", image_bgr)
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


def build_lowdim(
    state_hand: np.ndarray,
    state_wrist: np.ndarray,
    state_shape: np.ndarray,
    cam_extr: np.ndarray,
    cam_intr: np.ndarray
) -> np.ndarray:
    lowdim = np.concatenate([state_wrist, state_hand, state_shape, cam_extr, cam_intr], axis=0).astype(np.float32)

    assert lowdim.shape == (148, ), f"lowdim wrong shape: expected (148,), got {lowdim.shape}"
    return lowdim

def build_taco_wds(data_root: str, output: str, use_full_pose: bool = False, no_resize:bool = False, maxcount: int = 10000) -> None:
    output_pattern = normalize_output_pattern(output)
    hand_dim = 90 if use_full_pose else 30
    pose_dim = 45 if use_full_pose else 15

    mano_root = resolve_mano_root(data_root)
    pairs = collect_mano_pairs(mano_root)
    print(f"Found {len(pairs)} paired (or single-sided) episodes under: {mano_root}")
    print(f"Writing WebDataset shards to: {output_pattern}")

    total_episodes = 0
    total_samples = 0

    with wds.ShardWriter(output_pattern, maxcount=maxcount) as sink: # type:ignore
        for episode_idx, (base_key, left_path, right_path) in enumerate(pairs):
            left = load_mano_npy(left_path) if left_path else None
            right = load_mano_npy(right_path) if right_path else None

            l_pose = left.get("pose_coeff") if left is not None else None
            r_pose = right.get("pose_coeff") if right is not None else None
            l_aa3 = left.get("global_rot") if left is not None else None
            r_aa3 = right.get("global_rot") if right is not None else None
            l_t3 = left.get("trans") if left is not None else None
            r_t3 = right.get("trans") if right is not None else None
            l_shape10 = left.get("beta") if left is not None else None
            r_shape10 = right.get("beta") if right is not None else None

            Tl = get_sequence_length(l_pose, l_t3)
            Tr = get_sequence_length(r_pose, r_t3)
            T = max(Tl, Tr)
            if T <= 1:
                print(f"  Skip {base_key}: insufficient frames (Tl={Tl}, Tr={Tr})")
                continue

            frame_presence = build_frame_presence(Tl, Tr, T)

            l_pose = ensure_T(l_pose, T, pose_dim)
            r_pose = ensure_T(r_pose, T, pose_dim)
            l_aa3 = ensure_T(l_aa3, T, 3)
            r_aa3 = ensure_T(r_aa3, T, 3)
            l_t3 = ensure_T(l_t3, T, 3)
            r_t3 = ensure_T(r_t3, T, 3)
            l_shape10 = ensure_T(l_shape10, T, 10)
            r_shape10 = ensure_T(r_shape10, T, 10)

            l_pose = forward_fill_rows(l_pose)
            r_pose = forward_fill_rows(r_pose)
            l_aa3 = forward_fill_rows(l_aa3)
            r_aa3 = forward_fill_rows(r_aa3)
            l_t3 = forward_fill_rows(l_t3)
            r_t3 = forward_fill_rows(r_t3)
            l_shape10 = forward_fill_rows(l_shape10)
            r_shape10 = forward_fill_rows(r_shape10)

            l_rot6 = np.zeros((T, 6), dtype=np.float32)
            r_rot6 = np.zeros((T, 6), dtype=np.float32)
            for i in range(T):
                l_rot6[i] = rotmat_to_rot6(axis_angle_to_rotmat(l_aa3[i]))
                r_rot6[i] = rotmat_to_rot6(axis_angle_to_rotmat(r_aa3[i]))

            any_side_path = left_path if left_path else right_path
            if any_side_path is None:
                print(f"  Skip {base_key}: missing both left and right source paths")
                continue

            try:
                cam_extr = load_episode_extrinsics(data_root, any_side_path, T)
                cam_intr = load_episode_intrinsics(data_root, any_side_path, T, no_resize, img_size=384)
                images = load_episode_images(data_root, any_side_path, T, no_resize, img_size=384)
            except Exception as exc:
                print(f"  Skip {base_key}: failed to load camera/image data: {exc}")
                continue

            state_hand = np.concatenate([l_pose, r_pose], axis=1).astype(np.float32)
            state_wrist = np.concatenate([l_t3, r_t3, l_rot6, r_rot6], axis=1).astype(np.float32)
            state_shape = np.concatenate([l_shape10, r_shape10], axis=1).astype(np.float32)

            eff_T = T - 1
            state_hand_eff = state_hand[:-1]
            state_wrist_eff = state_wrist[:-1]
            state_shape_eff = state_shape[:-1]
            action_hand_eff = state_hand[1:]
            action_wrist_eff = state_wrist[1:]
            action_shape_eff = state_shape[1:]
            cam_extr_eff = cam_extr[:-1].astype(np.float32)
            cam_intr_eff = cam_intr[:-1].astype(np.float32)
            image_eff = images[:-1]
            presence_eff = frame_presence[:-1].astype(np.int8)

            h, w = image_eff.shape[1], image_eff.shape[2]

            episode_name = base_key
            for frame_idx in range(eff_T):
                sample_key = f"{episode_name}_{frame_idx:06d}"
                meta = {
                    "dataset_name": "taco",
                    "episode_name": episode_name,
                    "frame_idx": frame_idx,
                    "episode_idx": total_episodes,
                    "presence": int(presence_eff[frame_idx]),
                    "h": int(h),
                    "w": int(w),
                    "source_left_path": left_path,
                    "source_right_path": right_path,
                }
                sink.write(
                    {
                        "__key__": sample_key,
                        "image.jpg": make_jpeg_bytes(image_eff[frame_idx]),
                        "lowdim.npy": make_npy_bytes(build_lowdim(
                            state_hand_eff[frame_idx],
                            state_wrist_eff[frame_idx],
                            state_shape_eff[frame_idx],
                            cam_extr_eff[frame_idx],
                            cam_intr_eff[frame_idx]
                        )),
                        # "state_hand.npy": make_npy_bytes(state_hand_eff[frame_idx]),
                        # "state_wrist.npy": make_npy_bytes(state_wrist_eff[frame_idx]),
                        # "state_shape.npy": make_npy_bytes(state_shape_eff[frame_idx]),
                        # "action_hand.npy": make_npy_bytes(action_hand_eff[frame_idx]),
                        # "action_wrist.npy": make_npy_bytes(action_wrist_eff[frame_idx]),
                        # "action_shape.npy": make_npy_bytes(action_shape_eff[frame_idx]),
                        # "extrinsic.npy": make_npy_bytes(cam_extr_eff[frame_idx]),
                        # "intrinsic.npy": make_npy_bytes(cam_intr_eff[frame_idx]),
                        # "presence.npy": make_npy_bytes(np.asarray(presence_eff[frame_idx], dtype=np.int8)),
                        "meta.json": make_json_bytes(meta),
                    }
                )
                total_samples += 1

            total_episodes += 1
            print(
                f"Episode {total_episodes}: {episode_name} | samples={eff_T} | "
                f"presence unique={np.unique(presence_eff).tolist()}"
            )

    print(f"Done. Episodes: {total_episodes}, Total samples: {total_samples}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build TACO WebDataset shards with frame-level hand presence labels"
    )
    parser.add_argument("--data_root", type=str, required=True, help="TACO root or Mano_Poses directory")
    parser.add_argument("--output", type=str, required=True, help="Output shard pattern, .tar prefix, or directory")
    parser.add_argument("--use_full_pose", action="store_true", help="Use 45-dim PCA instead of 15-dim PCA")
    parser.add_argument("--no_resize", action="store_true", help="Resize the raw image")
    parser.add_argument(
        "--maxcount",
        type=int,
        default=10000,
        help="Maximum number of samples per output shard",
    )
    args = parser.parse_args()

    print(f"Using config: use_full_pose={args.use_full_pose}, resize={not args.no_resize}")

    build_taco_wds(
        data_root=args.data_root,
        output=args.output,
        use_full_pose=args.use_full_pose,
        no_resize=args.no_resize,
        maxcount=args.maxcount,
    )


if __name__ == "__main__":
    main()
