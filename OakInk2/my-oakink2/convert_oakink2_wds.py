#!/usr/bin/env python3
"""
Build OakInk2 WebDataset shards directly from an OakInk2 Zarr dataset.

Each sample corresponds to one frame already stored in the Zarr dataset and contains:
- image.jpg: current RGB frame
- state_hand.npy / state_wrist.npy / state_shape.npy
- action_hand.npy / action_wrist.npy / action_shape.npy
- extrinsic.npy / intrinsic.npy
- presence.npy: frame-level presence code (0=none, 1=left, 2=right, 3=both)
- meta.json: episode/frame metadata (without instruction fields)
"""

from __future__ import annotations

import argparse
import io
import json
import os
from typing import Dict, List, Sequence

import cv2
import numpy as np
import zarr


REQUIRED_DATASETS = (
    "data/state/hand",
    "data/state/wrist",
    "data/state/shape",
    "data/action/hand",
    "data/action/wrist",
    "data/action/shape",
    "data/extrinsic",
    "data/intrinsic",
    "data/image",
    "data/presence",
    "meta/episode_ends",
)


def sanitize_key(text: str) -> str:
    return "".join(char if char.isalnum() or char in ("-", "_") else "_" for char in str(text))


def make_npy_bytes(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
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


def require_dataset(root, path: str):
    try:
        return root[path]
    except Exception as exc:
        raise KeyError(f"Required dataset missing: {path}") from exc


def decode_episode_names(raw_names: Sequence) -> List[str]:
    names: List[str] = []
    for idx, name in enumerate(raw_names):
        if hasattr(name, "decode"):
            names.append(name.decode("utf-8"))
        else:
            text = str(name)
            names.append(text if text else f"episode_{idx:06d}")
    return names


def validate_frame_dataset(name: str, array, total_samples: int, expected_tail: Sequence[int] | None = None) -> None:
    if array.shape[0] != total_samples:
        raise ValueError(
            f"Dataset {name} has inconsistent sample dimension: expected {total_samples}, got {array.shape[0]}"
        )
    if expected_tail is not None and tuple(array.shape[1:]) != tuple(expected_tail):
        raise ValueError(
            f"Dataset {name} has unexpected trailing shape: expected {tuple(expected_tail)}, got {array.shape[1:]}"
        )


def collect_episode_info(root, total_samples: int) -> List[str]:
    episode_ends_ds = require_dataset(root, "meta/episode_ends")
    episode_ends = np.asarray(episode_ends_ds[:], dtype=np.int64)
    if episode_ends.ndim != 1:
        raise ValueError(f"meta/episode_ends must be 1D, got shape {episode_ends.shape}")
    if episode_ends.size == 0:
        raise ValueError("meta/episode_ends is empty")
    if np.any(episode_ends <= 0):
        raise ValueError(f"meta/episode_ends must be positive, got {episode_ends.tolist()}")
    if np.any(np.diff(episode_ends) <= 0):
        raise ValueError(f"meta/episode_ends must be strictly increasing, got {episode_ends.tolist()}")
    if int(episode_ends[-1]) != total_samples:
        raise ValueError(
            f"meta/episode_ends last value must equal sample count {total_samples}, got {int(episode_ends[-1])}"
        )

    if "episode_names" in root["meta"]:
        episode_names_raw = root["meta"]["episode_names"][:]
        episode_names = decode_episode_names(episode_names_raw)
        if len(episode_names) != len(episode_ends):
            raise ValueError(
                "meta/episode_names length does not match meta/episode_ends: "
                f"{len(episode_names)} vs {len(episode_ends)}"
            )
        return episode_names

    return [f"episode_{idx:06d}" for idx in range(len(episode_ends))]


def build_oakink2_wds(zarr_path: str, output: str, maxcount: int = 10000) -> None:
    try:
        import webdataset as wds
    except ImportError as exc:
        raise ImportError("webdataset is required to build shards. Please install `webdataset`.") from exc

    zarr_path = os.path.abspath(zarr_path)
    if not os.path.isdir(zarr_path):
        raise FileNotFoundError(f"Zarr directory not found: {zarr_path}")

    print(f"Loading OakInk2 Zarr from: {zarr_path}")
    # store = zarr.DirectoryStore(zarr_path)
    # root = zarr.group(store=store, overwrite=False)
    root = zarr.open_group(zarr_path, mode="r")

    for path in REQUIRED_DATASETS:
        require_dataset(root, path)

    state_hand = root["data/state/hand"]
    state_wrist = root["data/state/wrist"]
    state_shape = root["data/state/shape"]
    action_hand = root["data/action/hand"]
    action_wrist = root["data/action/wrist"]
    action_shape = root["data/action/shape"]
    extrinsic = root["data/extrinsic"]
    intrinsic = root["data/intrinsic"]
    image = root["data/image"]
    presence = root["data/presence"]

    if state_hand.ndim != 2:
        raise ValueError(f"data/state/hand must be 2D, got shape {state_hand.shape}")

    total_samples = int(state_hand.shape[0])
    if total_samples <= 0:
        raise ValueError("Input Zarr contains zero samples")

    hand_dim = int(state_hand.shape[1])
    image_shape = tuple(int(x) for x in image.shape[1:])

    validate_frame_dataset("data/state/hand", state_hand, total_samples)
    validate_frame_dataset("data/state/wrist", state_wrist, total_samples, expected_tail=(18,))
    validate_frame_dataset("data/state/shape", state_shape, total_samples, expected_tail=(20,))
    validate_frame_dataset("data/action/hand", action_hand, total_samples, expected_tail=(hand_dim,))
    validate_frame_dataset("data/action/wrist", action_wrist, total_samples, expected_tail=(18,))
    validate_frame_dataset("data/action/shape", action_shape, total_samples, expected_tail=(20,))
    validate_frame_dataset("data/extrinsic", extrinsic, total_samples, expected_tail=(16,))
    validate_frame_dataset("data/intrinsic", intrinsic, total_samples, expected_tail=(4,))
    validate_frame_dataset("data/image", image, total_samples)
    validate_frame_dataset("data/presence", presence, total_samples)

    if len(image_shape) != 3 or image_shape[2] != 3:
        raise ValueError(f"data/image must have shape [S, H, W, 3], got {image.shape}")

    episode_ends = np.asarray(root["meta/episode_ends"][:], dtype=np.int64)
    episode_names = collect_episode_info(root, total_samples)

    output_pattern = normalize_output_pattern(output)
    print(f"Writing WebDataset shards to: {output_pattern}")

    total_episodes = 0
    total_written = 0
    episode_start = 0

    with wds.ShardWriter(output_pattern, maxcount=maxcount) as sink:
        for episode_idx, episode_end in enumerate(episode_ends.tolist()):
            episode_name = episode_names[episode_idx]
            sample_count = int(episode_end - episode_start)
            if sample_count <= 0:
                raise ValueError(
                    f"Episode {episode_idx} ({episode_name}) has invalid frame span: "
                    f"start={episode_start}, end={episode_end}"
                )

            key_prefix = sanitize_key(episode_name)
            for frame_idx, global_frame_idx in enumerate(range(episode_start, int(episode_end))):
                sample_key = f"{key_prefix}_{frame_idx:06d}"
                presence_code = int(np.asarray(presence[global_frame_idx]).reshape(-1)[0])
                meta = {
                    "episode_idx": int(episode_idx),
                    "episode_name": episode_name,
                    "frame_idx": int(frame_idx),
                    "global_frame_idx": int(global_frame_idx),
                    "sample_key": sample_key,
                    "presence_code": presence_code,
                    "source_zarr_path": zarr_path,
                    "hand_dim": hand_dim,
                    "image_shape": list(image_shape),
                }

                sink.write(
                    {
                        "__key__": sample_key,
                        "image.jpg": make_jpeg_bytes(image[global_frame_idx]),
                        "state_hand.npy": make_npy_bytes(state_hand[global_frame_idx]),
                        "state_wrist.npy": make_npy_bytes(state_wrist[global_frame_idx]),
                        "state_shape.npy": make_npy_bytes(state_shape[global_frame_idx]),
                        "action_hand.npy": make_npy_bytes(action_hand[global_frame_idx]),
                        "action_wrist.npy": make_npy_bytes(action_wrist[global_frame_idx]),
                        "action_shape.npy": make_npy_bytes(action_shape[global_frame_idx]),
                        "extrinsic.npy": make_npy_bytes(extrinsic[global_frame_idx]),
                        "intrinsic.npy": make_npy_bytes(intrinsic[global_frame_idx]),
                        "presence.npy": make_npy_bytes(np.asarray(presence_code, dtype=np.int8)),
                        "meta.json": make_json_bytes(meta),
                    }
                )
                total_written += 1

            total_episodes += 1
            print(f"Episode {total_episodes}: {episode_name} | samples={sample_count}")
            episode_start = int(episode_end)

    print(f"Done. Episodes: {total_episodes}, Total samples: {total_written}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build OakInk2 WebDataset shards from an OakInk2 Zarr dataset")
    parser.add_argument("--zarr_path", type=str, required=True, help="Input OakInk2 Zarr directory")
    parser.add_argument("--output", type=str, required=True, help="Output shard pattern, .tar prefix, or directory")
    parser.add_argument("--maxcount", type=int, default=10000, help="Maximum number of samples per output shard")
    args = parser.parse_args()

    build_oakink2_wds(
        zarr_path=args.zarr_path,
        output=args.output,
        maxcount=args.maxcount,
    )


if __name__ == "__main__":
    main()
