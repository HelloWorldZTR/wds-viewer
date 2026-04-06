#!/usr/bin/env python3
"""
Clean lowdim-only episode-window loader.

This script is for the following WebDataset format:
  - lowdim.npy
  - meta.json
  - image.jpg (ignored here)

It demonstrates three steps:
1. Load lowdim samples from WDS shards.
2. Extract MANO-related fields from lowdim into explicit arrays.
3. Pass windowed sequences into a pseudo consumer that performs real preprocessing.
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import tarfile
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np


KNOWN_SUFFIXES = (
    "image.jpg",
    "lowdim.npy",
    "meta.json",
)
# each sample must contain:
REQUIRED_FIELDS = {"image.jpg", "lowdim.npy", "meta.json"}
REQUIRED_META_KEYS = ("dataset_name", "episode_name", "episode_idx", "frame_idx", "presence")


# slice definitions for the lowdim vector
LOWDIM_DIM = 128

STATE_WRIST_SLICE = slice(0, 18)
STATE_HAND_SLICE = slice(18, 108)
EXTRINSIC_SLICE = slice(108, 124)
INTRINSIC_SLICE = slice(124, 128)

LEFT_TRANSLATION_SLICE = slice(0, 3)
RIGHT_TRANSLATION_SLICE = slice(3, 6)
LEFT_ROTATION_SLICE = slice(6, 12)
RIGHT_ROTATION_SLICE = slice(12, 18)
LEFT_HAND_SLICE = slice(0, 45)
RIGHT_HAND_SLICE = slice(45, 90)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Load lowdim-only WDS shards, extract MANO-related fields, "
            "build episode-wise windows, and run a pseudo consumer."
        )
    )
    parser.add_argument("--input", type=str, required=True, help="Shard directory, single tar, or glob.")
    parser.add_argument("--output", type=str, default=None, help="Optional output manifest JSON path.")
    parser.add_argument("--shard-glob", type=str, default="*.tar", help="Glob for input directories.")
    parser.add_argument("--window-size", type=int, default=30, help="Frames per window.")
    parser.add_argument("--stride", type=int, default=15, help="Window stride.")
    parser.add_argument("--limit-windows", type=int, default=12, help="Max windows to process. <=0 means all.")
    parser.add_argument("--episode", type=str, default=None, help="Optional episode_name filter.")
    return parser.parse_args()


# ---------------------------------- Helper functions for loading and processing ----------------------------------

def is_glob_pattern(path: str) -> bool:
    return any(char in path for char in "*?[]")


def discover_shards(input_arg: str, shard_glob: str) -> List[Path]:
    input_path = Path(input_arg)
    if input_path.is_dir():
        shards = sorted(input_path.glob(shard_glob))
    elif input_path.is_file():
        shards = [input_path] if input_path.suffix == ".tar" else []
    elif is_glob_pattern(input_arg):
        shards = [Path(path) for path in sorted(glob.glob(input_arg))]
    else:
        shards = []

    shards = [path.resolve() for path in shards if path.is_file() and path.suffix == ".tar"]
    if not shards:
        raise FileNotFoundError(f"No tar shards found from input={input_arg!r}")
    return shards


def default_output_path(input_arg: str, shards: List[Path]) -> Path:
    input_path = Path(input_arg)
    if input_path.is_dir():
        return (input_path / "lowdim_episode_windows_manifest.json").resolve()
    if input_path.is_file():
        return (input_path.parent / f"{input_path.stem}_lowdim_episode_windows_manifest.json").resolve()
    return (shards[0].parent / "lowdim_episode_windows_manifest.json").resolve()


def parse_member_name(name: str) -> Optional[Tuple[Optional[str], str]]:
    normalized = name.strip().lstrip("./")
    for suffix in KNOWN_SUFFIXES:
        if normalized == suffix:
            return None, suffix
        for separator in (".", "/"):
            marker = f"{separator}{suffix}"
            if normalized.endswith(marker):
                sample_key = normalized[: -len(marker)]
                if sample_key:
                    return sample_key, suffix
    return None


def decode_npy(npy_bytes: bytes) -> np.ndarray:
    return np.load(io.BytesIO(npy_bytes), allow_pickle=False)


def decode_json(json_bytes: bytes) -> Dict:
    return json.loads(json_bytes.decode("utf-8"))


def scalar_int(value, default: int = 3) -> int:
    if value is None:
        return default
    try:
        return int(np.asarray(value).reshape(-1)[0])
    except Exception:
        return default


def sanitize_key(text: str) -> str:
    return "".join(char if char.isalnum() or char in ("-", "_") else "_" for char in str(text))


def normalize_episode_name(meta: Dict) -> str:
    dataset_name = str(meta.get("dataset_name", ""))
    frame_idx = int(meta["frame_idx"])
    episode_name = str(meta["episode_name"])

    if dataset_name == "hoi4d":
        rel_key = meta.get("rel_key")
        if rel_key:
            return sanitize_key(rel_key)

    frame_suffix = f"_{frame_idx:06d}"
    if episode_name.endswith(frame_suffix):
        return episode_name[: -len(frame_suffix)]
    return episode_name


# check if the meta.json is valid
def validate_converted_meta(meta: Dict, sample_key: str) -> Dict:
    if not isinstance(meta, dict):
        raise TypeError(f"meta.json must decode to a dict for key={sample_key!r}")

    missing = [key for key in REQUIRED_META_KEYS if key not in meta]
    if missing:
        raise KeyError(f"Converted lowdim sample key={sample_key!r} missing required meta keys: {missing}")

    validated = dict(meta)
    validated["dataset_name"] = str(meta["dataset_name"])
    validated["episode_name"] = str(meta["episode_name"])
    validated["episode_idx"] = int(meta["episode_idx"])
    validated["frame_idx"] = int(meta["frame_idx"])
    validated["presence"] = scalar_int(meta["presence"], default=-1)

    if validated["presence"] not in (0, 1, 2, 3):
        raise ValueError(
            f"Invalid presence={validated['presence']} for key={sample_key!r}; expected one of [0,1,2,3]"
        )

    validated["episode_name_normalized"] = normalize_episode_name(validated)

    return validated


# unpack lowdim vector into mano parameters and camera parameters
# Note: possible for mano parameters to be zero, which means the hand is absent
# refer to the presence field in meta.json for further processing
def split_lowdim(lowdim: np.ndarray) -> Dict[str, np.ndarray]:
    vector = np.asarray(lowdim, dtype=np.float32).reshape(-1)
    if vector.shape != (LOWDIM_DIM,):
        raise ValueError(f"Invalid lowdim shape: expected ({LOWDIM_DIM},), got {vector.shape}")

    state_wrist = vector[STATE_WRIST_SLICE].copy()
    state_hand = vector[STATE_HAND_SLICE].copy()
    extrinsic_flat = vector[EXTRINSIC_SLICE].copy()
    intrinsic = vector[INTRINSIC_SLICE].copy()

    return {
        "lowdim": vector,
        "state_wrist": state_wrist,
        "state_hand": state_hand,
        "extrinsic": extrinsic_flat,
        "extrinsic_4x4": extrinsic_flat.reshape(4, 4).copy(),
        "intrinsic": intrinsic,
        "left_translation": state_wrist[LEFT_TRANSLATION_SLICE].copy(),
        "right_translation": state_wrist[RIGHT_TRANSLATION_SLICE].copy(),
        "left_rot6": state_wrist[LEFT_ROTATION_SLICE].copy(),
        "right_rot6": state_wrist[RIGHT_ROTATION_SLICE].copy(),
        "left_hand_pose45": state_hand[LEFT_HAND_SLICE].copy(),
        "right_hand_pose45": state_hand[RIGHT_HAND_SLICE].copy(),
    }


# ------------------------------ Dataloading and episode windowing logic ------------------------------

# read a full sample ("image.jpg", "lowdim.npy", "meta.json") from a tar shard, yielding one sample at a time
def iter_lowdim_samples_in_shard(shard_path: Path) -> Iterator[Tuple[str, Dict[str, bytes]]]:
    current_key: Optional[str] = None
    current_fields: Dict[str, bytes] = {}
    current_unkeyed_index = 0

    def next_unkeyed_key() -> str:
        return f"sample_{current_unkeyed_index:06d}"

    with tarfile.open(shard_path, "r:*") as tar:
        for member in tar:
            if not member.isfile():
                continue
            parsed = parse_member_name(member.name)
            if parsed is None:
                continue

            sample_key, suffix = parsed
            extracted = tar.extractfile(member)
            if extracted is None:
                continue

            if sample_key is None:
                if current_key is None:
                    current_key = next_unkeyed_key()
                elif suffix in current_fields:
                    if REQUIRED_FIELDS.issubset(current_fields):
                        yield current_key, current_fields
                    current_unkeyed_index += 1
                    current_key = next_unkeyed_key()
                    current_fields = {}
                sample_key = current_key

            if current_key is None:
                current_key = sample_key
            elif sample_key != current_key:
                if REQUIRED_FIELDS.issubset(current_fields):
                    yield current_key, current_fields
                current_key = sample_key
                current_fields = {}

            current_fields[suffix] = extracted.read()

    if current_key is not None and REQUIRED_FIELDS.issubset(current_fields):
        yield current_key, current_fields


def decode_lowdim_sample(sample_key: str, fields: Dict[str, bytes]) -> Dict:
    meta = validate_converted_meta(decode_json(fields["meta.json"]), sample_key)
    mano = split_lowdim(decode_npy(fields["lowdim.npy"]).astype(np.float32))
    presence = int(meta["presence"])

    sample = {
        "sample_key": sample_key,
        "meta": meta,
        "dataset_name": str(meta["dataset_name"]),
        "episode_name": str(meta["episode_name_normalized"]),
        "episode_name_raw": str(meta["episode_name"]),
        "episode_idx": int(meta["episode_idx"]),
        "frame_idx": int(meta["frame_idx"]),
        "presence": presence,
    }
    sample.update(mano)
    return sample


def build_window_batch(episode_name: str, episode_frames: List[Dict], start: int, window_size: int) -> Dict:
    window_frames = episode_frames[start : start + window_size]
    frame_indices = np.asarray([frame["frame_idx"] for frame in window_frames], dtype=np.int32)

    return {
        "dataset_name": window_frames[0]["dataset_name"],
        "episode_name": episode_name,
        "episode_idx": int(window_frames[0]["episode_idx"]),
        "sample_keys": [frame["sample_key"] for frame in window_frames],
        "frame_indices": frame_indices,
        "presence": np.asarray([frame["presence"] for frame in window_frames], dtype=np.int8),
        "lowdim": np.stack([frame["lowdim"] for frame in window_frames], axis=0),
        "state_wrist": np.stack([frame["state_wrist"] for frame in window_frames], axis=0),
        "state_hand": np.stack([frame["state_hand"] for frame in window_frames], axis=0),
        "left_translation": np.stack([frame["left_translation"] for frame in window_frames], axis=0),
        "right_translation": np.stack([frame["right_translation"] for frame in window_frames], axis=0),
        "left_rot6": np.stack([frame["left_rot6"] for frame in window_frames], axis=0),
        "right_rot6": np.stack([frame["right_rot6"] for frame in window_frames], axis=0),
        "left_hand_pose45": np.stack([frame["left_hand_pose45"] for frame in window_frames], axis=0),
        "right_hand_pose45": np.stack([frame["right_hand_pose45"] for frame in window_frames], axis=0),
        "extrinsic": np.stack([frame["extrinsic"] for frame in window_frames], axis=0),
        "extrinsic_4x4": np.stack([frame["extrinsic_4x4"] for frame in window_frames], axis=0),
        "intrinsic": np.stack([frame["intrinsic"] for frame in window_frames], axis=0),
        "meta": [frame["meta"] for frame in window_frames],
        "window_start": int(frame_indices[0]),
        "window_end": int(frame_indices[-1]),
        "window_size": window_size,
    }


# this function provides a unique episode encoding
# used to distinguish between different episodes
def episode_identity(sample: Dict) -> Tuple[str, int, str]:
    return (
        str(sample["dataset_name"]),
        int(sample["episode_idx"]),
        str(sample["episode_name"]),
    )


def emit_episode_windows(
    episode_name: str,
    episode_frames: List[Dict],
    window_size: int,
    stride: int,
    episode_filter: Optional[str],
) -> Iterator[Dict]:
    if not episode_frames:
        return
    if episode_filter is not None and episode_name != episode_filter:
        return

    ordered_frames = sorted(episode_frames, key=lambda item: item["frame_idx"])
    if len(ordered_frames) < window_size:
        return

    for start in range(0, len(ordered_frames) - window_size + 1, stride):
        yield build_window_batch(episode_name, ordered_frames, start, window_size)


def iter_episode_windows(
    shards: List[Path],
    window_size: int,
    stride: int,
    episode_filter: Optional[str],
) -> Iterator[Dict]:
    """
    Main logic for dataloading and episode windowing.
    This function will handle cross-shard loading, episode boundary detection, and window emission.
    """
    current_episode_id: Optional[Tuple[str, int, str]] = None
    current_frames: List[Dict] = []

    for shard_path in shards:
        for sample_key, fields in iter_lowdim_samples_in_shard(shard_path):
            sample = decode_lowdim_sample(sample_key, fields)
            sample_episode_id = episode_identity(sample) 

            if current_episode_id is None:
                current_episode_id = sample_episode_id

            if sample_episode_id != current_episode_id: # we have reached a new episode 
                yield from emit_episode_windows(
                    current_episode_id[2],
                    current_frames,
                    window_size,
                    stride,
                    episode_filter,
                )
                current_episode_id = sample_episode_id # start tracking the new episode
                current_frames = []

            current_frames.append(sample)

    if current_episode_id is not None: # the last shard is done, emit remaining windows
        yield from emit_episode_windows(
            current_episode_id[2],
            current_frames,
            window_size,
            stride,
            episode_filter,
        )

# ------------------------------- example usage of the episode windows -------------------------------

def pseudo_consume_mano_window(window_batch: Dict) -> Dict:
    """
    Example downstream preprocessing.

    This is intentionally a pseudo consumer, but it does real work:
    - recomputes left/right presence masks,
    - enforces zero-fill on absent-hand slices for safety,
    - packages per-hand sequences into a model-friendly structure,
    - computes summary statistics that can be logged or saved.
    """
    presence = np.asarray(window_batch["presence"], dtype=np.int8)
    left_mask = np.isin(presence, [1, 3])
    right_mask = np.isin(presence, [2, 3])

    left_pose = np.asarray(window_batch["left_hand_pose45"], dtype=np.float32).copy()
    right_pose = np.asarray(window_batch["right_hand_pose45"], dtype=np.float32).copy()
    left_t = np.asarray(window_batch["left_translation"], dtype=np.float32).copy()
    right_t = np.asarray(window_batch["right_translation"], dtype=np.float32).copy()
    left_rot6 = np.asarray(window_batch["left_rot6"], dtype=np.float32).copy()
    right_rot6 = np.asarray(window_batch["right_rot6"], dtype=np.float32).copy()

    left_pose[~left_mask] = 0.0
    right_pose[~right_mask] = 0.0
    left_t[~left_mask] = 0.0
    right_t[~right_mask] = 0.0
    left_rot6[~left_mask] = 0.0
    right_rot6[~right_mask] = 0.0

    consumer_payload = {
        "dataset_name": window_batch["dataset_name"],
        "episode_name": window_batch["episode_name"],
        "episode_idx": int(window_batch["episode_idx"]),
        "frame_indices": np.asarray(window_batch["frame_indices"], dtype=np.int32),
        "presence": presence,
        "camera": {
            "extrinsic_4x4": np.asarray(window_batch["extrinsic_4x4"], dtype=np.float32),
            "intrinsic": np.asarray(window_batch["intrinsic"], dtype=np.float32),
        },
        "hands": {
            "left": {
                "present_mask": left_mask.astype(np.bool_),
                "pose45": left_pose,
                "translation3": left_t,
                "rot6": left_rot6,
            },
            "right": {
                "present_mask": right_mask.astype(np.bool_),
                "pose45": right_pose,
                "translation3": right_t,
                "rot6": right_rot6,
            },
        },
    }

    summary = {
        "dataset_name": window_batch["dataset_name"],
        "episode_name": window_batch["episode_name"],
        "episode_idx": int(window_batch["episode_idx"]),
        "window_start": int(window_batch["window_start"]),
        "window_end": int(window_batch["window_end"]),
        "window_size": int(window_batch["window_size"]),
        "left_present_frames": int(left_mask.sum()),
        "right_present_frames": int(right_mask.sum()),
        "both_present_frames": int(np.sum(presence == 3)),
        "no_hand_frames": int(np.sum(presence == 0)),
        "left_pose_shape": list(left_pose.shape),
        "right_pose_shape": list(right_pose.shape),
        "camera_extrinsic_shape": list(consumer_payload["camera"]["extrinsic_4x4"].shape),
        "camera_intrinsic_shape": list(consumer_payload["camera"]["intrinsic"].shape),
        "left_translation_norm_mean": float(np.linalg.norm(left_t, axis=1).mean()),
        "right_translation_norm_mean": float(np.linalg.norm(right_t, axis=1).mean()),
    }

    return {
        "consumer_payload": consumer_payload,
        "summary": summary,
    }


def main() -> None:
    args = parse_args()
    if args.window_size < 1:
        raise ValueError("--window-size must be >= 1")
    if args.stride < 1:
        raise ValueError("--stride must be >= 1")

    shards = discover_shards(args.input, args.shard_glob)
    output_path = Path(args.output).resolve() if args.output else default_output_path(args.input, shards)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    manifest = {
        "input": args.input,
        "output": str(output_path),
        "window_size": args.window_size,
        "stride": args.stride,
        "episode_filter": args.episode,
        "windows": [],
    }

    processed = 0
    for window_batch in iter_episode_windows(
        shards=shards,
        window_size=args.window_size,
        stride=args.stride,
        episode_filter=args.episode,
    ):
        if args.limit_windows > 0 and processed >= args.limit_windows:
            break

        # example: print the detail of each window
        result = pseudo_consume_mano_window(window_batch)
        manifest["windows"].append(result["summary"])
        processed += 1
        print(
            f"[window {processed}] episode={result['summary']['episode_name']} "
            f"frames={result['summary']['window_start']}..{result['summary']['window_end']} "
            f"left={result['summary']['left_present_frames']} "
            f"right={result['summary']['right_present_frames']}"
        )

    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)

    print(f"Processed {processed} window(s). Manifest saved to {output_path}")


if __name__ == "__main__":
    main()
