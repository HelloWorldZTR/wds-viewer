#!/usr/bin/env python3
"""
Shared WDS episode IO helpers used by visualization and review tooling.
"""

from __future__ import annotations

import glob
import io
import json
import re
import tarfile
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np


LEGACY_SUFFIXES = (
    "image.jpg",
    "state_hand.npy",
    "state_wrist.npy",
    "state_shape.npy",
    "action_hand.npy",
    "action_wrist.npy",
    "action_shape.npy",
    "extrinsic.npy",
    "intrinsic.npy",
    "presence.npy",
    "meta.json",
)
LOWDIM_SUFFIXES = (
    "image.jpg",
    "lowdim.npy",
    "meta.json",
)
KNOWN_SUFFIXES = tuple(dict.fromkeys(LEGACY_SUFFIXES + LOWDIM_SUFFIXES))
REQUIRED_CORE_FIELDS = {"image.jpg", "meta.json"}
LEGACY_LOWLEVEL_FIELDS = {"state_hand.npy", "state_wrist.npy", "extrinsic.npy", "intrinsic.npy"}

LOWDIM_LAYOUTS = {
    128: {
        "state_wrist": slice(0, 18),
        "state_hand": slice(18, 108),
        "extrinsic": slice(108, 124),
        "intrinsic": slice(124, 128),
    },
    148: {
        "state_wrist": slice(0, 18),
        "state_hand": slice(18, 108),
        "state_shape": slice(108, 128),
        "extrinsic": slice(128, 144),
        "intrinsic": slice(144, 148),
    },
}

LEFT_TRANSLATION_SLICE = slice(0, 3)
RIGHT_TRANSLATION_SLICE = slice(3, 6)
LEFT_ROTATION_SLICE = slice(6, 12)
RIGHT_ROTATION_SLICE = slice(12, 18)
LEFT_HAND_SLICE = slice(0, 45)
RIGHT_HAND_SLICE = slice(45, 90)


def is_glob_pattern(path: str) -> bool:
    return any(char in path for char in "*?[]")


def discover_shards(input_arg: str, shard_glob: str = "*.tar") -> List[Path]:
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


def default_output_dir(input_arg: str, shards: List[Path], leaf_name: str) -> Path:
    input_path = Path(input_arg)
    if input_path.is_dir():
        return (input_path / leaf_name).resolve()
    if input_path.is_file():
        return (input_path.parent / leaf_name).resolve()
    return (shards[0].parent / leaf_name).resolve()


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


def decode_jpeg(image_bytes: bytes) -> np.ndarray:
    import cv2

    encoded = np.frombuffer(image_bytes, dtype=np.uint8)
    image_bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError("Failed to decode image.jpg")
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def scalar_int(value, default: int = 3) -> int:
    if value is None:
        return default
    try:
        return int(np.asarray(value).reshape(-1)[0])
    except Exception:
        return default


def scalar_optional_int(value) -> Optional[int]:
    if value is None:
        return None
    try:
        return int(np.asarray(value).reshape(-1)[0])
    except Exception:
        return None


def has_decodable_fields(fields: Dict[str, bytes]) -> bool:
    if not REQUIRED_CORE_FIELDS.issubset(fields):
        return False
    if "lowdim.npy" in fields:
        return True
    return LEGACY_LOWLEVEL_FIELDS.issubset(fields)


def split_lowdim(lowdim: np.ndarray) -> Dict[str, np.ndarray]:
    vector = np.asarray(lowdim, dtype=np.float32).reshape(-1)
    layout = LOWDIM_LAYOUTS.get(int(vector.shape[0]))
    if layout is None:
        valid = ", ".join(str(dim) for dim in sorted(LOWDIM_LAYOUTS))
        raise ValueError(f"Invalid lowdim shape {vector.shape}; expected one of [{valid}]")

    fields = {
        name: vector[field_slice].copy()
        for name, field_slice in layout.items()
    }
    if "state_shape" not in fields:
        fields["state_shape"] = np.zeros(20, dtype=np.float32)
    return fields


def infer_presence_from_slices(state_hand: np.ndarray, state_wrist: np.ndarray) -> int:
    hand = np.asarray(state_hand, dtype=np.float32).reshape(-1)
    wrist = np.asarray(state_wrist, dtype=np.float32).reshape(-1)

    left_present = not (
        np.allclose(hand[LEFT_HAND_SLICE], 0.0)
        and np.allclose(wrist[LEFT_TRANSLATION_SLICE], 0.0)
        and np.allclose(wrist[LEFT_ROTATION_SLICE], 0.0)
    )
    right_present = not (
        np.allclose(hand[RIGHT_HAND_SLICE], 0.0)
        and np.allclose(wrist[RIGHT_TRANSLATION_SLICE], 0.0)
        and np.allclose(wrist[RIGHT_ROTATION_SLICE], 0.0)
    )
    return (1 if left_present else 0) + (2 if right_present else 0)


def infer_frame_idx(meta: Dict) -> int:
    for key in ("frame_idx", "frame_id"):
        value = meta.get(key)
        try:
            return int(value)
        except Exception:
            pass

    for key in ("wds_key_out", "wds_key_in"):
        value = meta.get(key)
        if not value:
            continue
        match = re.search(r"_f(\d+)$", str(value))
        if match is not None:
            return int(match.group(1))

    raise KeyError("frame_idx is missing from meta and could not be inferred from WDS keys")


def decode_sample(fields: Dict[str, bytes]) -> Dict:
    meta = decode_json(fields["meta.json"])
    sample = {
        "image": decode_jpeg(fields["image.jpg"]),
        "meta": meta,
        "frame_idx": infer_frame_idx(meta),
        "episode_idx": scalar_optional_int(meta.get("episode_idx")),
        "episode_name": str(
            meta.get("episode_name")
            or meta.get("rel_key")
            or meta.get("wds_key_out")
            or meta.get("wds_key_in")
            or "unknown_episode"
        ),
        "presence": scalar_int(meta.get("presence"), default=3),
        "format": "lowdim" if "lowdim.npy" in fields else "legacy",
        "state_shape": np.zeros(20, dtype=np.float32),
    }

    if "lowdim.npy" in fields:
        lowdim = decode_npy(fields["lowdim.npy"]).astype(np.float32)
        sample["lowdim"] = lowdim
        sample.update(split_lowdim(lowdim))
        if "presence" not in meta:
            sample["presence"] = infer_presence_from_slices(sample["state_hand"], sample["state_wrist"])
    else:
        sample["state_hand"] = decode_npy(fields["state_hand.npy"]).astype(np.float32)
        sample["state_wrist"] = decode_npy(fields["state_wrist.npy"]).astype(np.float32)
        sample["extrinsic"] = decode_npy(fields["extrinsic.npy"]).astype(np.float32)
        sample["intrinsic"] = decode_npy(fields["intrinsic.npy"]).astype(np.float32)

    if "state_shape.npy" in fields:
        sample["state_shape"] = decode_npy(fields["state_shape.npy"]).astype(np.float32)
    if "action_hand.npy" in fields:
        sample["action_hand"] = decode_npy(fields["action_hand.npy"]).astype(np.float32)
    if "action_wrist.npy" in fields:
        sample["action_wrist"] = decode_npy(fields["action_wrist.npy"]).astype(np.float32)
    if "action_shape.npy" in fields:
        sample["action_shape"] = decode_npy(fields["action_shape.npy"]).astype(np.float32)
    if "presence.npy" in fields:
        sample["presence"] = scalar_int(decode_npy(fields["presence.npy"]), default=sample["presence"])

    return sample


def iter_samples_in_shard(shard_path: Path) -> Iterator[Tuple[str, Dict[str, bytes]]]:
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
                    if has_decodable_fields(current_fields):
                        yield current_key, current_fields
                    current_unkeyed_index += 1
                    current_key = next_unkeyed_key()
                    current_fields = {}
                sample_key = current_key

            if current_key is None:
                current_key = sample_key
            elif sample_key != current_key:
                if has_decodable_fields(current_fields):
                    yield current_key, current_fields
                current_key = sample_key
                current_fields = {}

            current_fields[suffix] = extracted.read()

    if current_key is not None and has_decodable_fields(current_fields):
        yield current_key, current_fields


def iter_episode_samples(
    shards: List[Path],
    episode_filter: Optional[str] = None,
) -> Iterator[Tuple[str, List[Dict]]]:
    current_episode: Optional[str] = None
    current_frames: List[Dict] = []

    for shard_path in shards:
        for sample_key, fields in iter_samples_in_shard(shard_path):
            sample = decode_sample(fields)
            sample["meta"]["sample_key"] = sample_key
            sample["shard_name"] = shard_path.name
            episode_name = sample["episode_name"]

            if current_episode is None:
                current_episode = episode_name

            if episode_name != current_episode:
                if episode_filter is None or current_episode == episode_filter:
                    yield current_episode, sorted(current_frames, key=lambda item: item["frame_idx"])
                current_episode = episode_name
                current_frames = []

            current_frames.append(sample)

    if current_episode is not None and (episode_filter is None or current_episode == episode_filter):
        yield current_episode, sorted(current_frames, key=lambda item: item["frame_idx"])


def sanitize_filename(text: str) -> str:
    return "".join(char if char.isalnum() or char in ("-", "_", ".") else "_" for char in text)


def identity_collate(sample: Dict) -> Dict:
    return sample
