#!/usr/bin/env python3
"""
Convert transition-style TACO WebDataset shards into frame-style lowdim-only shards.

Input samples are expected to contain (at minimum):
  - image.jpg
  - state_hand.npy   (float32, shape=(90,))
  - state_wrist.npy  (float32, shape=(18,))
  - extrinsic.npy    (float32, shape=(16,))
  - intrinsic.npy    (float32, shape=(4,))
  - meta.json        (must include episode_name and frame_idx when available)

Output samples will contain only:
  - image.jpg        (bytes passthrough)
  - lowdim.npy       (float32, shape=(148,))
  - meta.json        (original meta + conversion metadata)

The lowdim layout is fixed:(148D total)
    lowdim = concat([state_wrist(18), state_hand(90), state_shape(20), extrinsic(16), intrinsic(4)])
    lowdim = concat([
        wrist,   # 18 = [left_trans(3), right_trans(3), left_rot(6), right_rot(6)]
        # 6drot is the first two columns of a 3x3 transformation matrix（wrist2world）.
        hand,    # 90 = [left_hand(45), right_hand(45)]
                        # in left: [thumb_fingertips([x, y, z] 3), index_fingertips(3), ...]
        shape,   # 20 = [left_shape(10), right_shape(10)]
        # The coordinates above are in the world coordinate system.
        extrinsic,     # 16, flatten(4x4) homogeneous transformation matrix World2Cam
        intrinsic,     # 4, [fx, fy, cx, cy]
    ])


Notes:
  - This script is STRICT: any missing required field or wrong dimension raises an error.
  - action_* fields are ignored entirely (state-only).
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import os
import tarfile
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np


REQUIRED_SUFFIXES = (
    "image.jpg",
    "state_hand.npy",
    "state_wrist.npy",
    "state_shape.npy",
    "extrinsic.npy",
    "intrinsic.npy",
    "meta.json",
)

LEFT_TRANSLATION_SLICE = slice(0, 3)
RIGHT_TRANSLATION_SLICE = slice(3, 6)
LEFT_ROTATION_SLICE = slice(6, 12)
RIGHT_ROTATION_SLICE = slice(12, 18)
LEFT_HAND_SLICE = slice(0, 45)
RIGHT_HAND_SLICE = slice(45, 90)

# We parse a superset so we can safely ignore extra fields (e.g., action_*).
KNOWN_SUFFIXES = (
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert transition WDS shards to lowdim-only frame WDS shards (strict 90D state-only)."
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        required=True,
        help="Name of the dataset (used in output keys)."
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Input shard directory, single .tar path, or glob pattern.",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output shard pattern, .tar prefix, or directory.",
    )
    parser.add_argument(
        "--maxcount",
        type=int,
        default=10000,
        help="Maximum number of samples per output shard.",
    )
    parser.add_argument(
        "--shard-glob",
        type=str,
        default="*.tar",
        help="Glob used when --input points to a directory.",
    )
    return parser.parse_args()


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


def normalize_output_pattern(output: str) -> str:
    # Matches the conventions used by existing build_*_wds.py scripts in this repo.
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
        return output[:-4] + "_%06d.tar"
    parent = os.path.dirname(output)
    if parent:
        os.makedirs(parent, exist_ok=True)
    return output + "_%06d.tar"


def sanitize_key(text: str) -> str:
    # Keep keys stable and filesystem/tar friendly.
    return "".join(char if char.isalnum() or char in ("-", "_") else "_" for char in str(text))


def canonical_episode_name(meta: Dict, sample_key_in: str, frame_idx_int: int) -> str:
    episode_name = meta.get("episode_name")
    if episode_name:
        episode_name = str(episode_name)
    elif meta.get("rel_key"):
        episode_name = sanitize_key(meta["rel_key"])
    else:
        episode_name = str(sample_key_in)

    frame_suffix = f"_{frame_idx_int:06d}"
    if episode_name.endswith(frame_suffix):
        episode_name = episode_name[: -len(frame_suffix)]
    return episode_name


def parse_member_name(name: str) -> Optional[Tuple[str, str]]:
    # Copied from vis/render_wds_samples.py semantics.
    normalized = name.strip().lstrip("./")
    for suffix in KNOWN_SUFFIXES:
        for separator in (".", "/"):
            marker = f"{separator}{suffix}"
            if normalized.endswith(marker):
                sample_key = normalized[: -len(marker)]
                if sample_key:
                    return sample_key, suffix
    return None


def iter_samples_in_shard(shard_path: Path) -> Iterator[Tuple[str, Dict[str, bytes]]]:
    # Streaming grouping logic copied from vis/render_wds_episode_windows.py.
    current_key: Optional[str] = None
    current_fields: Dict[str, bytes] = {}

    required = set(REQUIRED_SUFFIXES)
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

            if current_key is None:
                current_key = sample_key
            elif sample_key != current_key:
                missing = sorted(required.difference(current_fields.keys()))
                if missing:
                    raise ValueError(
                        f"Incomplete sample in shard={shard_path} key={current_key!r}, missing={missing}"
                    )
                yield current_key, current_fields
                current_key = sample_key
                current_fields = {}

            current_fields[suffix] = extracted.read()

    if current_key is not None:
        missing = sorted(required.difference(current_fields.keys()))
        if missing:
            raise ValueError(
                f"Incomplete sample in shard={shard_path} key={current_key!r}, missing={missing}"
            )
        yield current_key, current_fields


def decode_npy(npy_bytes: bytes) -> np.ndarray:
    return np.load(io.BytesIO(npy_bytes), allow_pickle=False)


def decode_json(json_bytes: bytes) -> Dict:
    return json.loads(json_bytes.decode("utf-8"))


def decode_presence(fields: Dict[str, bytes], meta: Optional[Dict] = None) -> Optional[int]:
    if "presence.npy" in fields:
        try:
            return int(np.asarray(decode_npy(fields["presence.npy"])).reshape(-1)[0])
        except Exception:
            pass

    if isinstance(meta, dict):
        for key in ("presence", "presence_code"):
            value = meta.get(key)
            try:
                return int(value)
            except Exception:
                pass

    return None


def make_npy_bytes(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    return buffer.getvalue()


def make_json_bytes(payload: Dict) -> bytes:
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def _as_1d_float32(a: np.ndarray, expected_len: int, name: str, sample_key: str) -> np.ndarray:
    arr = np.asarray(a, dtype=np.float32).reshape(-1)
    if arr.shape[0] != expected_len:
        raise ValueError(f"{name} wrong dim for key={sample_key!r}: expected {expected_len}, got {arr.shape[0]}")
    return arr


def mask_absent_hands(
    state_hand: np.ndarray,
    state_wrist: np.ndarray,
    presence: Optional[int],
) -> Tuple[np.ndarray, np.ndarray]:
    hand = np.asarray(state_hand, dtype=np.float32).copy()
    wrist = np.asarray(state_wrist, dtype=np.float32).copy()

    if presence is None:
        return hand, wrist
    if presence not in (0, 1, 2, 3):
        raise ValueError(f"presence code must be one of [0, 1, 2, 3], got {presence}")

    left_present = presence in (1, 3)
    right_present = presence in (2, 3)

    if not left_present:
        hand[LEFT_HAND_SLICE] = 0.0
        wrist[LEFT_TRANSLATION_SLICE] = 0.0
        wrist[LEFT_ROTATION_SLICE] = 0.0
    if not right_present:
        hand[RIGHT_HAND_SLICE] = 0.0
        wrist[RIGHT_TRANSLATION_SLICE] = 0.0
        wrist[RIGHT_ROTATION_SLICE] = 0.0

    return hand, wrist


def build_lowdim(fields: Dict[str, bytes], sample_key: str, meta: Optional[Dict] = None) -> Tuple[np.ndarray, Optional[int]]:
    state_hand_raw = _as_1d_float32(decode_npy(fields["state_hand.npy"]), 90, "state_hand", sample_key)
    state_wrist_raw = _as_1d_float32(decode_npy(fields["state_wrist.npy"]), 18, "state_wrist", sample_key)
    state_shape_raw = _as_1d_float32(decode_npy(fields["state_shape.npy"]), 20, "state_shape", sample_key) 
    extrinsic = _as_1d_float32(decode_npy(fields["extrinsic.npy"]), 16, "extrinsic", sample_key)
    intrinsic = _as_1d_float32(decode_npy(fields["intrinsic.npy"]), 4, "intrinsic", sample_key)
    presence = decode_presence(fields, meta=meta)

    state_hand, state_wrist = mask_absent_hands(state_hand_raw, state_wrist_raw, presence)

    lowdim = np.concatenate([state_wrist, state_hand, state_shape_raw, extrinsic, intrinsic], axis=0).astype(np.float32)
    if lowdim.shape != (148,):
        raise ValueError(f"lowdim wrong shape for key={sample_key!r}: expected (148,), got {lowdim.shape}")
    return lowdim, presence


def compute_out_key(dataset_name: str, meta: Dict, sample_key_in: str, presence: Optional[int] = None) -> Tuple[str, Dict]:
    meta_out = dict(meta) if isinstance(meta, dict) else {"_raw_meta": meta}

    frame_idx = meta.get("frame_idx", None)
    episode_idx = meta.get("episode_idx", None)

    try:
        frame_idx_int = int(frame_idx)
    except Exception:
        frame_idx_int = None

    assert frame_idx_int is not None, f"frame_idx is required and must be an integer in meta for key={sample_key_in!r}"
    assert episode_idx is not None, f"episode_idx is required in meta for key={sample_key_in!r}"

    episode_name = canonical_episode_name(meta_out, sample_key_in, frame_idx_int) # fix hoi4d

    out_key = f"{dataset_name}_{sanitize_key(episode_name)}_f{frame_idx_int:06d}"

    meta_out["dataset_name"] = dataset_name
    meta_out["episode_name"] = episode_name
    meta_out["episode_idx"] = episode_idx
    meta_out["frame_idx"] = frame_idx_int

    if presence is not None:
        meta_out["presence"] = int(presence)
    else:
        meta_out["presence"] = 0 # default to no hands
        print(f"Warning: presence not found for key={sample_key_in!r}, defaulting to 0 (no hands)")

    return out_key, meta_out


def convert_wds(dataset_name: str, input_arg: str, output: str, maxcount: int, shard_glob: str) -> None:
    try:
        import webdataset as wds
    except ImportError as exc:
        raise ImportError("webdataset is required. Please install `webdataset`.") from exc

    shards = discover_shards(input_arg, shard_glob)
    output_pattern = normalize_output_pattern(output)
    print(f"Found {len(shards)} shards")
    print(f"Writing lowdim-only shards to: {output_pattern}")

    total_in = 0
    total_out = 0

    with wds.ShardWriter(output_pattern, maxcount=maxcount) as sink:
        for shard_idx, shard_path in enumerate(shards):
            print(f"[{shard_idx + 1}/{len(shards)}] Reading {shard_path}")
            for sample_key, fields in iter_samples_in_shard(shard_path):
                total_in += 1
                meta_in = decode_json(fields["meta.json"])
                lowdim, presence = build_lowdim(fields, sample_key, meta=meta_in)
                out_key, meta_out = compute_out_key(dataset_name, meta_in, sample_key, presence=presence)

                sink.write(
                    {
                        "__key__": out_key,
                        "image.jpg": fields["image.jpg"],
                        "lowdim.npy": make_npy_bytes(lowdim),
                        "meta.json": make_json_bytes(meta_out),
                    }
                )
                total_out += 1

    print(f"Done. Input samples: {total_in}, Output samples: {total_out}")


def main() -> None:
    args = parse_args()
    convert_wds(
        dataset_name=args.dataset_name,
        input_arg=args.input,
        output=args.output,
        maxcount=args.maxcount,
        shard_glob=args.shard_glob,
    )


if __name__ == "__main__":
    main()
