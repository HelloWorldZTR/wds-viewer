#!/usr/bin/env python3
"""
Convert HOT3D HumanHand WebDataset shards into the repo's 148D lowdim format.

Usage:
```bash
python HOT3D/convert_hot3d_wds.py \
    --input /share_data/yanruilin/hot3d/complete_wds_presence_fixed/Webdataset/hot3d \
    --output /share_data/zhangtingrui/datasets/hot3d_no_resize
```

Input samples must contain:
  - image.jpg
  - lowdim.npy   (float32, shape=(116,))
  - mano.npy     (float32, shape=(2, 55))  [left, right] [pose(45), shape(10)]
  - meta.json

Optional extra fields such as depth.npy are ignored.

Output samples contain only:
  - image.jpg
  - lowdim.npy   (float32, shape=(148,))
  - meta.json

The output lowdim layout is:
  concat([
      source_lowdim[0:18],     # state_wrist
      mano[0, :45],            # left hand pose
      mano[1, :45],            # right hand pose
      mano[0, 45:55],          # left shape
      mano[1, 45:55],          # right shape
      source_lowdim[96:112],   # extrinsic
      source_lowdim[112:116],  # intrinsic
  ])
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import os
import re
import tarfile
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import cv2


DATASET_NAME = "h2o"
DEFAULT_RESIZE_SHAPE = (384, 384)
SOURCE_LOWDIM_DIM = 116
OUTPUT_LOWDIM_DIM = 148
MANO_SHAPE = (2, 55)

REQUIRED_SUFFIXES = (
    "image.jpg",
    "lowdim.npy",
    "mano.npy",
    "meta.json",
)
KNOWN_SUFFIXES = (
    "image.jpg",
    "depth.npy",
    "lowdim.npy",
    "mano.npy",
    "meta.json",
)

STATE_WRIST_SLICE = slice(0, 18)
EXTRINSIC_SLICE = slice(96, 112)
INTRINSIC_SLICE = slice(112, 116)
FRAME_SUFFIX_RE = re.compile(r"^(?P<episode>.+)_f(?P<frame>\d+)$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert H2O HumanHand WDS shards to strict 148D lowdim-only frame shards."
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
    parser.add_argument(
        "--resize",
        action="store_true",
        help="Resize image.jpg to 384x384 and scale lowdim intrinsics accordingly.",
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
    return "".join(char if char.isalnum() or char in ("-", "_") else "_" for char in str(text))


def parse_member_name(name: str) -> Optional[Tuple[str, str]]:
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
            raise ValueError(f"Incomplete sample in shard={shard_path} key={current_key!r}, missing={missing}")
        yield current_key, current_fields


def decode_npy(npy_bytes: bytes) -> np.ndarray:
    return np.load(io.BytesIO(npy_bytes), allow_pickle=False)


def decode_json(json_bytes: bytes) -> Dict:
    payload = json.loads(json_bytes.decode("utf-8"))
    if not isinstance(payload, dict):
        raise TypeError("meta.json must decode to a JSON object")
    return payload


def make_npy_bytes(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    return buffer.getvalue()


def make_json_bytes(payload: Dict) -> bytes:
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def decode_image(image_bytes: bytes, sample_key: str) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"failed to decode image.jpg for key={sample_key!r}")
    return image


def make_jpeg_bytes(image_bgr: np.ndarray, sample_key: str) -> bytes:
    ok, encoded = cv2.imencode(".jpg", image_bgr)
    if not ok:
        raise ValueError(f"failed to encode image.jpg for key={sample_key!r}")
    return encoded.tobytes()


def _strict_float32_vector(array: np.ndarray, expected_len: int, name: str, sample_key: str) -> np.ndarray:
    arr = np.asarray(array)
    if arr.dtype != np.float32:
        raise TypeError(f"{name} must be float32 for key={sample_key!r}, got {arr.dtype}")
    arr = arr.reshape(-1)
    if arr.shape[0] != expected_len:
        raise ValueError(f"{name} wrong dim for key={sample_key!r}: expected {expected_len}, got {arr.shape[0]}")
    return arr


def decode_source_lowdim(fields: Dict[str, bytes], sample_key: str) -> np.ndarray:
    return _strict_float32_vector(decode_npy(fields["lowdim.npy"]), SOURCE_LOWDIM_DIM, "lowdim", sample_key)


def decode_mano(fields: Dict[str, bytes], sample_key: str) -> np.ndarray:
    mano = np.asarray(decode_npy(fields["mano.npy"]))
    if mano.dtype != np.float32:
        raise TypeError(f"mano must be float32 for key={sample_key!r}, got {mano.dtype}")
    if mano.shape != MANO_SHAPE:
        raise ValueError(f"mano wrong shape for key={sample_key!r}: expected {MANO_SHAPE}, got {mano.shape}")
    return mano


def scale_intrinsic(intrinsic: np.ndarray, original_hw: Tuple[int, int], resized_hw: Tuple[int, int]) -> np.ndarray:
    original_h, original_w = original_hw
    resized_h, resized_w = resized_hw
    if original_h <= 0 or original_w <= 0:
        raise ValueError(f"invalid original image size: {(original_h, original_w)}")

    scale_x = resized_w / float(original_w)
    scale_y = resized_h / float(original_h)
    scaled = intrinsic.copy()
    scaled[0] *= np.float32(scale_x)
    scaled[1] *= np.float32(scale_y)
    scaled[2] *= np.float32(scale_x)
    scaled[3] *= np.float32(scale_y)
    return scaled.astype(np.float32)


def build_lowdim(
    fields: Dict[str, bytes],
    sample_key: str,
    original_hw: Optional[Tuple[int, int]] = None,
    resized_hw: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    source_lowdim = decode_source_lowdim(fields, sample_key)
    mano = decode_mano(fields, sample_key)

    state_wrist = source_lowdim[STATE_WRIST_SLICE].copy()
    state_hand = np.concatenate([mano[0, :45], mano[1, :45]], axis=0).astype(np.float32)
    state_shape = np.concatenate([mano[0, 45:55], mano[1, 45:55]], axis=0).astype(np.float32)
    extrinsic = source_lowdim[EXTRINSIC_SLICE].copy()
    intrinsic = source_lowdim[INTRINSIC_SLICE].copy()
    if original_hw is not None or resized_hw is not None:
        if original_hw is None or resized_hw is None:
            raise ValueError("original_hw and resized_hw must be provided together")
        intrinsic = scale_intrinsic(intrinsic, original_hw=original_hw, resized_hw=resized_hw)

    lowdim = np.concatenate([state_wrist, state_hand, state_shape, extrinsic, intrinsic], axis=0).astype(np.float32)
    if lowdim.shape != (OUTPUT_LOWDIM_DIM,):
        raise ValueError(f"lowdim wrong shape for key={sample_key!r}: expected ({OUTPUT_LOWDIM_DIM},), got {lowdim.shape}")
    return lowdim


def maybe_resize_image(
    image_bytes: bytes,
    sample_key: str,
    resize: bool,
) -> Tuple[bytes, Optional[Tuple[int, int]], Optional[Tuple[int, int]]]:
    if not resize:
        return image_bytes, None, None

    image = decode_image(image_bytes, sample_key)
    original_hw = image.shape[:2]
    resized_hw = DEFAULT_RESIZE_SHAPE
    resized = cv2.resize(
        image,
        (resized_hw[1], resized_hw[0]),
        interpolation=cv2.INTER_AREA,
    )
    return make_jpeg_bytes(resized, sample_key), original_hw, resized_hw


def parse_sample_identity(sample_key: str) -> Tuple[str, int]:
    match = FRAME_SUFFIX_RE.match(str(sample_key))
    if match is None:
        raise ValueError(f"sample key must end with _f<digits>, got {sample_key!r}")
    return match.group("episode"), int(match.group("frame"))


def _require_int(meta: Dict, key: str, sample_key: str) -> int:
    if key not in meta:
        raise KeyError(f"{key} is required in meta for key={sample_key!r}")
    try:
        return int(meta[key])
    except Exception as exc:
        raise ValueError(f"{key} must be an integer for key={sample_key!r}, got {meta[key]!r}") from exc


def compute_out_key_and_meta(meta: Dict, sample_key: str) -> Tuple[str, Dict]:
    episode_name, frame_idx = parse_sample_identity(sample_key)
    episode_idx = _require_int(meta, "episode_index", sample_key)
    presence = _require_int(meta, "presence", sample_key)
    if presence not in (0, 1, 2, 3):
        raise ValueError(f"presence must be one of [0, 1, 2, 3] for key={sample_key!r}, got {presence}")

    meta_out = dict(meta)
    meta_out["dataset_name"] = DATASET_NAME
    meta_out["episode_name"] = episode_name
    meta_out["episode_idx"] = episode_idx
    meta_out["frame_idx"] = frame_idx
    meta_out["presence"] = presence

    out_key = f"{DATASET_NAME}_{sanitize_key(episode_name)}_f{frame_idx:06d}"
    return out_key, meta_out


def convert_wds(input_arg: str, output: str, maxcount: int, shard_glob: str, resize: bool) -> None:
    try:
        import webdataset as wds
    except ImportError as exc:
        raise ImportError("webdataset is required. Please install `webdataset`.") from exc

    shards = discover_shards(input_arg, shard_glob)
    output_pattern = normalize_output_pattern(output)
    print(f"Found {len(shards)} shards")
    print(f"Resize images: {resize} ({DEFAULT_RESIZE_SHAPE[1]}x{DEFAULT_RESIZE_SHAPE[0]})")
    print(f"Writing converted shards to: {output_pattern}")

    total_in = 0
    total_out = 0

    with wds.ShardWriter(output_pattern, maxcount=maxcount) as sink:
        for shard_idx, shard_path in enumerate(shards):
            print(f"[{shard_idx + 1}/{len(shards)}] Reading {shard_path}")
            for sample_key, fields in iter_samples_in_shard(shard_path):
                total_in += 1
                meta_in = decode_json(fields["meta.json"])
                image_bytes, original_hw, resized_hw = maybe_resize_image(fields["image.jpg"], sample_key, resize=resize)
                lowdim = build_lowdim(
                    fields,
                    sample_key,
                    original_hw=original_hw,
                    resized_hw=resized_hw,
                )
                out_key, meta_out = compute_out_key_and_meta(meta_in, sample_key)
                sink.write(
                    {
                        "__key__": out_key,
                        "image.jpg": image_bytes,
                        "lowdim.npy": make_npy_bytes(lowdim),
                        "meta.json": make_json_bytes(meta_out),
                    }
                )
                total_out += 1

    print(f"Done. Input samples: {total_in}, Output samples: {total_out}")


def main() -> None:
    args = parse_args()
    convert_wds(
        input_arg=args.input,
        output=args.output,
        maxcount=args.maxcount,
        shard_glob=args.shard_glob,
        resize=args.resize,
    )


if __name__ == "__main__":
    main()
