#!/usr/bin/env python3
"""Sample and visualize WebDataset shards with MANO overlays."""

import argparse
import glob
import io
import json
import random
import tarfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from mano_render import (
    get_cached_mano_layers,
    render_hand_on_frame,
    split_mano_params,
    split_shape_params,
    split_wrist_params,
)


LEGACY_SUFFIXES = (
    "image.jpg",
    "state_hand.npy",
    "state_wrist.npy",
    "state_shape.npy",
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
LEGACY_RENDER_FIELDS = {"state_hand.npy", "state_wrist.npy", "extrinsic.npy", "intrinsic.npy"}
LOWDIM_DIM = 148
LOWDIM_SLICES = {
    "state_wrist": slice(0, 18),
    "state_hand": slice(18, 108),
    "state_shape": slice(108, 128),
    "extrinsic": slice(128, 144),
    "intrinsic": slice(144, 148),
}
LEFT_TRANSLATION_SLICE = slice(0, 3)
RIGHT_TRANSLATION_SLICE = slice(3, 6)
LEFT_ROTATION_SLICE = slice(6, 12)
RIGHT_ROTATION_SLICE = slice(12, 18)
LEFT_HAND_SLICE = slice(0, 45)
RIGHT_HAND_SLICE = slice(45, 90)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sample and visualize MANO overlays from WebDataset tar shards."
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
        default=None,
        help="Output directory. Defaults to <input>/vis_samples or the input parent directory.",
    )
    parser.add_argument(
        "--samples-per-shard",
        type=int,
        default=4,
        help="Random samples to render from each shard.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20260402,
        help="Random seed for reproducible sampling.",
    )
    parser.add_argument(
        "--shard-glob",
        type=str,
        default="*.tar",
        help="Glob used when --input points to a directory.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing rendered PNGs.",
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


def default_output_dir(input_arg: str, shards: List[Path]) -> Path:
    input_path = Path(input_arg)
    if input_path.is_dir():
        return (input_path / "vis_samples").resolve()
    if input_path.is_file():
        return (input_path.parent / "vis_samples").resolve()
    return (shards[0].parent / "vis_samples").resolve()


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


def load_tar_samples(shard_path: Path) -> Tuple[Dict[str, Dict[str, bytes]], List[str]]:
    grouped: Dict[str, Dict[str, bytes]] = defaultdict(dict)
    incomplete_keys: List[str] = []
    current_unkeyed_index = 0
    current_unkeyed_key: Optional[str] = None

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
                if current_unkeyed_key is None:
                    current_unkeyed_key = next_unkeyed_key()
                elif suffix in grouped[current_unkeyed_key]:
                    current_unkeyed_index += 1
                    current_unkeyed_key = next_unkeyed_key()
                sample_key = current_unkeyed_key
            grouped[sample_key][suffix] = extracted.read()

    complete: Dict[str, Dict[str, bytes]] = {}
    for sample_key, fields in grouped.items():
        if is_renderable_sample(fields):
            complete[sample_key] = fields
        else:
            incomplete_keys.append(sample_key)
    return complete, sorted(incomplete_keys)


def decode_jpeg(image_bytes: bytes) -> np.ndarray:
    encoded = np.frombuffer(image_bytes, dtype=np.uint8)
    image_bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError("Failed to decode image.jpg")
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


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


def sanitize_filename(text: str) -> str:
    return "".join(char if char.isalnum() or char in ("-", "_", ".") else "_" for char in text)


def header_image(image_rgb: np.ndarray, header: str) -> np.ndarray:
    header_height = 34
    canvas = np.zeros((image_rgb.shape[0] + header_height, image_rgb.shape[1], 3), dtype=np.uint8)
    canvas[:header_height] = np.array([24, 24, 24], dtype=np.uint8)
    canvas[header_height:] = image_rgb
    cv2.putText(
        canvas,
        header[:120],
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )
    return canvas


def is_renderable_sample(fields: Dict[str, bytes]) -> bool:
    if not REQUIRED_CORE_FIELDS.issubset(fields):
        return False
    if "lowdim.npy" in fields:
        return True
    return LEGACY_RENDER_FIELDS.issubset(fields)


def split_lowdim(lowdim: np.ndarray) -> Dict[str, np.ndarray]:
    vector = np.asarray(lowdim, dtype=np.float32).reshape(-1)
    if vector.shape != (LOWDIM_DIM,):
        raise ValueError(f"Invalid lowdim shape: expected ({LOWDIM_DIM},), got {vector.shape}")
    return {
        name: vector[field_slice].copy()
        for name, field_slice in LOWDIM_SLICES.items()
    }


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


def decode_sample(fields: Dict[str, bytes]) -> Dict:
    meta = decode_json(fields["meta.json"])
    sample = {
        "image": decode_jpeg(fields["image.jpg"]),
        "meta": meta,
        "state_shape": np.zeros(20, dtype=np.float32),
        "presence": scalar_int(meta.get("presence"), default=3),
        "format": "lowdim" if "lowdim.npy" in fields else "legacy",
    }

    if "lowdim.npy" in fields:
        lowdim = decode_npy(fields["lowdim.npy"]).astype(np.float32)
        sample["lowdim"] = lowdim
        sample.update(split_lowdim(lowdim))
        sample["presence"] = infer_presence_from_slices(sample["state_hand"], sample["state_wrist"])
    else:
        sample["state_hand"] = decode_npy(fields["state_hand.npy"]).astype(np.float32)
        sample["state_wrist"] = decode_npy(fields["state_wrist.npy"]).astype(np.float32)
        sample["extrinsic"] = decode_npy(fields["extrinsic.npy"]).astype(np.float32)
        sample["intrinsic"] = decode_npy(fields["intrinsic.npy"]).astype(np.float32)

    if "state_shape.npy" in fields:
        sample["state_shape"] = decode_npy(fields["state_shape.npy"]).astype(np.float32)
    if "presence.npy" in fields:
        sample["presence"] = scalar_int(decode_npy(fields["presence.npy"]), default=sample["presence"])

    return sample


def render_sample(sample: Dict, mano_layers) -> np.ndarray:
    rendered = render_hand_on_frame(
        frame=sample["image"],
        mano_params=split_mano_params(sample["state_hand"]),
        wrist_params=split_wrist_params(sample["state_wrist"]),
        extrinsic=sample["extrinsic"],
        intrinsic=sample["intrinsic"],
        presence=sample["presence"],
        shape_params=split_shape_params(sample["state_shape"]),
        mano_layers=mano_layers,
    )
    return rendered


def output_path_for_sample(output_dir: Path, shard_name: str, sample_key: str) -> Path:
    shard_dir = output_dir / sanitize_filename(shard_name)
    shard_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{sanitize_filename(shard_name)}__{sanitize_filename(sample_key)}.png"
    return shard_dir / filename


def render_shard(
    shard_path: Path,
    output_dir: Path,
    samples_per_shard: int,
    shard_seed: int,
    overwrite: bool,
    mano_layers,
) -> Dict:
    complete_samples, incomplete_keys = load_tar_samples(shard_path)
    sample_keys = sorted(complete_samples.keys())
    rng = random.Random(shard_seed)
    selected_keys = sample_keys if len(sample_keys) <= samples_per_shard else sorted(
        rng.sample(sample_keys, samples_per_shard)
    )

    outputs: List[str] = []
    for sample_key in selected_keys:
        destination = output_path_for_sample(output_dir, shard_path.stem, sample_key)
        if destination.exists() and not overwrite:
            outputs.append(str(destination))
            continue

        sample = decode_sample(complete_samples[sample_key])
        rendered = render_sample(sample, mano_layers)
        header = f"{sample['format']} presence={sample['presence']}"
        rendered = header_image(rendered, header)
        rendered_bgr = cv2.cvtColor(rendered, cv2.COLOR_RGB2BGR)
        if not cv2.imwrite(str(destination), rendered_bgr):
            raise IOError(f"Failed to write output image: {destination}")
        outputs.append(str(destination))

    return {
        "input_shard": str(shard_path),
        "total_grouped_samples": len(complete_samples) + len(incomplete_keys),
        "complete_samples": len(complete_samples),
        "incomplete_samples": len(incomplete_keys),
        "sampled_keys": selected_keys,
        "output_images": outputs,
        "skipped_incomplete_keys": incomplete_keys,
    }


def main() -> None:
    args = parse_args()
    if args.samples_per_shard < 1:
        raise ValueError("--samples-per-shard must be >= 1")

    shards = discover_shards(args.input, args.shard_glob)
    output_dir = Path(args.output).resolve() if args.output else default_output_dir(args.input, shards)
    output_dir.mkdir(parents=True, exist_ok=True)

    mano_layers = get_cached_mano_layers()
    manifest = {
        "input": args.input,
        "output_dir": str(output_dir),
        "samples_per_shard": args.samples_per_shard,
        "seed": args.seed,
        "overwrite": args.overwrite,
        "shards": [],
    }

    for shard_index, shard_path in enumerate(shards):
        shard_seed = args.seed + shard_index
        print(f"[{shard_index + 1}/{len(shards)}] Processing {shard_path}")
        shard_record = render_shard(
            shard_path=shard_path,
            output_dir=output_dir,
            samples_per_shard=args.samples_per_shard,
            shard_seed=shard_seed,
            overwrite=args.overwrite,
            mano_layers=mano_layers,
        )
        manifest["shards"].append(shard_record)
        print(
            f"  complete={shard_record['complete_samples']} "
            f"incomplete={shard_record['incomplete_samples']} "
            f"rendered={len(shard_record['output_images'])}"
        )

    manifest_path = output_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)
    print(f"Saved manifest to {manifest_path}")


if __name__ == "__main__":
    main()
