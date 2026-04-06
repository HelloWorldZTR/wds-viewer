#!/usr/bin/env python3
"""
Repair OakInk2 lowdim WebDataset presence labels by checking MANO joint visibility.

Input samples are expected to contain:
  - image.jpg
  - lowdim.npy  (float32, shape=(148,))
  - meta.json   (includes presence)

Output samples preserve the same format and sample keys, but:
  - meta["presence"] is updated when a present hand has too many invisible joints
  - lowdim hand/wrist slices are re-masked to match the repaired presence

When --debug is enabled, the script saves side-by-side MANO renders for the
first repaired samples.
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import os
import sys
import tarfile
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import cv2
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
VIS_DIR = REPO_ROOT / "vis"
if str(VIS_DIR) not in sys.path:
    sys.path.insert(0, str(VIS_DIR))

from mano_render import (  # type: ignore
    generate_mano_mesh,
    get_cached_mano_layers,
    parse_intrinsics,
    project_points,
    render_hand_on_frame,
    rot6_to_rotmat,
    rotmat_to_axisangle,
    split_mano_params,
    split_shape_params,
    split_wrist_params,
)


LOWDIM_DIM = 148
KNOWN_SUFFIXES = ("image.jpg", "lowdim.npy", "meta.json")
REQUIRED_FIELDS = {"image.jpg", "lowdim.npy", "meta.json"}

STATE_WRIST_SLICE = slice(0, 18)
STATE_HAND_SLICE = slice(18, 108)
STATE_SHAPE_SLICE = slice(108, 128)
EXTRINSIC_SLICE = slice(128, 144)
INTRINSIC_SLICE = slice(144, 148)

LEFT_TRANSLATION_SLICE = slice(0, 3)
RIGHT_TRANSLATION_SLICE = slice(3, 6)
LEFT_ROTATION_SLICE = slice(6, 12)
RIGHT_ROTATION_SLICE = slice(12, 18)
LEFT_HAND_SLICE = slice(0, 45)
RIGHT_HAND_SLICE = slice(45, 90)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Repair OakInk2 lowdim WebDataset presence labels using MANO joint visibility."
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
        help="Maximum samples per output shard.",
    )
    parser.add_argument(
        "--shard-glob",
        type=str,
        default="*.tar",
        help="Glob used when --input points to a directory.",
    )
    parser.add_argument(
        "--visibility-threshold",
        type=int,
        default=20,
        help="A hand is marked absent when invisible joint count is >= this threshold.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Export before/after renders for repaired samples.",
    )
    parser.add_argument(
        "--debug-output-dir",
        type=str,
        default=None,
        help="Directory for debug visualizations. Defaults next to the output shards.",
    )
    parser.add_argument(
        "--debug-limit",
        type=int,
        default=10,
        help="Maximum number of repaired debug visualizations to save.",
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


def default_debug_output_dir(output: str) -> Path:
    output_path = Path(output)
    if output.endswith(os.sep) or output_path.is_dir():
        return (output_path / "presence_fix_debug").resolve()
    if "%" in output_path.name:
        return (output_path.parent / f"{output_path.stem}_debug").resolve()
    if output_path.suffix == ".tar":
        return (output_path.parent / f"{output_path.stem}_debug").resolve()
    return (output_path.parent / f"{output_path.name}_debug").resolve()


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
                    if REQUIRED_FIELDS.issubset(current_fields):
                        yield current_key, current_fields
                    else:
                        missing = sorted(REQUIRED_FIELDS.difference(current_fields))
                        raise ValueError(
                            f"Incomplete unkeyed sample in shard={shard_path}, missing={missing}"
                        )
                    current_unkeyed_index += 1
                    current_key = next_unkeyed_key()
                    current_fields = {}
                sample_key = current_key

            if current_key is None:
                current_key = sample_key
            elif sample_key != current_key:
                if REQUIRED_FIELDS.issubset(current_fields):
                    yield current_key, current_fields
                else:
                    missing = sorted(REQUIRED_FIELDS.difference(current_fields))
                    raise ValueError(
                        f"Incomplete sample in shard={shard_path} key={current_key!r}, missing={missing}"
                    )
                current_key = sample_key
                current_fields = {}

            current_fields[suffix] = extracted.read()

    if current_key is not None:
        if REQUIRED_FIELDS.issubset(current_fields):
            yield current_key, current_fields
        else:
            missing = sorted(REQUIRED_FIELDS.difference(current_fields))
            raise ValueError(
                f"Incomplete sample in shard={shard_path} key={current_key!r}, missing={missing}"
            )


def decode_npy(npy_bytes: bytes) -> np.ndarray:
    return np.load(io.BytesIO(npy_bytes), allow_pickle=False)


def decode_json(json_bytes: bytes) -> Dict:
    return json.loads(json_bytes.decode("utf-8"))


def decode_jpeg(image_bytes: bytes) -> np.ndarray:
    encoded = np.frombuffer(image_bytes, dtype=np.uint8)
    image_bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError("Failed to decode image.jpg")
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def make_npy_bytes(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, np.asarray(array), allow_pickle=False)
    return buffer.getvalue()


def make_json_bytes(payload: Dict) -> bytes:
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def scalar_int(value, default: int = 3) -> int:
    if value is None:
        return default
    try:
        return int(np.asarray(value).reshape(-1)[0])
    except Exception:
        return default


def sanitize_filename(text: str) -> str:
    return "".join(char if char.isalnum() or char in ("-", "_", ".") else "_" for char in str(text))


def split_lowdim(lowdim: np.ndarray) -> Dict[str, np.ndarray]:
    vector = np.asarray(lowdim, dtype=np.float32).reshape(-1)
    if vector.shape != (LOWDIM_DIM,):
        raise ValueError(f"Invalid lowdim shape: expected ({LOWDIM_DIM},), got {vector.shape}")

    return {
        "lowdim": vector.copy(),
        "state_wrist": vector[STATE_WRIST_SLICE].copy(),
        "state_hand": vector[STATE_HAND_SLICE].copy(),
        "state_shape": vector[STATE_SHAPE_SLICE].copy(),
        "extrinsic": vector[EXTRINSIC_SLICE].copy(),
        "intrinsic": vector[INTRINSIC_SLICE].copy(),
    }


def compose_lowdim(
    state_wrist: np.ndarray,
    state_hand: np.ndarray,
    state_shape: np.ndarray,
    extrinsic: np.ndarray,
    intrinsic: np.ndarray,
) -> np.ndarray:
    lowdim = np.concatenate(
        [
            np.asarray(state_wrist, dtype=np.float32).reshape(18),
            np.asarray(state_hand, dtype=np.float32).reshape(90),
            np.asarray(state_shape, dtype=np.float32).reshape(20),
            np.asarray(extrinsic, dtype=np.float32).reshape(16),
            np.asarray(intrinsic, dtype=np.float32).reshape(4),
        ],
        axis=0,
    ).astype(np.float32, copy=False)
    if lowdim.shape != (LOWDIM_DIM,):
        raise ValueError(f"Invalid lowdim shape after rebuild: expected ({LOWDIM_DIM},), got {lowdim.shape}")
    return lowdim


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


def resolve_presence(meta: Dict, state_hand: np.ndarray, state_wrist: np.ndarray) -> int:
    inferred_presence = infer_presence_from_slices(state_hand, state_wrist)
    presence = scalar_int(meta.get("presence"), default=inferred_presence)
    if presence not in (0, 1, 2, 3):
        return inferred_presence
    return presence


def apply_presence_mask(
    state_hand: np.ndarray,
    state_wrist: np.ndarray,
    presence: int,
) -> Tuple[np.ndarray, np.ndarray]:
    masked_hand = np.asarray(state_hand, dtype=np.float32).reshape(90).copy()
    masked_wrist = np.asarray(state_wrist, dtype=np.float32).reshape(18).copy()

    if presence == 1:
        masked_hand[RIGHT_HAND_SLICE] = 0.0
        masked_wrist[RIGHT_TRANSLATION_SLICE] = 0.0
        masked_wrist[RIGHT_ROTATION_SLICE] = 0.0
    elif presence == 2:
        masked_hand[LEFT_HAND_SLICE] = 0.0
        masked_wrist[LEFT_TRANSLATION_SLICE] = 0.0
        masked_wrist[LEFT_ROTATION_SLICE] = 0.0
    elif presence == 0:
        masked_hand[:] = 0.0
        masked_wrist[:] = 0.0
    elif presence == 3:
        pass
    else:
        raise ValueError(f"presence must be 0/1/2/3, got {presence}")

    return masked_hand, masked_wrist


def presence_has_side(presence: int, side: str) -> bool:
    if side == "left":
        return presence in (1, 3)
    if side == "right":
        return presence in (2, 3)
    raise ValueError(f"Unsupported side={side!r}")


def clear_presence_side(presence: int, side: str) -> int:
    if side == "left":
        return presence & 2
    if side == "right":
        return presence & 1
    raise ValueError(f"Unsupported side={side!r}")


def count_invisible_joints(
    side: str,
    mano_params: Dict[str, np.ndarray],
    wrist_params: Dict[str, np.ndarray],
    shape_params: Dict[str, np.ndarray],
    extrinsic: np.ndarray,
    intrinsic: np.ndarray,
    image_shape: Tuple[int, int, int],
    mano_layers,
) -> int:
    pose = np.asarray(mano_params[side], dtype=np.float32)
    translation = np.asarray(wrist_params[f"{side}_translation"], dtype=np.float32)
    rot6 = np.asarray(wrist_params[f"{side}_rotation"], dtype=np.float32)
    shape = np.asarray(shape_params[side], dtype=np.float32)

    rotmat = rot6_to_rotmat(rot6)
    axis_angle = rotmat_to_axisangle(rotmat)
    _, joints_world = generate_mano_mesh(mano_layers[side], pose, axis_angle, translation, shape)
    if joints_world is None:
        raise ValueError(f"MANO joints are unavailable for side={side}")

    extrinsic_arr = np.asarray(extrinsic, dtype=np.float32)
    extrinsic_4x4 = extrinsic_arr.reshape(4, 4) if extrinsic_arr.shape == (16,) else extrinsic_arr
    if extrinsic_4x4.shape != (4, 4):
        raise ValueError(f"Invalid extrinsic shape: {extrinsic_arr.shape}")

    parsed_intrinsic = parse_intrinsics(intrinsic)
    if parsed_intrinsic is None:
        fx, fy, cx, cy = 384.0, 384.0, 192.0, 192.0
    else:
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
    return int(np.count_nonzero(~visible))


def build_debug_canvas(
    sample_key: str,
    image_rgb: np.ndarray,
    state_hand: np.ndarray,
    state_wrist: np.ndarray,
    state_shape: np.ndarray,
    extrinsic: np.ndarray,
    intrinsic: np.ndarray,
    original_presence: int,
    repaired_presence: int,
    left_invisible: Optional[int],
    right_invisible: Optional[int],
    mano_layers,
) -> np.ndarray:
    mano_params = split_mano_params(state_hand)
    wrist_params = split_wrist_params(state_wrist)
    shape_params = split_shape_params(state_shape)

    before = render_hand_on_frame(
        frame=image_rgb,
        mano_params=mano_params,
        wrist_params=wrist_params,
        extrinsic=extrinsic,
        intrinsic=intrinsic,
        presence=original_presence,
        shape_params=shape_params,
        mano_layers=mano_layers,
    )
    after = render_hand_on_frame(
        frame=image_rgb,
        mano_params=mano_params,
        wrist_params=wrist_params,
        extrinsic=extrinsic,
        intrinsic=intrinsic,
        presence=repaired_presence,
        shape_params=shape_params,
        mano_layers=mano_layers,
    )

    canvas = np.concatenate([before, after], axis=1)
    header_height = 72
    full = np.zeros((canvas.shape[0] + header_height, canvas.shape[1], 3), dtype=np.uint8)
    full[:header_height] = np.array([24, 24, 24], dtype=np.uint8)
    full[header_height:] = canvas

    left_text = "n/a" if left_invisible is None else str(left_invisible)
    right_text = "n/a" if right_invisible is None else str(right_invisible)
    lines = [
        f"{sample_key}  presence {original_presence} -> {repaired_presence}",
        f"invisible joints: left={left_text}, right={right_text}",
        "left: original presence render    right: repaired presence render",
    ]
    for idx, line in enumerate(lines):
        cv2.putText(
            full,
            line[:180],
            (10, 22 + idx * 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )
    return cv2.cvtColor(full, cv2.COLOR_RGB2BGR)


def maybe_save_debug_render(
    debug_dir: Optional[Path],
    debug_saved: int,
    debug_limit: int,
    sample_key: str,
    image_rgb: np.ndarray,
    parts: Dict[str, np.ndarray],
    original_presence: int,
    repaired_presence: int,
    left_invisible: Optional[int],
    right_invisible: Optional[int],
    mano_layers,
) -> int:
    if debug_dir is None or debug_saved >= debug_limit:
        return debug_saved

    canvas = build_debug_canvas(
        sample_key=sample_key,
        image_rgb=image_rgb,
        state_hand=parts["state_hand"],
        state_wrist=parts["state_wrist"],
        state_shape=parts["state_shape"],
        extrinsic=parts["extrinsic"],
        intrinsic=parts["intrinsic"],
        original_presence=original_presence,
        repaired_presence=repaired_presence,
        left_invisible=left_invisible,
        right_invisible=right_invisible,
        mano_layers=mano_layers,
    )

    filename = (
        f"{debug_saved:02d}_"
        f"{sanitize_filename(sample_key)}_"
        f"p{original_presence}_to_{repaired_presence}.png"
    )
    destination = debug_dir / filename
    if not cv2.imwrite(str(destination), canvas):
        raise IOError(f"Failed to write debug render: {destination}")
    return debug_saved + 1


def repair_presence_for_sample(
    sample_key: str,
    fields: Dict[str, bytes],
    mano_layers,
    visibility_threshold: int,
) -> Dict[str, object]:
    meta = decode_json(fields["meta.json"])
    parts = split_lowdim(decode_npy(fields["lowdim.npy"]).astype(np.float32))
    original_presence = resolve_presence(meta, parts["state_hand"], parts["state_wrist"])
    repaired_presence = int(original_presence)

    image_rgb: Optional[np.ndarray] = None
    left_invisible: Optional[int] = None
    right_invisible: Optional[int] = None
    warnings: List[str] = []

    if original_presence != 0:
        image_rgb = decode_jpeg(fields["image.jpg"])
        mano_params = split_mano_params(parts["state_hand"])
        wrist_params = split_wrist_params(parts["state_wrist"])
        shape_params = split_shape_params(parts["state_shape"])

        for side in ("left", "right"):
            if not presence_has_side(original_presence, side):
                continue
            try:
                invisible_count = count_invisible_joints(
                    side=side,
                    mano_params=mano_params,
                    wrist_params=wrist_params,
                    shape_params=shape_params,
                    extrinsic=parts["extrinsic"],
                    intrinsic=parts["intrinsic"],
                    image_shape=image_rgb.shape,
                    mano_layers=mano_layers,
                )
                if side == "left":
                    left_invisible = invisible_count
                else:
                    right_invisible = invisible_count

                if invisible_count >= visibility_threshold:
                    repaired_presence = clear_presence_side(repaired_presence, side)
            except Exception as exc:
                warnings.append(f"sample={sample_key} side={side}: {exc}")

    masked_hand, masked_wrist = apply_presence_mask(
        parts["state_hand"], parts["state_wrist"], repaired_presence
    )
    lowdim_out = compose_lowdim(
        state_wrist=masked_wrist,
        state_hand=masked_hand,
        state_shape=parts["state_shape"],
        extrinsic=parts["extrinsic"],
        intrinsic=parts["intrinsic"],
    )

    meta_out = dict(meta)
    meta_out["presence"] = int(repaired_presence)

    return {
        "meta_out": meta_out,
        "lowdim_out": lowdim_out,
        "original_presence": original_presence,
        "repaired_presence": repaired_presence,
        "left_invisible": left_invisible,
        "right_invisible": right_invisible,
        "image_rgb": image_rgb,
        "parts": parts,
        "warnings": warnings,
    }


def convert_dataset(
    input_arg: str,
    output: str,
    maxcount: int,
    shard_glob: str,
    visibility_threshold: int,
    debug: bool,
    debug_output_dir: Optional[str],
    debug_limit: int,
) -> None:
    try:
        import webdataset as wds
    except ImportError as exc:
        raise ImportError("webdataset is required. Please install `webdataset`.") from exc

    if visibility_threshold < 0:
        raise ValueError("--visibility-threshold must be >= 0")
    if maxcount <= 0:
        raise ValueError("--maxcount must be > 0")
    if debug_limit < 0:
        raise ValueError("--debug-limit must be >= 0")

    mano_layers = get_cached_mano_layers()
    if mano_layers is None:
        raise RuntimeError("MANO layers are unavailable. Please ensure manopth and MANO models are configured.")

    shards = discover_shards(input_arg, shard_glob)
    output_pattern = normalize_output_pattern(output)

    debug_dir: Optional[Path] = None
    if debug:
        debug_dir = Path(debug_output_dir).resolve() if debug_output_dir else default_debug_output_dir(output)
        debug_dir.mkdir(parents=True, exist_ok=True)

    print(f"Found {len(shards)} input shards")
    print(f"Writing repaired shards to: {output_pattern}")
    print(f"Visibility threshold: invisible joints >= {visibility_threshold}")
    if debug_dir is not None:
        print(f"Debug renders: {debug_dir} (limit={debug_limit})")

    total_in = 0
    total_out = 0
    repaired_samples = 0
    left_removed = 0
    right_removed = 0
    warnings_seen = 0
    debug_saved = 0

    with wds.ShardWriter(output_pattern, maxcount=maxcount) as sink:
        for shard_idx, shard_path in enumerate(shards):
            print(f"[{shard_idx + 1}/{len(shards)}] Reading {shard_path}")
            shard_total = 0
            shard_repaired = 0

            for sample_key, fields in iter_samples_in_shard(shard_path):
                total_in += 1
                shard_total += 1

                repair = repair_presence_for_sample(
                    sample_key=sample_key,
                    fields=fields,
                    mano_layers=mano_layers,
                    visibility_threshold=visibility_threshold,
                )
                original_presence = int(repair["original_presence"])
                repaired_presence = int(repair["repaired_presence"])

                for warning in repair["warnings"]:
                    warnings_seen += 1
                    if warnings_seen <= 10:
                        print(f"  Warning: {warning}")

                if original_presence != repaired_presence:
                    repaired_samples += 1
                    shard_repaired += 1
                    if presence_has_side(original_presence, "left") and not presence_has_side(repaired_presence, "left"):
                        left_removed += 1
                    if presence_has_side(original_presence, "right") and not presence_has_side(repaired_presence, "right"):
                        right_removed += 1

                    if debug_dir is not None and debug_saved < debug_limit:
                        image_rgb = repair["image_rgb"]
                        if image_rgb is None:
                            image_rgb = decode_jpeg(fields["image.jpg"])
                        debug_saved = maybe_save_debug_render(
                            debug_dir=debug_dir,
                            debug_saved=debug_saved,
                            debug_limit=debug_limit,
                            sample_key=sample_key,
                            image_rgb=image_rgb,
                            parts=repair["parts"],
                            original_presence=original_presence,
                            repaired_presence=repaired_presence,
                            left_invisible=repair["left_invisible"],
                            right_invisible=repair["right_invisible"],
                            mano_layers=mano_layers,
                        )

                sink.write(
                    {
                        "__key__": sample_key,
                        "image.jpg": fields["image.jpg"],
                        "lowdim.npy": make_npy_bytes(repair["lowdim_out"]),
                        "meta.json": make_json_bytes(repair["meta_out"]),
                    }
                )
                total_out += 1

            print(f"  samples={shard_total} repaired={shard_repaired}")

    print(
        "Done. "
        f"input_samples={total_in} output_samples={total_out} repaired_samples={repaired_samples} "
        f"left_removed={left_removed} right_removed={right_removed} warnings={warnings_seen}"
    )
    if debug_dir is not None:
        print(f"Saved {debug_saved} debug renders to {debug_dir}")


def main() -> None:
    args = parse_args()
    convert_dataset(
        input_arg=args.input,
        output=args.output,
        maxcount=args.maxcount,
        shard_glob=args.shard_glob,
        visibility_threshold=args.visibility_threshold,
        debug=args.debug,
        debug_output_dir=args.debug_output_dir,
        debug_limit=args.debug_limit,
    )


if __name__ == "__main__":
    main()
