#!/usr/bin/env python3
"""
Example DataLoader for episode-wise sliding-window sampling from WDS shards.
It only samples contiguous frames from the same episode.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import cv2
import numpy as np
from torch.utils.data import DataLoader, IterableDataset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vis.wds_episode_io import default_output_dir, discover_shards, identity_collate, iter_episode_samples, sanitize_filename


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Read WebDataset shards episode-by-episode, build sliding windows "
            "(30 frames with stride 15 by default), and save mosaics."
        )
    )
    parser.add_argument("--input", type=str, required=True, help="Input shard directory, single .tar path, or glob pattern.")
    parser.add_argument("--output", type=str, default=None, help="Output directory. Defaults to <input>/vis_episode_windows.")
    parser.add_argument("--shard-glob", type=str, default="*.tar", help="Glob used when --input points to a directory.")
    parser.add_argument("--window-size", type=int, default=30, help="Frames per sliding window.")
    parser.add_argument("--stride", type=int, default=15, help="Sliding stride in frames.")
    parser.add_argument("--limit-windows", type=int, default=12, help="Maximum number of output windows to render. Use <= 0 for no limit.")
    parser.add_argument("--thumb-size", type=int, default=160, help="Thumbnail size for each frame in the mosaic.")
    parser.add_argument("--columns", type=int, default=6, help="Number of columns in the output mosaic.")
    parser.add_argument("--episode", type=str, default=None, help="Only visualize one target episode_name.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing mosaic PNGs.")
    return parser.parse_args()


def build_window_batch(episode_name: str, episode_frames: List[Dict], start: int, window_size: int) -> Dict:
    window_frames = episode_frames[start : start + window_size]
    frame_indices = np.asarray([frame["frame_idx"] for frame in window_frames], dtype=np.int32)
    batch = {
        "episode_name": episode_name,
        "sample_keys": [frame["meta"].get("sample_key", "") for frame in window_frames],
        "frame_indices": frame_indices,
        "images": np.stack([frame["image"] for frame in window_frames], axis=0),
        "presence": np.asarray([frame["presence"] for frame in window_frames], dtype=np.int8),
        "meta": [frame["meta"] for frame in window_frames],
        "window_start": int(frame_indices[0]),
        "window_end": int(frame_indices[-1]),
        "window_size": window_size,
        "sample_format": (
            window_frames[0]["format"]
            if all(frame["format"] == window_frames[0]["format"] for frame in window_frames)
            else "mixed"
        ),
    }

    for key in (
        "lowdim",
        "state_hand",
        "state_wrist",
        "state_shape",
        "action_hand",
        "action_wrist",
        "action_shape",
        "extrinsic",
        "intrinsic",
    ):
        if all(key in frame for frame in window_frames):
            batch[key] = np.stack([frame[key] for frame in window_frames], axis=0)

    return batch


def emit_episode_windows(
    episode_name: str,
    episode_frames: List[Dict],
    window_size: int,
    stride: int,
    episode_filter: Optional[str] = None,
) -> Iterator[Dict]:
    if not episode_frames:
        return
    if episode_filter is not None and episode_name != episode_filter:
        return
    if len(episode_frames) < window_size:
        return

    for start in range(0, len(episode_frames) - window_size + 1, stride):
        yield build_window_batch(episode_name, episode_frames, start, window_size)


def iter_episode_windows(
    shards: List[Path],
    window_size: int,
    stride: int,
    episode_filter: Optional[str] = None,
) -> Iterator[Dict]:
    for episode_name, episode_frames in iter_episode_samples(shards=shards, episode_filter=episode_filter):
        yield from emit_episode_windows(
            episode_name,
            episode_frames,
            window_size,
            stride,
            episode_filter=episode_filter,
        )


class EpisodeWindowDataset(IterableDataset):
    """Yield one sliding window at a time without mixing frames from different episodes."""

    def __init__(
        self,
        shards: List[Path],
        window_size: int = 30,
        stride: int = 15,
        episode_filter: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.shards = shards
        self.window_size = window_size
        self.stride = stride
        self.episode_filter = episode_filter

    def __iter__(self) -> Iterator[Dict]:
        yield from iter_episode_windows(
            shards=self.shards,
            window_size=self.window_size,
            stride=self.stride,
            episode_filter=self.episode_filter,
        )


def header_image(image_rgb: np.ndarray, header: str, header_height: int = 24) -> np.ndarray:
    canvas = np.zeros((image_rgb.shape[0] + header_height, image_rgb.shape[1], 3), dtype=np.uint8)
    canvas[:header_height] = np.array([20, 20, 20], dtype=np.uint8)
    canvas[header_height:] = image_rgb
    cv2.putText(
        canvas,
        header[:48],
        (6, 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    return canvas


def make_window_mosaic(window_batch: Dict, thumb_size: int, columns: int) -> np.ndarray:
    frames = window_batch["images"]
    frame_indices = window_batch["frame_indices"]
    presence = window_batch["presence"]

    tiles: List[np.ndarray] = []
    for image, frame_idx, pres in zip(frames, frame_indices, presence):
        thumb = cv2.resize(np.asarray(image, dtype=np.uint8), (thumb_size, thumb_size), interpolation=cv2.INTER_AREA)
        tiles.append(header_image(thumb, f"f={int(frame_idx)} p={int(pres)}"))

    rows = math.ceil(len(tiles) / columns)
    tile_h, tile_w = tiles[0].shape[:2]
    mosaic = np.zeros((rows * tile_h, columns * tile_w, 3), dtype=np.uint8)

    for tile_index, tile in enumerate(tiles):
        row = tile_index // columns
        col = tile_index % columns
        y0 = row * tile_h
        x0 = col * tile_w
        mosaic[y0 : y0 + tile_h, x0 : x0 + tile_w] = tile

    title = (
        f"{window_batch['episode_name']} | "
        f"frames {window_batch['window_start']}..{window_batch['window_end']} | "
        f"window={window_batch['window_size']} | "
        f"fmt={window_batch['sample_format']}"
    )
    return header_image(mosaic, title, header_height=36)


def output_path_for_window(output_dir: Path, window_batch: Dict) -> Path:
    episode_dir = output_dir / sanitize_filename(window_batch["episode_name"])
    episode_dir.mkdir(parents=True, exist_ok=True)
    filename = (
        f"{sanitize_filename(window_batch['episode_name'])}"
        f"__{window_batch['window_start']:06d}_{window_batch['window_end']:06d}.png"
    )
    return episode_dir / filename


def main() -> None:
    args = parse_args()
    if args.window_size < 1:
        raise ValueError("--window-size must be >= 1")
    if args.stride < 1:
        raise ValueError("--stride must be >= 1")
    if args.columns < 1:
        raise ValueError("--columns must be >= 1")
    if args.thumb_size < 16:
        raise ValueError("--thumb-size must be >= 16")

    shards = discover_shards(args.input, args.shard_glob)
    output_dir = Path(args.output).resolve() if args.output else default_output_dir(args.input, shards, "vis_episode_windows")
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = EpisodeWindowDataset(
        shards=shards,
        window_size=args.window_size,
        stride=args.stride,
        episode_filter=args.episode,
    )
    dataloader = DataLoader(dataset, batch_size=None, num_workers=0, collate_fn=identity_collate)

    manifest = {
        "input": args.input,
        "output_dir": str(output_dir),
        "window_size": args.window_size,
        "stride": args.stride,
        "columns": args.columns,
        "thumb_size": args.thumb_size,
        "episode_filter": args.episode,
        "windows": [],
    }

    rendered = 0
    for window_batch in dataloader:
        if args.limit_windows > 0 and rendered >= args.limit_windows:
            break

        destination = output_path_for_window(output_dir, window_batch)
        if destination.exists() and not args.overwrite:
            print(f"[skip] {destination}")
        else:
            mosaic = make_window_mosaic(window_batch, thumb_size=args.thumb_size, columns=args.columns)
            if not cv2.imwrite(str(destination), cv2.cvtColor(mosaic, cv2.COLOR_RGB2BGR)):
                raise IOError(f"Failed to write output image: {destination}")
            print(
                f"[save] episode={window_batch['episode_name']} "
                f"frames={window_batch['window_start']}..{window_batch['window_end']} "
                f"-> {destination}"
            )

        manifest["windows"].append(
            {
                "episode_name": window_batch["episode_name"],
                "window_start": int(window_batch["window_start"]),
                "window_end": int(window_batch["window_end"]),
                "frame_count": int(window_batch["images"].shape[0]),
                "output_image": str(destination),
            }
        )
        rendered += 1

    manifest_path = output_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)

    print(f"Rendered {rendered} window(s). Manifest saved to {manifest_path}")


if __name__ == "__main__":
    main()
