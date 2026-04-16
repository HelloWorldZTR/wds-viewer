#!/usr/bin/env python3
"""
Repack tar shards so that each episode lives in exactly one output shard.

Usage:
python scripts/repack_episode_aligned_shards.py \
  --input /share_data/zhangtingrui/datasets/taco_v2 \
  --output-dir /share_data/zhangtingrui/datasets/taco_v2_episode_aligned \
  --max-samples-per-shard 20000
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataloader.utils import decode_json, discover_shards, make_episode_key  # noqa: E402
from dataloader.webdataset import iter_lowdim_samples_in_shard, validate_converted_meta  # noqa: E402

EPISODE_ID = Tuple[str, int, str]
FIELD_ORDER = ("image.jpg", "lowdim.npy", "meta.json")


@dataclass
class SampleRecord:
    sample_key: str
    frame_idx: int
    fields: Dict[str, bytes]


@dataclass
class EpisodeRecord:
    episode_id: EPISODE_ID
    samples: list[SampleRecord]


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Repack tar shards into episode-aligned shards")
    p.add_argument("--input", type=str, required=True, help="input tar dir, single tar, or glob")
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--shard-glob", type=str, default="*.tar")
    p.add_argument("--prefix", type=str, default="shard")
    p.add_argument(
        "--max-samples-per-shard",
        type=int,
        default=20000,
        help="soft limit; shard rotation only happens between episodes",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="remove existing generated output tar files with the same prefix",
    )
    return p.parse_args()


def _episode_info_from_fields(sample_key: str, fields: Dict[str, bytes]) -> tuple[EPISODE_ID, int]:
    meta = validate_converted_meta(decode_json(fields["meta.json"]), sample_key)
    episode_id = (
        str(meta["dataset_name"]),
        int(meta["episode_idx"]),
        str(meta["episode_name_normalized"]),
    )
    return episode_id, int(meta["frame_idx"])


def _tarinfo(name: str, data: bytes) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name=name)
    info.size = len(data)
    info.mode = 0o644
    info.mtime = 0
    return info


def _iter_episode_records(shards: Iterable[Path]) -> Iterable[EpisodeRecord]:
    current_episode_id: Optional[EPISODE_ID] = None
    current_samples: list[SampleRecord] = []
    closed_episodes: set[EPISODE_ID] = set()

    for shard_path in shards:
        print(f"scan {shard_path}", flush=True)
        for sample_key, fields in iter_lowdim_samples_in_shard(shard_path):
            episode_id, frame_idx = _episode_info_from_fields(sample_key, fields)
            if current_episode_id is None:
                current_episode_id = episode_id
            elif episode_id != current_episode_id:
                closed_episodes.add(current_episode_id)
                yield EpisodeRecord(current_episode_id, current_samples)
                if episode_id in closed_episodes:
                    raise RuntimeError(
                        "episode reappeared after it was already flushed; input shards are not episode-contiguous: "
                        f"{episode_id}"
                    )
                current_episode_id = episode_id
                current_samples = []

            current_samples.append(
                SampleRecord(
                    sample_key=sample_key,
                    frame_idx=frame_idx,
                    fields=fields,
                )
            )

    if current_episode_id is not None:
        yield EpisodeRecord(current_episode_id, current_samples)


class EpisodeShardWriter:
    def __init__(
        self,
        output_dir: Path,
        *,
        prefix: str,
        max_samples_per_shard: int,
    ) -> None:
        self.output_dir = output_dir
        self.prefix = prefix
        self.max_samples_per_shard = int(max_samples_per_shard)
        self.shard_index = 0
        self.current_tar: tarfile.TarFile | None = None
        self.current_path: Path | None = None
        self.current_num_samples = 0
        self.current_num_episodes = 0
        self.total_num_samples = 0
        self.total_num_episodes = 0
        self.shard_manifest: list[dict[str, object]] = []
        self.episode_manifest: list[dict[str, object]] = []

    def _open_next_shard(self) -> None:
        self.current_path = self.output_dir / f"{self.prefix}-{self.shard_index:06d}.tar"
        self.current_tar = tarfile.open(self.current_path, "w")
        self.current_num_samples = 0
        self.current_num_episodes = 0
        self.shard_index += 1
        print(f"write {self.current_path}", flush=True)

    def _close_current_shard(self) -> None:
        if self.current_tar is None or self.current_path is None:
            return
        self.current_tar.close()
        self.shard_manifest.append(
            {
                "name": self.current_path.name,
                "num_episodes": self.current_num_episodes,
                "num_samples": self.current_num_samples,
            }
        )
        self.current_tar = None
        self.current_path = None
        self.current_num_samples = 0
        self.current_num_episodes = 0

    def _ensure_room(self, next_episode_samples: int) -> None:
        if self.current_tar is None:
            self._open_next_shard()
            return
        if self.max_samples_per_shard <= 0:
            return
        if self.current_num_samples == 0:
            return
        if self.current_num_samples + next_episode_samples <= self.max_samples_per_shard:
            return
        self._close_current_shard()
        self._open_next_shard()

    def write_episode(self, record: EpisodeRecord) -> None:
        ordered = sorted(record.samples, key=lambda sample: sample.frame_idx)
        if not ordered:
            return

        frame_indices = [sample.frame_idx for sample in ordered]
        if len(frame_indices) != len(set(frame_indices)):
            raise RuntimeError(f"duplicate frame_idx found in episode {record.episode_id}")

        self._ensure_room(len(ordered))
        if self.current_tar is None or self.current_path is None:
            raise RuntimeError("writer is not initialized")

        if self.max_samples_per_shard > 0 and len(ordered) > self.max_samples_per_shard:
            print(
                "warning: single episode exceeds max-samples-per-shard and will occupy one whole shard: "
                f"{record.episode_id} ({len(ordered)} samples)",
                flush=True,
            )

        for sample in ordered:
            for suffix in FIELD_ORDER:
                data = sample.fields[suffix]
                name = f"{sample.sample_key}.{suffix}"
                self.current_tar.addfile(_tarinfo(name, data), io.BytesIO(data))

        self.current_num_samples += len(ordered)
        self.current_num_episodes += 1
        self.total_num_samples += len(ordered)
        self.total_num_episodes += 1
        self.episode_manifest.append(
            {
                "dataset_name": record.episode_id[0],
                "episode_idx": record.episode_id[1],
                "episode_name": record.episode_id[2],
                "episode_key": make_episode_key(
                    record.episode_id[0],
                    record.episode_id[1],
                    record.episode_id[2],
                ),
                "num_samples": len(ordered),
                "frame_start": frame_indices[0],
                "frame_end": frame_indices[-1],
                "shard": self.current_path.name,
            }
        )

    def close(self) -> None:
        self._close_current_shard()

    def write_manifest(self, *, input_path: str, shard_glob: str, num_input_shards: int) -> None:
        manifest = {
            "input": input_path,
            "shard_glob": shard_glob,
            "num_input_shards": num_input_shards,
            "num_output_shards": len(self.shard_manifest),
            "num_episodes": self.total_num_episodes,
            "num_samples": self.total_num_samples,
            "episode_aligned_shards": True,
            "shards": self.shard_manifest,
        }
        (self.output_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        with (self.output_dir / "episodes.jsonl").open("w", encoding="utf-8") as f:
            for item in self.episode_manifest:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")


def _prepare_output_dir(output_dir: Path, prefix: str, overwrite: bool) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    existing_tars = sorted(output_dir.glob(f"{prefix}-*.tar"))
    manifest_paths = [
        output_dir / "manifest.json",
        output_dir / "episodes.jsonl",
    ]
    existing_extra = [path for path in manifest_paths if path.exists()]
    existing = existing_tars + existing_extra
    if not existing:
        return
    if not overwrite:
        raise SystemExit(
            f"output_dir {output_dir} already contains generated files; use --overwrite to replace them"
        )
    for path in existing:
        path.unlink()


def main() -> None:
    args = _parse_args()
    output_dir = Path(args.output_dir).resolve()
    _prepare_output_dir(output_dir, args.prefix, args.overwrite)

    shards = discover_shards(args.input, args.shard_glob)
    writer = EpisodeShardWriter(
        output_dir,
        prefix=args.prefix,
        max_samples_per_shard=args.max_samples_per_shard,
    )
    try:
        for episode in _iter_episode_records(shards):
            writer.write_episode(episode)
    finally:
        writer.close()

    writer.write_manifest(
        input_path=args.input,
        shard_glob=args.shard_glob,
        num_input_shards=len(shards),
    )
    print(
        "done: "
        f"{writer.total_num_episodes} episodes, {writer.total_num_samples} samples, "
        f"{len(writer.shard_manifest)} output shards -> {output_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
