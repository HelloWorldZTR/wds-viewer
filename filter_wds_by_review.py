#!/usr/bin/env python3
"""
Export failed episodes from the WDS review database and filter converted lowdim WDS shards.
"""

from __future__ import annotations

import argparse
import io
import json
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

from convert_wds_lowdim import discover_shards, normalize_output_pattern
from vis.wds_episode_io import parse_member_name, scalar_optional_int
from vis.wds_review_app import connect_db


REQUIRED_LOWDIM_SUFFIXES = {"image.jpg", "lowdim.npy", "meta.json"}


@dataclass(frozen=True)
class StoredTarMember:
    name: str
    data: bytes
    mode: int = 0o644
    mtime: float = 0.0
    uid: int = 0
    gid: int = 0
    uname: str = ""
    gname: str = ""
    pax_headers: Dict[str, str] | None = None

    @classmethod
    def from_tarinfo(cls, member: tarfile.TarInfo, data: bytes) -> "StoredTarMember":
        return cls(
            name=member.name,
            data=data,
            mode=int(member.mode),
            mtime=float(member.mtime),
            uid=int(member.uid),
            gid=int(member.gid),
            uname=str(member.uname or ""),
            gname=str(member.gname or ""),
            pax_headers=dict(member.pax_headers or {}),
        )

    def to_tarinfo(self) -> tarfile.TarInfo:
        info = tarfile.TarInfo(self.name)
        info.size = len(self.data)
        info.mode = self.mode
        info.mtime = self.mtime
        info.uid = self.uid
        info.gid = self.gid
        info.uname = self.uname
        info.gname = self.gname
        info.pax_headers = dict(self.pax_headers or {})
        return info


@dataclass
class RawSample:
    sample_key: str
    shard_name: str
    suffixes: Tuple[str, ...]
    members: List[StoredTarMember]
    meta: Dict
    dataset_name: str
    episode_name: str
    episode_idx: Optional[int]


class StrictEpisodeShardWriter:
    def __init__(self, output_pattern: str, maxcount: int) -> None:
        if maxcount < 1:
            raise ValueError("maxcount must be >= 1")
        self.output_pattern = output_pattern
        self.maxcount = maxcount
        self.shard_index = 0
        self.current_count = 0
        self.current_path: Optional[Path] = None
        self.current_tar: Optional[tarfile.TarFile] = None
        self.output_paths: List[Path] = []

    def __enter__(self) -> "StrictEpisodeShardWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _open_new_shard(self) -> None:
        path = Path(self.output_pattern % self.shard_index).resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        self.current_path = path
        self.current_tar = tarfile.open(path, "w")
        self.output_paths.append(path)
        self.current_count = 0
        self.shard_index += 1

    def _rollover(self) -> None:
        self.close_current()
        self._open_new_shard()

    def close_current(self) -> None:
        if self.current_tar is not None:
            self.current_tar.close()
            self.current_tar = None
            self.current_path = None
            self.current_count = 0

    def write_episode(self, episode_name: str, samples: Sequence[RawSample]) -> None:
        if not samples:
            return

        episode_sample_count = len(samples)
        if self.current_tar is None:
            self._open_new_shard()
        elif self.current_count > 0 and self.current_count + episode_sample_count > self.maxcount:
            self._rollover()

        if episode_sample_count > self.maxcount:
            print(
                f"[filter-lowdim] warning: episode={episode_name} has {episode_sample_count} samples "
                f"which exceeds maxcount={self.maxcount}; keeping the whole episode in one shard."
            )

        assert self.current_tar is not None
        for sample in samples:
            for member in sample.members:
                self.current_tar.addfile(member.to_tarinfo(), io.BytesIO(member.data))
        self.current_count += episode_sample_count

    def close(self) -> None:
        self.close_current()


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export failed WDS episodes from review DB and filter converted lowdim WDS shards."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    export_failed = subparsers.add_parser("export-failed", help="Export failed episodes from a review SQLite DB to JSONL.")
    export_failed.add_argument("--db", type=str, required=True, help="Path to review SQLite database.")
    export_failed.add_argument("--output", type=str, required=True, help="Output JSONL path.")

    filter_lowdim = subparsers.add_parser("filter-lowdim", help="Filter converted lowdim WDS shards by failed episode list.")
    filter_lowdim.add_argument("--input", type=str, required=True, help="Input shard directory, single .tar path, or glob pattern.")
    filter_lowdim.add_argument("--failed-jsonl", type=str, required=True, help="JSONL file listing failed episodes to drop.")
    filter_lowdim.add_argument("--output", type=str, required=True, help="Output shard pattern, .tar prefix, or directory.")
    filter_lowdim.add_argument("--maxcount", type=int, default=10000, help="Maximum number of samples per output shard.")
    filter_lowdim.add_argument("--shard-glob", type=str, default="*.tar", help="Glob used when --input points to a directory.")

    return parser.parse_args(argv)


def fetch_failed_episode_rows(db_path: Path) -> List[Dict[str, Optional[int] | str]]:
    conn = connect_db(db_path)
    try:
        rows = conn.execute(
            """
            SELECT
                e.episode_name AS episode_name,
                COALESCE(e.episode_idx, MAX(sf.episode_idx), MAX(fr.episode_idx)) AS episode_idx,
                SUM(CASE WHEN fr.status = 'fail' THEN 1 ELSE 0 END) AS failed_count
            FROM episodes AS e
            LEFT JOIN sampled_frames AS sf
              ON sf.episode_name = e.episode_name
            LEFT JOIN frame_reviews AS fr
              ON fr.episode_name = sf.episode_name
             AND fr.frame_idx = sf.frame_idx
            GROUP BY e.episode_name, e.sort_order
            HAVING failed_count > 0
            ORDER BY e.sort_order ASC, e.episode_name ASC
            """
        ).fetchall()
    finally:
        conn.close()

    failed_rows: List[Dict[str, Optional[int] | str]] = []
    for row in rows:
        failed_rows.append(
            {
                "episode_name": str(row["episode_name"]),
                "episode_idx": int(row["episode_idx"]) if row["episode_idx"] is not None else None,
            }
        )
    return failed_rows


def export_failed_episodes(db_path: Path, output_path: Path) -> int:
    failed_rows = fetch_failed_episode_rows(db_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for row in failed_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[export-failed] wrote {len(failed_rows)} failed episodes to {output_path}")
    return len(failed_rows)


def decode_json_bytes(raw_bytes: bytes) -> Dict:
    decoded = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(decoded, dict):
        raise TypeError("meta.json must decode to a JSON object")
    return decoded


def build_raw_sample(
    sample_key: str,
    shard_name: str,
    suffixes: Sequence[str],
    members: Sequence[StoredTarMember],
) -> RawSample:
    suffix_set = set(suffixes)
    missing = sorted(REQUIRED_LOWDIM_SUFFIXES.difference(suffix_set))
    if missing:
        raise ValueError(f"Incomplete lowdim sample in shard={shard_name} key={sample_key!r}, missing={missing}")

    meta_member = next((member for member, suffix in zip(members, suffixes) if suffix == "meta.json"), None)
    if meta_member is None:
        raise ValueError(f"meta.json missing in shard={shard_name} key={sample_key!r}")

    meta = decode_json_bytes(meta_member.data)
    episode_name = str(meta.get("episode_name") or "")
    if not episode_name:
        raise KeyError(f"episode_name missing from meta.json in shard={shard_name} key={sample_key!r}")

    dataset_name = str(meta.get("dataset_name") or "")
    return RawSample(
        sample_key=sample_key,
        shard_name=shard_name,
        suffixes=tuple(suffixes),
        members=list(members),
        meta=meta,
        dataset_name=dataset_name,
        episode_name=episode_name,
        episode_idx=scalar_optional_int(meta.get("episode_idx")),
    )


def iter_lowdim_samples_with_original_members(shard_path: Path) -> Iterator[RawSample]:
    current_key: Optional[str] = None
    current_suffixes: List[str] = []
    current_members: List[StoredTarMember] = []
    current_unkeyed_index = 0

    def next_unkeyed_key() -> str:
        return f"sample_{current_unkeyed_index:06d}"

    def emit_current() -> Optional[RawSample]:
        if current_key is None:
            return None
        return build_raw_sample(current_key, shard_path.name, current_suffixes, current_members)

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
            member_data = extracted.read()
            stored_member = StoredTarMember.from_tarinfo(member, member_data)

            if sample_key is None:
                if current_key is None:
                    current_key = next_unkeyed_key()
                elif suffix in current_suffixes:
                    emitted = emit_current()
                    if emitted is not None:
                        yield emitted
                    current_unkeyed_index += 1
                    current_key = next_unkeyed_key()
                    current_suffixes = []
                    current_members = []
                sample_key = current_key

            if current_key is None:
                current_key = sample_key
            elif sample_key != current_key:
                emitted = emit_current()
                if emitted is not None:
                    yield emitted
                current_key = sample_key
                current_suffixes = []
                current_members = []

            current_suffixes.append(suffix)
            current_members.append(stored_member)

    if current_key is not None:
        emitted = emit_current()
        if emitted is not None:
            yield emitted


def iter_episode_samples(shards: Sequence[Path]) -> Iterator[Tuple[Tuple[str, Optional[int], str], List[RawSample]]]:
    current_episode_id: Optional[Tuple[str, Optional[int], str]] = None
    current_samples: List[RawSample] = []

    for shard_path in shards:
        for sample in iter_lowdim_samples_with_original_members(shard_path):
            episode_id = (sample.dataset_name, sample.episode_idx, sample.episode_name)

            if current_episode_id is None:
                current_episode_id = episode_id
            elif episode_id != current_episode_id:
                yield current_episode_id, current_samples
                current_episode_id = episode_id
                current_samples = []

            current_samples.append(sample)

    if current_episode_id is not None:
        yield current_episode_id, current_samples


def load_failed_episode_rules(jsonl_path: Path) -> Dict[str, Dict[str, object]]:
    failed_by_name: Dict[str, Dict[str, object]] = {}

    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue

            payload = json.loads(line)
            if not isinstance(payload, dict):
                raise ValueError(f"Expected object at {jsonl_path}:{line_number}")

            episode_name = str(payload.get("episode_name") or "").strip()
            if not episode_name:
                raise ValueError(f"episode_name is required at {jsonl_path}:{line_number}")

            record = failed_by_name.setdefault(episode_name, {"has_missing_idx": False, "episode_idxs": set()})
            episode_idx = scalar_optional_int(payload.get("episode_idx"))
            if episode_idx is None:
                record["has_missing_idx"] = True
            else:
                episode_idxs = record["episode_idxs"]
                assert isinstance(episode_idxs, set)
                episode_idxs.add(episode_idx)

    return failed_by_name


def is_failed_episode(
    episode_name: str,
    episode_idx: Optional[int],
    failed_rules: Dict[str, Dict[str, object]],
) -> bool:
    record = failed_rules.get(episode_name)
    if record is None:
        return False
    if episode_idx is None:
        return True
    if bool(record.get("has_missing_idx")):
        return True
    episode_idxs = record.get("episode_idxs", set())
    return episode_idx in episode_idxs


def filter_lowdim_wds(
    input_arg: str,
    failed_jsonl_path: Path,
    output: str,
    maxcount: int,
    shard_glob: str,
) -> Dict[str, int | List[Path]]:
    shards = discover_shards(input_arg, shard_glob)
    output_pattern = normalize_output_pattern(output)
    failed_rules = load_failed_episode_rules(failed_jsonl_path)

    total_in_samples = 0
    total_out_samples = 0
    total_in_episodes = 0
    dropped_episodes = 0
    kept_episodes = 0

    with StrictEpisodeShardWriter(output_pattern, maxcount=maxcount) as writer:
        for (_, episode_idx, episode_name), samples in iter_episode_samples(shards):
            total_in_episodes += 1
            total_in_samples += len(samples)

            if is_failed_episode(episode_name, episode_idx, failed_rules):
                dropped_episodes += 1
                continue

            writer.write_episode(episode_name, samples)
            kept_episodes += 1
            total_out_samples += len(samples)

        output_paths = list(writer.output_paths)

    print(
        f"[filter-lowdim] input_episodes={total_in_episodes} kept_episodes={kept_episodes} "
        f"dropped_episodes={dropped_episodes} input_samples={total_in_samples} output_samples={total_out_samples}"
    )
    return {
        "input_episodes": total_in_episodes,
        "kept_episodes": kept_episodes,
        "dropped_episodes": dropped_episodes,
        "input_samples": total_in_samples,
        "output_samples": total_out_samples,
        "output_paths": output_paths,
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    if args.command == "export-failed":
        export_failed_episodes(Path(args.db).resolve(), Path(args.output).resolve())
        return

    filter_lowdim_wds(
        input_arg=args.input,
        failed_jsonl_path=Path(args.failed_jsonl).resolve(),
        output=args.output,
        maxcount=args.maxcount,
        shard_glob=args.shard_glob,
    )


if __name__ == "__main__":
    main()
