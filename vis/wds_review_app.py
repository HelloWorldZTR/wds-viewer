#!/usr/bin/env python3
"""
Prepare cached WDS review thumbnails and serve a local Flask review app.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, TYPE_CHECKING

import numpy as np
from tqdm.auto import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vis.wds_review_auth import build_session_secret, init_auth, resolve_auth_token
from vis.wds_episode_io import discover_shards, iter_episode_samples, sanitize_filename

if TYPE_CHECKING:
    from flask import Flask


BAD_REASON_OPTIONS = [
    {"key": "wrong_hand_num", "en": "Wrong Hand Count", "zh": "手的数量错误"},
    {"key": "wrong_mano_pose", "en": "Wrong MANO Pose", "zh": "MANO 姿态错误"},
    {"key": "bad_image_quality", "en": "Bad Image Quality", "zh": "图像质量差"},
    {"key": "other", "en": "Other", "zh": "其他"},
]
PRESENCE_LABELS = {
    0: "none",
    1: "left",
    2: "right",
    3: "both",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare thumbnails and serve a local WDS episode review site.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare", help="Scan WDS shards, sample episode frames, write thumbnails and SQLite index.")
    prepare.add_argument("--input", type=str, required=True, help="Input shard directory, single .tar path, or glob pattern.")
    prepare.add_argument("--shard-glob", type=str, default="*.tar", help="Glob used when --input points to a directory.")
    prepare.add_argument("--db", type=str, default="wds_review.sqlite3", help="SQLite database path.")
    prepare.add_argument("--cache-dir", type=str, default=None, help="Thumbnail cache directory.")
    prepare.add_argument("--frames-per-episode", type=int, default=8, help="Number of evenly-sampled frames shown per episode.")
    prepare.add_argument("--thumb-size", type=int, default=224, help="Square thumbnail size.")
    prepare.add_argument("--overwrite-thumbs", action="store_true", help="Overwrite existing cached thumbnails.")
    prepare.add_argument("--overwrite-existing", action="store_true", help="Overwrite an existing prepared cache/database without prompting.")

    serve = subparsers.add_parser("serve", help="Serve the local review site from prepared SQLite index and thumbnails.")
    serve.add_argument("--input", type=str, default=None, help="Optional WDS input used to resolve the dataset-specific default db/cache paths.")
    serve.add_argument("--shard-glob", type=str, default="*.tar", help="Glob used when --input points to a directory.")
    serve.add_argument("--db", type=str, default="wds_review.sqlite3", help="SQLite database path.")
    serve.add_argument("--cache-dir", type=str, default=None, help="Thumbnail cache directory.")
    serve.add_argument("--episodes-per-page", type=int, default=8, help="How many episodes to show per page.")
    serve.add_argument("--auth-token", type=str, default=None, help="Login token. Defaults to env WDS_REVIEW_AUTH_TOKEN.")
    serve.add_argument("--session-secret", type=str, default=None, help="Optional Flask session secret. Defaults to env WDS_REVIEW_SESSION_SECRET or a hash derived from the auth token.")
    serve.add_argument("--host", type=str, default="0.0.0.0", help="Bind host.")
    serve.add_argument("--port", type=int, default=5000, help="Bind port.")
    serve.add_argument("--debug", action="store_true", help="Enable Flask debug mode.")

    return parser.parse_args()


def resolve_cache_dir(cache_dir_arg: Optional[str], base_hint: str = "wds_review_cache") -> Path:
    if cache_dir_arg:
        return Path(cache_dir_arg).resolve()
    return Path(base_hint).resolve()


def local_review_root() -> Path:
    return (REPO_ROOT / ".wds_review").resolve()


def default_db_path(filename: str) -> Path:
    return (local_review_root() / filename).resolve()


def derive_dataset_tag(input_arg: str, shard_glob: str, shards: List[Path]) -> str:
    input_path = Path(input_arg)
    if input_path.is_dir():
        label = input_path.name
        canonical = str(input_path.resolve())
    elif input_path.is_file():
        label = input_path.stem
        canonical = str(input_path.resolve())
    else:
        label = shards[0].parent.name or shards[0].stem or "dataset"
        canonical = f"{input_arg}|{shard_glob}|{shards[0]}|{shards[-1]}|{len(shards)}"

    label = sanitize_filename(label).strip("._") or "dataset"
    digest = hashlib.sha1(canonical.encode("utf-8")).hexdigest()[:8]
    return f"{label}_{digest}"


def resolve_prepare_paths(
    input_arg: str,
    shard_glob: str,
    shards: List[Path],
    db_arg: str,
    cache_dir_arg: Optional[str],
) -> tuple[Path, Path, str]:
    dataset_tag = derive_dataset_tag(input_arg, shard_glob, shards)
    db_path = (
        default_db_path(f"wds_review_{dataset_tag}.sqlite3")
        if db_arg == "wds_review.sqlite3"
        else Path(db_arg).resolve()
    )
    cache_dir = (
        resolve_cache_dir(cache_dir_arg, base_hint=str(local_review_root() / f"wds_review_cache_{dataset_tag}"))
        if cache_dir_arg is None
        else Path(cache_dir_arg).resolve()
    )
    return db_path, cache_dir, dataset_tag


def connect_db(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


def presence_to_label(presence: int) -> str:
    return PRESENCE_LABELS.get(int(presence), f"unknown_{presence}")


def presence_css_class(presence: int) -> str:
    mapping = {
        0: "presence-none",
        1: "presence-left",
        2: "presence-right",
        3: "presence-both",
    }
    return mapping.get(int(presence), "presence-none")


def fail_count_css_class(failed_count: int) -> str:
    if failed_count <= 0:
        return "fail-zero"
    if failed_count <= 2:
        return "fail-low"
    if failed_count <= 5:
        return "fail-medium"
    return "fail-high"


def reason_option_keys(reason_options: Iterable[Dict[str, str]]) -> List[str]:
    return [str(option["key"]) for option in reason_options]


def table_columns(conn: sqlite3.Connection, table_name: str) -> set[str]:
    return {
        str(row["name"] if hasattr(row, "keys") else row[1])
        for row in conn.execute(f"PRAGMA table_info({table_name})").fetchall()
    }


def create_tables(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS episodes (
            episode_name TEXT PRIMARY KEY,
            episode_idx INTEGER,
            sort_order INTEGER NOT NULL,
            total_frames INTEGER NOT NULL
        );

        CREATE TABLE IF NOT EXISTS sampled_frames (
            episode_name TEXT NOT NULL,
            episode_idx INTEGER,
            frame_idx INTEGER NOT NULL,
            presence INTEGER NOT NULL DEFAULT 0,
            shard_name TEXT NOT NULL DEFAULT '',
            thumb_relpath TEXT NOT NULL,
            sample_order INTEGER NOT NULL,
            PRIMARY KEY (episode_name, frame_idx)
        );

        CREATE TABLE IF NOT EXISTS frame_reviews (
            episode_name TEXT NOT NULL,
            episode_idx INTEGER,
            frame_idx INTEGER NOT NULL,
            shard_name TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL CHECK(status IN ('pass', 'fail')),
            reasons_json TEXT NOT NULL,
            comment TEXT NOT NULL DEFAULT '',
            updated_at TEXT NOT NULL,
            PRIMARY KEY (episode_name, frame_idx)
        );

        CREATE TABLE IF NOT EXISTS review_config (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_episodes_sort_order ON episodes(sort_order);
        CREATE INDEX IF NOT EXISTS idx_sampled_frames_episode_order ON sampled_frames(episode_name, sample_order);
        """
    )
    episode_columns = table_columns(conn, "episodes")
    if "episode_idx" not in episode_columns:
        conn.execute("ALTER TABLE episodes ADD COLUMN episode_idx INTEGER")

    sampled_frame_columns = table_columns(conn, "sampled_frames")
    if "presence" not in sampled_frame_columns:
        conn.execute("ALTER TABLE sampled_frames ADD COLUMN presence INTEGER NOT NULL DEFAULT 0")
    if "episode_idx" not in sampled_frame_columns:
        conn.execute("ALTER TABLE sampled_frames ADD COLUMN episode_idx INTEGER")
    if "shard_name" not in sampled_frame_columns:
        conn.execute("ALTER TABLE sampled_frames ADD COLUMN shard_name TEXT NOT NULL DEFAULT ''")

    review_columns = table_columns(conn, "frame_reviews")
    if "episode_idx" not in review_columns:
        conn.execute("ALTER TABLE frame_reviews ADD COLUMN episode_idx INTEGER")
    if "shard_name" not in review_columns:
        conn.execute("ALTER TABLE frame_reviews ADD COLUMN shard_name TEXT NOT NULL DEFAULT ''")
    conn.commit()


def reset_prepare_tables(conn: sqlite3.Connection) -> None:
    conn.execute("DELETE FROM sampled_frames")
    conn.execute("DELETE FROM episodes")
    conn.commit()


def set_config(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute(
        """
        INSERT INTO review_config (key, value)
        VALUES (?, ?)
        ON CONFLICT(key) DO UPDATE SET value=excluded.value
        """,
        (key, value),
    )


def get_config(conn: sqlite3.Connection, key: str) -> Optional[str]:
    row = conn.execute("SELECT value FROM review_config WHERE key = ?", (key,)).fetchone()
    if row is None:
        return None
    return str(row["value"])


def count_existing_episodes(db_path: Path) -> int:
    if not db_path.exists():
        return 0
    try:
        conn = connect_db(db_path)
        row = conn.execute("SELECT COUNT(*) FROM episodes").fetchone()
        conn.close()
        return int(row[0]) if row is not None else 0
    except sqlite3.Error:
        return 0


def count_cached_files(cache_dir: Path) -> int:
    if not cache_dir.exists():
        return 0
    count = 0
    for path in cache_dir.rglob("*"):
        if path.is_file():
            count += 1
    return count


def describe_existing_prepare_outputs(db_path: Path, cache_dir: Path) -> Optional[str]:
    existing_parts: List[str] = []
    db_episode_count = count_existing_episodes(db_path)
    cache_file_count = count_cached_files(cache_dir)

    if db_path.exists():
        existing_parts.append(f"db={db_path} ({db_episode_count} indexed episodes)")
    if cache_dir.exists():
        existing_parts.append(f"cache={cache_dir} ({cache_file_count} cached files)")

    if not existing_parts:
        return None
    return ", ".join(existing_parts)


def fetch_episode_review_summary(conn: sqlite3.Connection) -> List[Dict]:
    rows = conn.execute(
        """
        SELECT
            e.episode_name,
            e.sort_order,
            e.total_frames,
            GROUP_CONCAT(DISTINCT CASE WHEN sf.shard_name <> '' THEN sf.shard_name END) AS shard_names,
            COUNT(sf.frame_idx) AS sampled_frame_count,
            SUM(CASE WHEN fr.status IS NOT NULL THEN 1 ELSE 0 END) AS reviewed_count,
            SUM(CASE WHEN fr.status = 'pass' THEN 1 ELSE 0 END) AS passed_count,
            SUM(CASE WHEN fr.status = 'fail' THEN 1 ELSE 0 END) AS failed_count
        FROM episodes AS e
        LEFT JOIN sampled_frames AS sf
          ON sf.episode_name = e.episode_name
        LEFT JOIN frame_reviews AS fr
          ON fr.episode_name = sf.episode_name
         AND fr.frame_idx = sf.frame_idx
        GROUP BY e.episode_name, e.sort_order, e.total_frames
        ORDER BY failed_count DESC, reviewed_count DESC, e.sort_order ASC
        """
    ).fetchall()

    summaries = []
    for row in rows:
        sampled_frame_count = int(row["sampled_frame_count"] or 0)
        reviewed_count = int(row["reviewed_count"] or 0)
        passed_count = int(row["passed_count"] or 0)
        failed_count = int(row["failed_count"] or 0)
        fail_ratio = (failed_count / sampled_frame_count) if sampled_frame_count > 0 else 0.0
        summaries.append(
            {
                "episode_name": str(row["episode_name"]),
                "sort_order": int(row["sort_order"]),
                "total_frames": int(row["total_frames"]),
                "shard_names": str(row["shard_names"] or ""),
                "sampled_frame_count": sampled_frame_count,
                "reviewed_count": reviewed_count,
                "passed_count": passed_count,
                "failed_count": failed_count,
                "fail_ratio": fail_ratio,
                "fail_class": fail_count_css_class(failed_count),
            }
        )
    return summaries


def should_overwrite_existing(existing_summary: str, force: bool) -> bool:
    if force:
        return True

    if not sys.stdin.isatty():
        print(f"[prepare] existing prepared data found: {existing_summary}")
        print("[prepare] non-interactive shell detected; skipping prepare. Re-run with --overwrite-existing to rebuild.")
        return False

    answer = input(f"[prepare] existing prepared data found: {existing_summary}\nOverwrite and rebuild? [y/N]: ").strip().lower()
    return answer in {"y", "yes"}


def clear_prepare_outputs(db_path: Path, cache_dir: Path) -> None:
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    for suffix in ("", "-wal", "-shm"):
        candidate = Path(f"{db_path}{suffix}")
        if candidate.exists():
            candidate.unlink()


def choose_sample_positions(total_frames: int, frames_per_episode: int) -> List[int]:
    if total_frames < 1:
        return []
    if frames_per_episode < 1:
        raise ValueError("frames_per_episode must be >= 1")
    if total_frames <= frames_per_episode:
        return list(range(total_frames))
    positions = np.linspace(0, total_frames - 1, num=frames_per_episode, dtype=np.int64)
    return [int(position) for position in positions.tolist()]


def build_episode_cache_rel_dir(sort_order: int, episode_name: str) -> str:
    sanitized = sanitize_filename(episode_name).strip("._") or "episode"
    return f"{sort_order:08d}_{sanitized[:96]}"


def resolve_episode_idx(frames: List[Dict], episode_name: str) -> Optional[int]:
    episode_indices = {
        int(frame["episode_idx"])
        for frame in frames
        if frame.get("episode_idx") is not None
    }
    if not episode_indices:
        return None
    if len(episode_indices) > 1:
        values = ", ".join(str(value) for value in sorted(episode_indices))
        print(f"[prepare] warning: inconsistent episode_idx for {episode_name}: {values}")
    return min(episode_indices)


def add_presence_badge(image_rgb: np.ndarray, presence: int) -> np.ndarray:
    import cv2

    image = np.asarray(image_rgb, dtype=np.uint8).copy()
    label = f"presence={int(presence)} {presence_to_label(int(presence))}"
    if int(presence) == 1:
        cv2.rectangle(image, (8, 8), (182, 36), (18, 94, 255), -1)
        text_color = (255, 255, 255)
    elif int(presence) == 2:
        cv2.rectangle(image, (8, 8), (182, 36), (255, 58, 58), -1)
        text_color = (255, 255, 255)
    elif int(presence) == 3:
        cv2.rectangle(image, (8, 8), (95, 36), (18, 94, 255), -1)
        cv2.rectangle(image, (95, 8), (182, 36), (255, 58, 58), -1)
        text_color = (255, 255, 255)
    else:
        cv2.rectangle(image, (8, 8), (182, 36), (72, 72, 72), -1)
        text_color = (255, 255, 255)
    cv2.putText(image, label, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1, cv2.LINE_AA)
    return image


def save_render_bundle(sample: Dict, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "image": np.asarray(sample["image"], dtype=np.uint8),
        "presence": np.asarray([int(sample.get("presence", 0))], dtype=np.int8),
        "frame_idx": np.asarray([int(sample["frame_idx"])], dtype=np.int32),
    }
    if sample.get("episode_idx") is not None:
        bundle["episode_idx"] = np.asarray([int(sample["episode_idx"])], dtype=np.int32)
    if sample.get("episode_name"):
        bundle["episode_name"] = np.asarray([str(sample["episode_name"])])
    if sample.get("shard_name"):
        bundle["shard_name"] = np.asarray([str(sample["shard_name"])])
    for key in ("state_hand", "state_wrist", "state_shape", "extrinsic", "intrinsic"):
        if key in sample:
            bundle[key] = np.asarray(sample[key])
    with output_path.open("wb") as handle:
        np.savez_compressed(handle, **bundle)


def load_render_bundle(bundle_path: Path) -> Dict[str, np.ndarray]:
    with np.load(bundle_path, allow_pickle=False) as payload:
        return {key: payload[key].copy() for key in payload.files}


def render_review_image(sample: Dict, mano_layers) -> np.ndarray:
    image = np.asarray(sample["image"], dtype=np.uint8)
    if not all(key in sample for key in ("state_hand", "state_wrist", "extrinsic", "intrinsic")):
        return add_presence_badge(image, int(sample.get("presence", 0)))

    try:
        from vis.mano_render import render_hand_on_frame, split_mano_params, split_shape_params, split_wrist_params

        rendered = render_hand_on_frame(
            frame=image,
            mano_params=split_mano_params(sample["state_hand"]),
            wrist_params=split_wrist_params(sample["state_wrist"]),
            extrinsic=np.asarray(sample["extrinsic"], dtype=np.float32),
            intrinsic=np.asarray(sample["intrinsic"], dtype=np.float32),
            presence=int(sample.get("presence", 0)),
            shape_params=split_shape_params(sample["state_shape"]),
            mano_layers=mano_layers,
        )
        return add_presence_badge(rendered, int(sample.get("presence", 0)))
    except Exception as exc:
        print(f"[render] warning: MANO render failed: {exc}")
        return add_presence_badge(image, int(sample.get("presence", 0)))


def render_bundle_to_jpeg_bytes(bundle_path: Path, mano_layers, thumb_size: int) -> bytes:
    import cv2

    bundle = load_render_bundle(bundle_path)
    sample = {
        "image": bundle["image"],
        "presence": int(np.asarray(bundle.get("presence", np.asarray([0], dtype=np.int8))).reshape(-1)[0]),
    }
    for key in ("state_hand", "state_wrist", "state_shape", "extrinsic", "intrinsic"):
        if key in bundle:
            sample[key] = bundle[key]

    rendered = render_review_image(sample, mano_layers)
    thumb = cv2.resize(np.asarray(rendered, dtype=np.uint8), (thumb_size, thumb_size), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(thumb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise IOError(f"Failed to encode rendered JPEG from bundle: {bundle_path}")
    return encoded.tobytes()


def prepare_cache(
    input_arg: str,
    shard_glob: str,
    db_path: Path,
    cache_dir: Path,
    frames_per_episode: int,
    thumb_size: int,
    overwrite_thumbs: bool,
    overwrite_existing: bool,
) -> None:
    if frames_per_episode < 1:
        raise ValueError("--frames-per-episode must be >= 1")
    if thumb_size < 16:
        raise ValueError("--thumb-size must be >= 16")

    shards = discover_shards(input_arg, shard_glob)
    existing_summary = describe_existing_prepare_outputs(db_path, cache_dir)
    if existing_summary is not None:
        if not should_overwrite_existing(existing_summary, force=overwrite_existing):
            print(f"[prepare] keeping existing prepared data for input={input_arg}")
            return
        clear_prepare_outputs(db_path, cache_dir)

    db_path.parent.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    conn = connect_db(db_path)
    create_tables(conn)
    reset_prepare_tables(conn)
    set_config(conn, "input", input_arg)
    set_config(conn, "cache_dir", str(cache_dir))
    set_config(conn, "frames_per_episode", str(frames_per_episode))
    set_config(conn, "thumb_size", str(thumb_size))
    conn.commit()

    episode_count = 0
    sampled_count = 0
    with tqdm(iter_episode_samples(shards), desc="Preparing episodes", unit="episode") as progress:
        for episode_count, (episode_name, frames) in enumerate(progress, start=1):
            total_frames = len(frames)
            if total_frames < 1:
                continue
            episode_idx = resolve_episode_idx(frames, episode_name)

            conn.execute(
                "INSERT INTO episodes (episode_name, episode_idx, sort_order, total_frames) VALUES (?, ?, ?, ?)",
                (episode_name, episode_idx, episode_count - 1, total_frames),
            )

            rel_dir = build_episode_cache_rel_dir(episode_count - 1, episode_name)
            sample_positions = choose_sample_positions(total_frames, frames_per_episode)
            for sample_order, frame_position in enumerate(sample_positions):
                frame = frames[frame_position]
                frame_idx = int(frame["frame_idx"])
                frame_episode_idx = int(frame["episode_idx"]) if frame.get("episode_idx") is not None else episode_idx
                presence = int(frame.get("presence", 0))
                shard_name = str(frame.get("shard_name", ""))
                bundle_filename = f"{sample_order:02d}_{frame_idx:06d}.npz"
                thumb_relpath = str(Path(rel_dir) / bundle_filename)
                bundle_abspath = cache_dir / thumb_relpath
                if overwrite_thumbs or not bundle_abspath.exists():
                    save_render_bundle(frame, bundle_abspath)
                conn.execute(
                    """
                    INSERT INTO sampled_frames (episode_name, episode_idx, frame_idx, presence, shard_name, thumb_relpath, sample_order)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (episode_name, frame_episode_idx, frame_idx, presence, shard_name, thumb_relpath, sample_order),
                )
                sampled_count += 1

            progress.set_postfix(sampled_frames=sampled_count, refresh=False)

            if episode_count % 20 == 0:
                conn.commit()

    sync_review_source_metadata(conn)
    conn.commit()
    conn.close()
    print(f"[prepare] done: episodes={episode_count} sampled_frames={sampled_count} db={db_path} cache={cache_dir}")


def parse_reasons_json(raw: str) -> List[str]:
    try:
        decoded = json.loads(raw)
    except json.JSONDecodeError:
        return []
    if not isinstance(decoded, list):
        return []
    return [str(item) for item in decoded]


def normalize_review_payload(raw_review: Dict, allowed_reasons: Iterable[str]) -> Dict:
    if not isinstance(raw_review, dict):
        raise ValueError("Each review must be an object")

    episode_name = str(raw_review.get("episode_name", "")).strip()
    if not episode_name:
        raise ValueError("episode_name is required")

    try:
        frame_idx = int(raw_review.get("frame_idx"))
    except Exception as exc:
        raise ValueError("frame_idx must be an integer") from exc

    status = str(raw_review.get("status", "")).strip()
    if status not in {"pass", "fail"}:
        raise ValueError(f"Invalid status for {episode_name}:{frame_idx}: {status!r}")

    allowed_list = [str(reason) for reason in allowed_reasons]
    allowed_set = set(allowed_list)
    reasons_raw = raw_review.get("reasons", [])
    if reasons_raw is None:
        reasons_raw = []
    if not isinstance(reasons_raw, list):
        raise ValueError(f"reasons must be a list for {episode_name}:{frame_idx}")
    reason_set = {str(reason) for reason in reasons_raw if str(reason) in allowed_set}
    reasons = [reason for reason in allowed_list if reason in reason_set]

    comment = str(raw_review.get("comment", "")).strip()

    if status == "pass":
        reasons = []
        comment = ""
    elif not reasons:
        raise ValueError(f"At least one fail reason is required for {episode_name}:{frame_idx}")

    return {
        "episode_name": episode_name,
        "frame_idx": frame_idx,
        "status": status,
        "reasons_json": json.dumps(reasons, ensure_ascii=False),
        "comment": comment,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }


def lookup_review_source_metadata(conn: sqlite3.Connection, episode_name: str, frame_idx: int) -> Dict[str, Optional[int] | str]:
    row = conn.execute(
        """
        SELECT
            sf.episode_idx AS sampled_episode_idx,
            sf.shard_name AS sampled_shard_name,
            e.episode_idx AS episode_episode_idx
        FROM sampled_frames AS sf
        LEFT JOIN episodes AS e
          ON e.episode_name = sf.episode_name
        WHERE sf.episode_name = ?
          AND sf.frame_idx = ?
        """,
        (episode_name, frame_idx),
    ).fetchone()
    if row is None:
        raise ValueError(f"Unknown sampled frame for review: {episode_name}:{frame_idx}")
    episode_idx = row["sampled_episode_idx"]
    if episode_idx is None:
        episode_idx = row["episode_episode_idx"]
    return {
        "episode_idx": int(episode_idx) if episode_idx is not None else None,
        "shard_name": str(row["sampled_shard_name"] or ""),
    }


def sync_review_source_metadata(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        UPDATE frame_reviews
        SET
            episode_idx = COALESCE(
                (
                    SELECT sf.episode_idx
                    FROM sampled_frames AS sf
                    WHERE sf.episode_name = frame_reviews.episode_name
                      AND sf.frame_idx = frame_reviews.frame_idx
                ),
                (
                    SELECT e.episode_idx
                    FROM episodes AS e
                    WHERE e.episode_name = frame_reviews.episode_name
                ),
                episode_idx
            ),
            shard_name = COALESCE(
                (
                    SELECT sf.shard_name
                    FROM sampled_frames AS sf
                    WHERE sf.episode_name = frame_reviews.episode_name
                      AND sf.frame_idx = frame_reviews.frame_idx
                ),
                shard_name
            )
        """
    )


def save_reviews(conn: sqlite3.Connection, reviews: List[Dict], allowed_reasons: Iterable[str]) -> int:
    normalized = [normalize_review_payload(review, allowed_reasons) for review in reviews]
    if not normalized:
        return 0
    enriched = []
    for review in normalized:
        source = lookup_review_source_metadata(conn, review["episode_name"], int(review["frame_idx"]))
        enriched.append(
            {
                **review,
                "episode_idx": source["episode_idx"],
                "shard_name": source["shard_name"],
            }
        )

    conn.executemany(
        """
        INSERT INTO frame_reviews (episode_name, episode_idx, frame_idx, shard_name, status, reasons_json, comment, updated_at)
        VALUES (:episode_name, :episode_idx, :frame_idx, :shard_name, :status, :reasons_json, :comment, :updated_at)
        ON CONFLICT(episode_name, frame_idx) DO UPDATE SET
            episode_idx=excluded.episode_idx,
            shard_name=excluded.shard_name,
            status=excluded.status,
            reasons_json=excluded.reasons_json,
            comment=excluded.comment,
            updated_at=excluded.updated_at
        """,
        enriched,
    )
    conn.commit()
    return len(enriched)


def fetch_page_records(conn: sqlite3.Connection, page: int, episodes_per_page: int) -> Dict:
    if episodes_per_page < 1:
        raise ValueError("episodes_per_page must be >= 1")

    total_episodes = int(conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0])
    if total_episodes == 0:
        return {
            "page": 1,
            "episodes_per_page": episodes_per_page,
            "total_episodes": 0,
            "total_pages": 0,
            "has_prev": False,
            "has_next": False,
            "episodes": [],
        }

    total_pages = math.ceil(total_episodes / episodes_per_page)
    page = max(1, min(page, total_pages))
    offset = (page - 1) * episodes_per_page

    episode_rows = conn.execute(
        """
        SELECT episode_name, episode_idx, sort_order, total_frames
        FROM episodes
        ORDER BY sort_order
        LIMIT ? OFFSET ?
        """,
        (episodes_per_page, offset),
    ).fetchall()

    episode_names = [str(row["episode_name"]) for row in episode_rows]
    frame_rows: List[sqlite3.Row] = []
    if episode_names:
        placeholders = ",".join("?" for _ in episode_names)
        frame_rows = conn.execute(
            f"""
            SELECT
                sf.episode_name,
                sf.episode_idx,
                sf.frame_idx,
                sf.presence,
                sf.shard_name,
                sf.thumb_relpath,
                sf.sample_order,
                fr.status,
                fr.reasons_json,
                fr.comment,
                fr.updated_at
            FROM sampled_frames AS sf
            LEFT JOIN frame_reviews AS fr
              ON fr.episode_name = sf.episode_name
             AND fr.frame_idx = sf.frame_idx
            WHERE sf.episode_name IN ({placeholders})
            """,
            episode_names,
        ).fetchall()

    grouped_frames: Dict[str, List[Dict]] = {episode_name: [] for episode_name in episode_names}
    for row in frame_rows:
        review = None
        if row["status"] is not None:
            review = {
                "status": str(row["status"]),
                "reasons": parse_reasons_json(str(row["reasons_json"])),
                "comment": str(row["comment"] or ""),
                "updated_at": str(row["updated_at"]),
            }
        grouped_frames[str(row["episode_name"])].append(
            {
                "episode_idx": int(row["episode_idx"]) if row["episode_idx"] is not None else None,
                "frame_idx": int(row["frame_idx"]),
                "presence": int(row["presence"]),
                "presence_label": presence_to_label(int(row["presence"])),
                "shard_name": str(row["shard_name"] or ""),
                "thumb_relpath": str(row["thumb_relpath"]),
                "sample_order": int(row["sample_order"]),
                "review": review,
            }
        )

    episodes = []
    for row in episode_rows:
        episode_name = str(row["episode_name"])
        frames = sorted(grouped_frames[episode_name], key=lambda item: item["sample_order"])
        reviewed = sum(1 for frame in frames if frame["review"] is not None)
        failed = sum(1 for frame in frames if frame["review"] and frame["review"]["status"] == "fail")
        passed = sum(1 for frame in frames if frame["review"] and frame["review"]["status"] == "pass")
        episodes.append(
            {
                "episode_name": episode_name,
                "episode_idx": int(row["episode_idx"]) if row["episode_idx"] is not None else None,
                "sort_order": int(row["sort_order"]),
                "total_frames": int(row["total_frames"]),
                "sampled_frame_count": len(frames),
                "review_summary": {
                    "reviewed": reviewed,
                    "passed": passed,
                    "failed": failed,
                },
                "frames": frames,
            }
        )

    return {
        "page": page,
        "episodes_per_page": episodes_per_page,
        "total_episodes": total_episodes,
        "total_pages": total_pages,
        "has_prev": page > 1,
        "has_next": page < total_pages,
        "episodes": episodes,
    }


def create_app(
    db_path: Path,
    cache_dir: Path,
    episodes_per_page: int,
    auth_token: str,
    session_secret: str,
) -> "Flask":
    try:
        from flask import Flask, Response, jsonify, render_template, request, send_from_directory, url_for
    except ImportError as exc:
        raise SystemExit("Flask is required to run vis/wds_review_app.py. Please install flask in your Python environment.") from exc

    app = Flask(
        __name__,
        template_folder=str((Path(__file__).resolve().parent / "templates")),
    )
    app.config["DB_PATH"] = str(db_path)
    app.config["CACHE_DIR"] = str(cache_dir)
    app.config["EPISODES_PER_PAGE"] = int(episodes_per_page)
    app.config["BAD_REASON_OPTIONS"] = list(BAD_REASON_OPTIONS)
    app.config["BAD_REASON_KEYS"] = reason_option_keys(app.config["BAD_REASON_OPTIONS"])
    init_auth(app, auth_token=auth_token, session_secret=session_secret)
    conn = connect_db(db_path)
    create_tables(conn)
    thumb_size_raw = get_config(conn, "thumb_size")
    conn.close()
    app.config["THUMB_SIZE"] = int(thumb_size_raw) if thumb_size_raw is not None else 224

    mano_layers = None
    try:
        from vis.mano_render import get_cached_mano_layers

        mano_layers = get_cached_mano_layers()
    except Exception as exc:
        print(f"[serve] warning: failed to initialize MANO layers, using raw RGB fallback: {exc}")
    app.config["MANO_LAYERS"] = mano_layers

    @app.route("/")
    def index():
        return render_template(
            "wds_review.html",
            reason_options=app.config["BAD_REASON_OPTIONS"],
            episodes_per_page=app.config["EPISODES_PER_PAGE"],
        )

    @app.route("/admin")
    def admin():
        conn = connect_db(Path(app.config["DB_PATH"]))
        summaries = fetch_episode_review_summary(conn)
        conn.close()
        return render_template("wds_review_admin.html", summaries=summaries)

    @app.get("/api/page")
    def api_page():
        page = request.args.get("page", default=1, type=int)
        conn = connect_db(Path(app.config["DB_PATH"]))
        payload = fetch_page_records(conn, page=page, episodes_per_page=app.config["EPISODES_PER_PAGE"])
        conn.close()
        for episode in payload["episodes"]:
            for frame in episode["frames"]:
                if str(frame["thumb_relpath"]).endswith(".npz"):
                    frame["thumb_url"] = url_for("render_frame", filename=frame["thumb_relpath"])
                else:
                    frame["thumb_url"] = url_for("cache_file", filename=frame["thumb_relpath"])
        return jsonify(payload)

    @app.post("/api/reviews/batch")
    def api_reviews_batch():
        payload = request.get_json(silent=False)
        reviews = payload.get("reviews", []) if isinstance(payload, dict) else None
        if not isinstance(reviews, list):
            return jsonify({"error": "reviews must be a list"}), 400

        conn = connect_db(Path(app.config["DB_PATH"]))
        try:
            updated = save_reviews(conn, reviews, app.config["BAD_REASON_KEYS"])
        except ValueError as exc:
            conn.close()
            return jsonify({"error": str(exc)}), 400
        conn.close()
        return jsonify({"updated": updated})

    @app.route("/cache/<path:filename>")
    def cache_file(filename: str):
        return send_from_directory(app.config["CACHE_DIR"], filename, conditional=True)

    @app.route("/render/<path:filename>")
    def render_frame(filename: str):
        bundle_path = Path(app.config["CACHE_DIR"]) / filename
        if not bundle_path.is_file():
            return Response("render bundle not found", status=404)
        try:
            jpeg_bytes = render_bundle_to_jpeg_bytes(
                bundle_path=bundle_path,
                mano_layers=app.config["MANO_LAYERS"],
                thumb_size=int(app.config["THUMB_SIZE"]),
            )
        except Exception as exc:
            return Response(f"failed to render frame: {exc}", status=500)
        return Response(jpeg_bytes, mimetype="image/jpeg", headers={"Cache-Control": "public, max-age=3600"})

    return app


def main() -> None:
    args = parse_args()

    if args.command == "prepare":
        shards = discover_shards(args.input, args.shard_glob)
        db_path, cache_dir, dataset_tag = resolve_prepare_paths(
            input_arg=args.input,
            shard_glob=args.shard_glob,
            shards=shards,
            db_arg=args.db,
            cache_dir_arg=args.cache_dir,
        )
        print(f"[prepare] dataset_tag={dataset_tag}")
        print(f"[prepare] db={db_path}")
        print(f"[prepare] cache={cache_dir}")
        prepare_cache(
            input_arg=args.input,
            shard_glob=args.shard_glob,
            db_path=db_path,
            cache_dir=cache_dir,
            frames_per_episode=args.frames_per_episode,
            thumb_size=args.thumb_size,
            overwrite_thumbs=args.overwrite_thumbs,
            overwrite_existing=args.overwrite_existing,
        )
        return

    if args.input and (args.db == "wds_review.sqlite3" or args.cache_dir is None):
        shards = discover_shards(args.input, args.shard_glob)
        resolved_db_path, resolved_cache_dir, dataset_tag = resolve_prepare_paths(
            input_arg=args.input,
            shard_glob=args.shard_glob,
            shards=shards,
            db_arg=args.db,
            cache_dir_arg=args.cache_dir,
        )
        print(f"[serve] dataset_tag={dataset_tag}")
        db_path = resolved_db_path
        cache_dir = resolved_cache_dir
    else:
        db_path = Path(args.db).resolve()
        if args.cache_dir:
            cache_dir = Path(args.cache_dir).resolve()
        else:
            cache_dir = None

    if not db_path.exists():
        raise FileNotFoundError(f"SQLite database does not exist: {db_path}. Run the prepare command first.")

    if cache_dir is None:
        conn = connect_db(db_path)
        configured_cache_dir = get_config(conn, "cache_dir")
        conn.close()
        cache_dir = Path(configured_cache_dir).resolve() if configured_cache_dir else resolve_cache_dir(None)

    if not cache_dir.exists():
        raise FileNotFoundError(f"Cache directory does not exist: {cache_dir}. Run the prepare command first.")

    auth_token = resolve_auth_token(args.auth_token)
    session_secret = build_session_secret(auth_token=auth_token, db_path=db_path, cli_secret=args.session_secret)

    app = create_app(
        db_path=db_path,
        cache_dir=cache_dir,
        episodes_per_page=args.episodes_per_page,
        auth_token=auth_token,
        session_secret=session_secret,
    )
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
