import tempfile
import unittest
from pathlib import Path

from vis.wds_review_app import (
    count_cached_files,
    count_existing_episodes,
    create_tables,
    derive_dataset_tag,
    describe_existing_prepare_outputs,
    fetch_episode_review_summary,
    local_review_root,
    presence_to_label,
    resolve_prepare_paths,
    save_reviews,
)


class WdsReviewAppPathTests(unittest.TestCase):
    def test_presence_labels(self):
        self.assertEqual(presence_to_label(0), "none")
        self.assertEqual(presence_to_label(1), "left")
        self.assertEqual(presence_to_label(2), "right")
        self.assertEqual(presence_to_label(3), "both")

    def test_derive_dataset_tag_uses_input_name(self):
        shards = [Path("/tmp/data/taco_v3/000000.tar"), Path("/tmp/data/taco_v3/000001.tar")]
        tag = derive_dataset_tag("/tmp/data/taco_v3", "*.tar", shards)
        self.assertTrue(tag.startswith("taco_v3_"))

    def test_resolve_prepare_paths_use_dataset_specific_defaults(self):
        shards = [Path("/tmp/data/hoi4d_v3/000000.tar")]
        db_path, cache_dir, tag = resolve_prepare_paths(
            input_arg="/tmp/data/hoi4d_v3",
            shard_glob="*.tar",
            shards=shards,
            db_arg="wds_review.sqlite3",
            cache_dir_arg=None,
        )
        self.assertEqual(db_path.parent, local_review_root())
        self.assertEqual(cache_dir.parent, local_review_root())
        self.assertEqual(db_path.name, f"wds_review_{tag}.sqlite3")
        self.assertEqual(cache_dir.name, f"wds_review_cache_{tag}")

    def test_existing_output_summary_reports_db_and_cache(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            db_path = tmpdir_path / "review.sqlite3"
            cache_dir = tmpdir_path / "cache"
            cache_dir.mkdir()
            (cache_dir / "thumb.jpg").write_bytes(b"x")

            import sqlite3

            conn = sqlite3.connect(db_path)
            create_tables(conn)
            conn.execute(
                "INSERT INTO episodes (episode_name, sort_order, total_frames) VALUES (?, ?, ?)",
                ("episode_a", 0, 10),
            )
            conn.commit()
            conn.close()

            self.assertEqual(count_existing_episodes(db_path), 1)
            self.assertEqual(count_cached_files(cache_dir), 1)
            summary = describe_existing_prepare_outputs(db_path, cache_dir)
            self.assertIn("1 indexed episodes", summary)
            self.assertIn("1 cached files", summary)

    def test_fetch_episode_review_summary_counts_failures(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            db_path = tmpdir_path / "review.sqlite3"

            import sqlite3

            conn = sqlite3.connect(db_path)
            conn.row_factory = sqlite3.Row
            create_tables(conn)
            conn.execute(
                "INSERT INTO episodes (episode_name, sort_order, total_frames) VALUES (?, ?, ?)",
                ("episode_a", 0, 24),
            )
            conn.executemany(
                """
                INSERT INTO sampled_frames (episode_name, frame_idx, presence, thumb_relpath, sample_order)
                VALUES (?, ?, ?, ?, ?)
                """,
                [
                    ("episode_a", 0, 1, "a/0.npz", 0),
                    ("episode_a", 5, 2, "a/5.npz", 1),
                    ("episode_a", 9, 3, "a/9.npz", 2),
                ],
            )
            conn.commit()
            save_reviews(
                conn,
                [
                    {"episode_name": "episode_a", "frame_idx": 0, "status": "pass", "reasons": [], "comment": ""},
                    {"episode_name": "episode_a", "frame_idx": 5, "status": "fail", "reasons": ["blur"], "comment": ""},
                ],
                ["blur", "occlusion"],
            )

            summary = fetch_episode_review_summary(conn)
            conn.close()

            self.assertEqual(len(summary), 1)
            self.assertEqual(summary[0]["reviewed_count"], 2)
            self.assertEqual(summary[0]["passed_count"], 1)
            self.assertEqual(summary[0]["failed_count"], 1)


if __name__ == "__main__":
    unittest.main()
