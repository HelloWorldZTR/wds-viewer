import tempfile
import unittest
from pathlib import Path

from vis.wds_review_auth import build_session_secret, is_safe_next_path, resolve_auth_token


class WdsReviewAuthTests(unittest.TestCase):
    def test_is_safe_next_path(self):
        self.assertTrue(is_safe_next_path("/"))
        self.assertTrue(is_safe_next_path("/admin?page=1"))
        self.assertFalse(is_safe_next_path(""))
        self.assertFalse(is_safe_next_path("http://evil.example"))
        self.assertFalse(is_safe_next_path("//evil.example"))

    def test_build_session_secret_is_deterministic(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "review.sqlite3"
            secret_a = build_session_secret("token-123", db_path, None)
            secret_b = build_session_secret("token-123", db_path, None)
            self.assertEqual(secret_a, secret_b)
            self.assertNotEqual(secret_a, build_session_secret("token-xyz", db_path, None))

    def test_resolve_auth_token_prefers_cli_value(self):
        self.assertEqual(resolve_auth_token("abc"), "abc")


if __name__ == "__main__":
    unittest.main()
