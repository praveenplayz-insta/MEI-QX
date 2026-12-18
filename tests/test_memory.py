import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from meiqx.memory import (
    _cgroup_remaining_mb,
    available_memory_mb,
    require_memory,
)


class MemoryTests(unittest.TestCase):
    @patch("meiqx.memory.available_memory_mb", return_value=1200)
    def test_require_memory_ok(self, _):
        self.assertEqual(require_memory(900), 1200)

    @patch("meiqx.memory.available_memory_mb", return_value=400)
    def test_require_memory_low(self, _):
        with self.assertRaises(MemoryError):
            require_memory(900)

    def test_cgroup_v2_remaining_memory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "memory.max").write_text(str(2 * 1024 * 1024 * 1024))
            (root / "memory.current").write_text(str(1536 * 1024 * 1024))
            self.assertEqual(_cgroup_remaining_mb(root), 512)

    def test_cgroup_v1_remaining_memory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            memory = root / "memory"
            memory.mkdir()
            (memory / "memory.limit_in_bytes").write_text(str(3 * 1024 * 1024 * 1024))
            (memory / "memory.usage_in_bytes").write_text(str(1024 * 1024 * 1024))
            self.assertEqual(_cgroup_remaining_mb(root), 2048)

    def test_unlimited_cgroup_returns_none(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "memory.max").write_text("max")
            (root / "memory.current").write_text(str(256 * 1024 * 1024))
            self.assertIsNone(_cgroup_remaining_mb(root))

    @patch("meiqx.memory._host_available_memory_mb", return_value=4096)
    @patch("meiqx.memory._cgroup_remaining_mb", return_value=768)
    def test_available_memory_uses_lower_host_or_cgroup_limit(self, *_):
        self.assertEqual(available_memory_mb(), 768)


if __name__ == "__main__":
    unittest.main()
