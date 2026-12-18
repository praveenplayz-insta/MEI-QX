import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from meiqx.scheduler import Scheduler


class SchedulerTests(unittest.TestCase):
    def test_runs_one_worker_and_persists_result_and_metrics(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temp_dir:
            config = {
                "database": str(Path(temp_dir) / "tasks.sqlite3"),
                "lock_file": str(Path(temp_dir) / "scheduler.lock"),
                "min_free_mb": 1,
                "memory_sample_interval_seconds": 0.05,
                "models": {
                    "echo": {
                        "command": [
                            sys.executable,
                            str(root / "examples" / "echo_worker.py"),
                        ]
                    }
                },
            }
            scheduler = Scheduler(config)
            try:
                task_id = scheduler.submit("echo", {"message": "hello"})
                with patch("meiqx.scheduler.require_memory", return_value=1000):
                    self.assertEqual(scheduler.run(), 1)

                row = scheduler.store.db.execute(
                    "SELECT status,result,metrics FROM tasks WHERE id=?",
                    (task_id,),
                ).fetchone()
                self.assertEqual(row[0], "completed")
                self.assertEqual(json.loads(row[1]), {"echo": {"message": "hello"}})
                metrics = json.loads(row[2])
                self.assertGreaterEqual(metrics["duration_seconds"], 0)
                self.assertGreater(metrics["memory_samples"], 0)
                self.assertIn("minimum_available_memory_mb", metrics)
                self.assertIn("process_tree_peak_rss_mb", metrics)
                if Path("/proc/self/status").exists():
                    self.assertIsNotNone(metrics["process_tree_peak_rss_mb"])
            finally:
                scheduler.close()

    def test_memory_sample_interval_is_validated(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaises(ValueError):
                Scheduler({
                    "database": str(Path(temp_dir) / "tasks.sqlite3"),
                    "memory_sample_interval_seconds": 0,
                    "models": {},
                })


if __name__ == "__main__":
    unittest.main()
