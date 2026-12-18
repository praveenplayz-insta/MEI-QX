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

    def test_adaptive_context_downshifts_and_records_the_selected_window(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temp_dir:
            config = {
                "database": str(Path(temp_dir) / "tasks.sqlite3"),
                "lock_file": str(Path(temp_dir) / "scheduler.lock"),
                "min_free_mb": 1,
                "models": {
                    "echo": {
                        "command": [
                            sys.executable,
                            str(root / "examples" / "echo_worker.py"),
                        ],
                        "min_context_tokens": 512,
                        "default_context_tokens": 4096,
                        "max_context_tokens": 8192,
                        "model_weights_mb": 1000,
                        "runtime_overhead_mb": 200,
                        "kv_cache_mb_per_1k_tokens": 100,
                        "memory_reserve_mb": 256,
                        "adaptive_context": {
                            "enabled": True,
                            "adapt_explicit_requests": True,
                            "step_tokens": 512,
                            "memory_margin_mb": 100,
                            "max_downshift_fraction": 0.75,
                        },
                    }
                },
            }
            scheduler = Scheduler(config)
            try:
                task_id = scheduler.submit(
                    "echo", {"message": "adaptive"}, context_tokens=4096
                )
                with patch("meiqx.scheduler.available_memory_mb", return_value=1700), patch(
                    "meiqx.scheduler.require_memory", return_value=1700
                ):
                    self.assertEqual(scheduler.run(), 1)

                row = scheduler.store.db.execute(
                    "SELECT status,metrics FROM tasks WHERE id=?", (task_id,)
                ).fetchone()
                self.assertEqual(row[0], "completed")
                metrics = json.loads(row[1])
                self.assertEqual(metrics["requested_context_tokens"], 4096)
                self.assertEqual(metrics["selected_context_tokens"], 2048)
                self.assertEqual(metrics["context_tokens"], 2048)
                self.assertTrue(metrics["adapted"])
                self.assertEqual(
                    metrics["reason"], "downshifted_to_fit_available_memory"
                )
            finally:
                scheduler.close()

    def test_context_plan_is_read_only_and_uses_profile_limits(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            scheduler = Scheduler({
                "database": str(Path(temp_dir) / "tasks.sqlite3"),
                "lock_file": str(Path(temp_dir) / "scheduler.lock"),
                "models": {
                    "demo": {
                        "default_context_tokens": 2048,
                        "max_context_tokens": 4096,
                    }
                },
            })
            try:
                with patch("meiqx.scheduler.available_memory_mb", return_value=900):
                    plan = scheduler.context_plan("demo")
                self.assertEqual(plan["selected_context_tokens"], 2048)
                self.assertEqual(
                    scheduler.store.summary()["total"], 0
                )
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
