import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from meiqx.scheduler import Scheduler

class SchedulerTests(unittest.TestCase):
    def test_runs_one_worker_and_persists_result(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as d:
            config = {
                "database": str(Path(d) / "tasks.sqlite3"),
                "lock_file": str(Path(d) / "scheduler.lock"),
                "min_free_mb": 1,
                "models": {"echo": {"command": [sys.executable, str(root / "examples" / "echo_worker.py")]}}
            }
            scheduler = Scheduler(config)
            try:
                task_id = scheduler.submit("echo", {"message": "hello"})
                with patch("meiqx.scheduler.require_memory", return_value=1000):
                    self.assertEqual(scheduler.run(), 1)
                row = scheduler.store.db.execute("SELECT status,result FROM tasks WHERE id=?", (task_id,)).fetchone()
                self.assertEqual(row[0], "completed")
                self.assertEqual(json.loads(row[1]), {"echo": {"message": "hello"}})
            finally:
                scheduler.close()

if __name__ == "__main__":
    unittest.main()
