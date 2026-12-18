import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest.mock import patch

from meiqx.scheduler import Scheduler


class SequentialExecutionTests(unittest.TestCase):
    def test_different_models_run_one_after_another(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            active_marker = root / "active-worker"
            worker_script = root / "worker.py"
            worker_script.write_text(
                textwrap.dedent(
                    f"""
                    import json
                    import os
                    import sys
                    import time

                    marker = {str(active_marker)!r}
                    request = json.load(sys.stdin)
                    try:
                        fd = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                        os.close(fd)
                    except FileExistsError:
                        print("A second model became active before the first exited", file=sys.stderr)
                        raise SystemExit(23)

                    try:
                        time.sleep(0.2)
                        result = {{
                            "profile": request["model_config"]["profile"],
                            "input": request["input"],
                        }}
                        print(json.dumps({{"ok": True, "output": result}}))
                    finally:
                        os.unlink(marker)
                    """
                ),
                encoding="utf-8",
            )

            config = {
                "database": str(root / "tasks.sqlite3"),
                "lock_file": str(root / "scheduler.lock"),
                "min_free_mb": 1,
                "models": {
                    "coder": {
                        "command": [sys.executable, str(worker_script)],
                        "profile": "coding-specialist",
                    },
                    "researcher": {
                        "command": [sys.executable, str(worker_script)],
                        "profile": "research-specialist",
                    },
                },
            }

            scheduler = Scheduler(config)
            try:
                coder_id = scheduler.submit("coder", {"task": "write code"})
                researcher_id = scheduler.submit("researcher", {"task": "research"})
                with patch("meiqx.scheduler.require_memory", return_value=2048):
                    self.assertEqual(scheduler.run(), 2)

                rows = scheduler.store.db.execute(
                    "SELECT id, status, result FROM tasks ORDER BY created, rowid"
                ).fetchall()
                self.assertEqual([row[1] for row in rows], ["completed", "completed"])
                results = {row[0]: json.loads(row[2]) for row in rows}
                self.assertEqual(
                    results[coder_id],
                    {"profile": "coding-specialist", "input": {"task": "write code"}},
                )
                self.assertEqual(
                    results[researcher_id],
                    {"profile": "research-specialist", "input": {"task": "research"}},
                )
                self.assertFalse(active_marker.exists())
            finally:
                scheduler.close()

    def test_scheduler_lock_blocks_a_second_process(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            lock_path = str(Path(temp_dir) / "scheduler.lock")
            project_src = str(Path(__file__).resolve().parents[1] / "src")
            env = os.environ.copy()
            env["PYTHONPATH"] = project_src + os.pathsep + env.get("PYTHONPATH", "")

            first_code = textwrap.dedent(
                """
                import sys
                import time
                from meiqx.locking import scheduler_lock

                with scheduler_lock(sys.argv[1]):
                    print("LOCKED", flush=True)
                    time.sleep(1.0)
                """
            )
            second_code = textwrap.dedent(
                """
                import sys
                from meiqx.locking import scheduler_lock

                try:
                    with scheduler_lock(sys.argv[1]):
                        print("UNEXPECTEDLY_ACQUIRED")
                except TimeoutError:
                    print("BLOCKED")
                """
            )

            first = subprocess.Popen(
                [sys.executable, "-c", first_code, lock_path],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )
            try:
                self.assertEqual(first.stdout.readline().strip(), "LOCKED")
                second = subprocess.run(
                    [sys.executable, "-c", second_code, lock_path],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    env=env,
                    check=False,
                )
                self.assertEqual(second.returncode, 0, second.stderr)
                self.assertEqual(second.stdout.strip(), "BLOCKED")
            finally:
                first.wait(timeout=5)
                first.stdout.close()
                first.stderr.close()


if __name__ == "__main__":
    unittest.main()
