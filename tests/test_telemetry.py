import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from meiqx.telemetry import RuntimeSampler, process_tree_rss_kb


class RuntimeTelemetryTests(unittest.TestCase):
    def test_process_tree_rss_sums_visible_descendants(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)

            def add_process(pid, rss_kb, children=""):
                proc = root / str(pid)
                (proc / "task" / str(pid)).mkdir(parents=True)
                (proc / "status").write_text(
                    f"Name:\ttest\nVmRSS:\t{rss_kb} kB\n",
                    encoding="utf-8",
                )
                (proc / "task" / str(pid) / "children").write_text(
                    children, encoding="utf-8"
                )

            add_process(100, 1024, "200 300")
            # Thread 101 spawned process 500; thread-specific child lists must
            # be included as well as the thread-group leader's children file.
            (root / "100" / "task" / "101").mkdir()
            (root / "100" / "task" / "101" / "children").write_text(
                "500", encoding="utf-8"
            )
            add_process(200, 2048)
            add_process(300, 3072, "400")
            add_process(400, 4096)
            add_process(500, 512)
            self.assertEqual(process_tree_rss_kb(100, root), 10752)

    def test_missing_or_exited_process_returns_none(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            self.assertIsNone(process_tree_rss_kb(999, Path(temp_dir)))

    def test_sampler_records_peak_and_minimum_memory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "self").mkdir()
            (root / "self" / "status").write_text(
                "Name:\ttest\nVmRSS:\t1024 kB\n", encoding="utf-8"
            )
            proc = root / "100"
            (proc / "task" / "100").mkdir(parents=True)
            (proc / "status").write_text("VmRSS:\t2048 kB\n", encoding="utf-8")
            (proc / "task" / "100" / "children").write_text("", encoding="utf-8")

            sampler = RuntimeSampler(0.5, proc_root=root)
            with patch(
                "meiqx.telemetry.available_memory_mb",
                side_effect=[1024, 800],
            ):
                sampler.sample(100)
                sampler.sample(100)

            metrics = sampler.as_dict(1.23456)
            self.assertEqual(metrics["process_tree_peak_rss_mb"], 2)
            self.assertEqual(metrics["minimum_available_memory_mb"], 800)
            self.assertEqual(metrics["memory_samples"], 2)
            self.assertEqual(metrics["duration_seconds"], 1.235)
            self.assertEqual(metrics["memory_source"], "linux-procfs-vmrss")


if __name__ == "__main__":
    unittest.main()
