import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from meiqx.benchmark import (
    _evaluate,
    load_suite,
    run_benchmark,
    validate_suite,
)
from meiqx.scheduler import Scheduler


ROOT = Path(__file__).resolve().parents[1]


class BenchmarkTests(unittest.TestCase):
    def test_builtin_suite_is_valid_and_cases_have_scoring_checks(self):
        suite = load_suite()
        self.assertEqual(suite["name"], "MEI-QX quick smoke")
        self.assertEqual(len(suite["cases"]), 3)
        self.assertTrue(all(case["checks"] for case in suite["cases"]))
        self.assertEqual(len(suite["sha256"]), 64)

    def test_editable_repository_suite_loads(self):
        suite = load_suite(ROOT / "benchmarks" / "quick-smoke.json")
        self.assertEqual(suite["name"], "MEI-QX quick smoke")
        self.assertEqual(
            [case["id"] for case in suite["cases"]],
            ["exact-token", "basic-arithmetic", "simple-explanation"],
        )

    def test_suite_validation_rejects_duplicates_and_unknown_checks(self):
        duplicate = {
            "name": "bad",
            "cases": [
                {"id": "same", "input": "x"},
                {"id": "same", "input": "y"},
            ],
        }
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate_suite(duplicate)

        unsupported = {
            "name": "bad",
            "cases": [{
                "id": "x",
                "input": "prompt",
                "checks": {"runs_python": True},
            }],
        }
        with self.assertRaisesRegex(ValueError, "unsupported checks"):
            validate_suite(unsupported)

    def test_rubric_scores_only_explicit_checks(self):
        result = _evaluate(
            "MEIQX_OK and 42",
            {"contains_all": ["MEIQX_OK"], "contains_any": ["42", "43"]},
        )
        self.assertTrue(result["scored"])
        self.assertTrue(result["passed"])
        self.assertEqual(result["score"], 1.0)

        partial = _evaluate("42", {"contains_all": ["MEIQX_OK", "42"]})
        self.assertEqual(partial["score"], 0.5)
        self.assertFalse(partial["passed"])

        unscored = _evaluate("anything", {})
        self.assertFalse(unscored["scored"])
        self.assertIsNone(unscored["score"])

    def _make_scheduler(self, directory):
        echo = str(ROOT / "examples" / "echo_worker.py")
        return Scheduler({
            "database": str(Path(directory) / "bench.sqlite3"),
            "lock_file": str(Path(directory) / "scheduler.lock"),
            "min_free_mb": 1,
            "memory_sample_interval_seconds": 0.05,
            "models": {
                "echo-a": {
                    "command": [sys.executable, echo],
                    "backend": "test-echo",
                    "quantization": "Q4_K_M",
                    "roles": ["coding"],
                    "default_context_tokens": 512,
                    "max_context_tokens": 2048,
                },
                "echo-b": {
                    "command": [sys.executable, echo],
                    "backend": "test-echo",
                    "quantization": "Q4_K_M",
                    "roles": ["research"],
                    "default_context_tokens": 1024,
                    "max_context_tokens": 2048,
                },
                "broken": {
                    "command": [
                        sys.executable,
                        "-c",
                        "import sys; sys.exit(9)",
                    ],
                    "default_context_tokens": 512,
                },
            },
        })

    def test_benchmarks_models_sequentially_and_persists_results(self):
        suite = {
            "name": "test-suite",
            "version": 1,
            "cases": [
                {
                    "id": "alpha",
                    "category": "format",
                    "input": {"marker": "MEIQX_ALPHA"},
                    "checks": {"contains_all": ["MEIQX_ALPHA"]},
                },
                {
                    "id": "beta",
                    "input": {"marker": "MEIQX_BETA"},
                    "checks": {"contains_all": ["MEIQX_BETA"]},
                    "weight": 2,
                },
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            scheduler = self._make_scheduler(directory)
            report_path = Path(directory) / "report.json"
            try:
                with patch("meiqx.scheduler.require_memory", return_value=4096):
                    report = run_benchmark(
                        scheduler,
                        ["echo-a", "echo-b"],
                        suite=suite,
                        iterations=1,
                        report_path=report_path,
                    )

                self.assertEqual(
                    [item["model"] for item in report["results"]],
                    ["echo-a", "echo-a", "echo-b", "echo-b"],
                )
                self.assertEqual(
                    [item["case_id"] for item in report["results"]],
                    ["alpha", "beta", "alpha", "beta"],
                )
                self.assertTrue(report["execution_policy"]["models_run_sequentially"])
                self.assertTrue(report["execution_policy"]["scheduler_lock_held_for_entire_run"])
                self.assertEqual(report["models"][0]["rubric_score_percent"], 100.0)
                self.assertEqual(report["models"][1]["rubric_pass_rate_percent"], 100.0)
                self.assertTrue(all(x["status"] == "completed" for x in report["results"]))
                self.assertTrue(report_path.is_file())
                saved = json.loads(report_path.read_text(encoding="utf-8"))
                self.assertEqual(saved["run_id"], report["run_id"])

                rows = scheduler.store.db.execute(
                    "SELECT status, COUNT(*) FROM tasks GROUP BY status"
                ).fetchall()
                self.assertEqual(dict(rows), {"completed": 4})
            finally:
                scheduler.close()


    def test_benchmark_persists_comparable_calibration_metadata(self):
        suite = {
            "name": "shared-context-calibration",
            "version": 1,
            "cases": [{
                "id": "marker",
                "category": "format",
                "context_tokens": 512,
                "input": {"marker": "MEIQX_CALIBRATION_OK"},
                "checks": {"contains_all": ["MEIQX_CALIBRATION_OK"]},
            }],
        }
        with tempfile.TemporaryDirectory() as directory:
            scheduler = self._make_scheduler(directory)
            try:
                with patch("meiqx.scheduler.require_memory", return_value=4096):
                    report = run_benchmark(
                        scheduler,
                        ["echo-a", "echo-b"],
                        suite=suite,
                        report_path=Path(directory) / "calibration.json",
                    )
                self.assertTrue(all(
                    item["benchmark_compatibility"] is not None
                    for item in report["models"]
                ))
                self.assertEqual(
                    report["models"][0]["benchmark_compatibility"]["fingerprint"],
                    report["models"][1]["benchmark_compatibility"]["fingerprint"],
                )
                history = scheduler.store.benchmark_history(limit=10)
                self.assertEqual(len(history), 2)
                self.assertEqual(
                    {item["model"] for item in history}, {"echo-a", "echo-b"}
                )
                self.assertTrue(all(item["context_tokens"] == 512 for item in history))
                self.assertTrue(all(
                    item["quantization"] == "Q4_K_M" for item in history
                ))
            finally:
                scheduler.close()

    def test_failed_model_case_is_recorded_and_next_model_still_runs(self):
        suite = {
            "name": "failure-continuation",
            "cases": [{
                "id": "case",
                "input": {"marker": "MEIQX_OK"},
                "checks": {"contains_all": ["MEIQX_OK"]},
            }],
        }
        with tempfile.TemporaryDirectory() as directory:
            scheduler = self._make_scheduler(directory)
            try:
                with patch("meiqx.scheduler.require_memory", return_value=4096):
                    report = run_benchmark(
                        scheduler,
                        ["broken", "echo-a"],
                        suite=suite,
                        report_path=Path(directory) / "report.json",
                    )
                self.assertEqual(
                    [item["status"] for item in report["results"]],
                    ["failed", "completed"],
                )
                self.assertIn("Worker exited 9", report["results"][0]["error"])
                self.assertEqual(report["models"][0]["failed_cases"], 1)
                self.assertEqual(report["models"][1]["completed_cases"], 1)
            finally:
                scheduler.close()

    def test_duplicate_or_unknown_models_are_rejected_before_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            scheduler = self._make_scheduler(directory)
            try:
                with self.assertRaisesRegex(ValueError, "duplicates"):
                    run_benchmark(scheduler, ["echo-a", "echo-a"])
                with self.assertRaisesRegex(ValueError, "Unknown model"):
                    run_benchmark(scheduler, ["missing"])
                self.assertEqual(scheduler.store.summary()["total"], 0)
            finally:
                scheduler.close()


if __name__ == "__main__":
    unittest.main()
