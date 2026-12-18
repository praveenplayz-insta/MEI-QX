import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class CliTests(unittest.TestCase):
    def _env(self):
        env = os.environ.copy()
        src = str(ROOT / "src")
        env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
        return env

    def test_help_lists_coordinator_and_pipeline_commands(self):
        result = subprocess.run(
            [sys.executable, "-m", "meiqx.cli", "--help"],
            cwd=ROOT,
            env=self._env(),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        for command in ("workflow", "coordinate", "workflows", "pipeline-status", "benchmark", "catalog", "recommend"):
            self.assertIn(command, result.stdout)

        recommend_help = subprocess.run(
            [sys.executable, "-m", "meiqx.cli", "recommend", "--help"],
            cwd=ROOT,
            env=self._env(),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        self.assertEqual(recommend_help.returncode, 0, recommend_help.stderr)
        self.assertIn("--benchmark-aware", recommend_help.stdout)
        self.assertIn("--minimum-benchmark-samples", recommend_help.stdout)


    def test_catalog_command_reads_example_profiles_without_loading_models(self):
        config = ROOT / "meiqx.coordinator.example.json"
        result = subprocess.run(
            [
                sys.executable, "-m", "meiqx.cli", "--config", str(config), "catalog"
            ],
            cwd=ROOT,
            env=self._env(),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["model_count"], 7)
        self.assertTrue(all(item["valid"] for item in report["models"]))
        self.assertIn("no model files", report["note"])

    def test_recommend_command_uses_explicit_memory_budget(self):
        config = ROOT / "meiqx.coordinator.example.json"
        result = subprocess.run(
            [
                sys.executable, "-m", "meiqx.cli", "--config", str(config),
                "recommend", "--role", "coding",
                "--available-memory-mb", "100000", "--eligible-only",
            ],
            cwd=ROOT,
            env=self._env(),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["memory_source"], "command_line_override")
        self.assertEqual(report["eligible_count"], 1)
        self.assertEqual(report["models"][0]["model"], "coder")
        self.assertTrue(report["models"][0]["eligible"])


    def test_benchmark_aware_recommend_command_reports_missing_calibration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = {
                "database": str(root / "tasks.sqlite3"),
                "lock_file": str(root / "scheduler.lock"),
                "min_free_mb": 1,
                "models": {
                    "echo-coder": {
                        "command": [sys.executable, str(ROOT / "examples" / "echo_worker.py")],
                        "backend": "test-echo",
                        "roles": ["coding"],
                        "quantization": "Q4_K_M",
                        "default_context_tokens": 512,
                        "max_context_tokens": 1024,
                        "model_weights_mb": 100,
                        "runtime_overhead_mb": 50,
                        "kv_cache_mb_per_1k_tokens": 16,
                        "memory_reserve_mb": 32,
                    }
                },
            }
            config_path = root / "meiqx.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            result = subprocess.run(
                [
                    sys.executable, "-m", "meiqx.cli",
                    "--config", str(config_path),
                    "recommend", "--role", "coding",
                    "--available-memory-mb", "4096",
                    "--benchmark-aware", "--eligible-only",
                ],
                cwd=ROOT,
                env=self._env(),
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report["memory_source"], "command_line_override")
            self.assertEqual(report["eligible_count"], 1)
            self.assertEqual(
                report["benchmark_comparison"]["status"],
                "incomplete_calibration",
            )
            self.assertEqual(report["models"][0]["benchmark_calibration"]["status"],
                             "incomparable_or_unavailable")

    def test_workflows_command_reads_example_config(self):
        config = ROOT / "meiqx.coordinator.example.json"
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "meiqx.cli",
                "--config",
                str(config),
                "workflows",
            ],
            cwd=ROOT,
            env=self._env(),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        workflows = json.loads(result.stdout)
        self.assertEqual(
            {item["name"] for item in workflows},
            {"coding-review", "research-synthesis", "math-solve", "design-brief"},
        )
        self.assertTrue(all(item["stages"] for item in workflows))
        coding = next(item for item in workflows if item["name"] == "coding-review")
        self.assertEqual(coding["stages"][0]["model_role"], "coding")
        self.assertEqual(coding["stages"][0]["selection_policy"], "benchmark_or_resource")


if __name__ == "__main__":
    unittest.main()
