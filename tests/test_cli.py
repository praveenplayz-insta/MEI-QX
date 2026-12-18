import json
import os
import subprocess
import sys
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
        self.assertIn("--benchmark-aware", result.stdout)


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
