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


if __name__ == "__main__":
    unittest.main()
