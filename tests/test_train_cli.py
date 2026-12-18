import json
import os
import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class TrainCliTests(unittest.TestCase):
    def _run(self, *args):
        env = os.environ.copy()
        source = str(ROOT / "src")
        env["PYTHONPATH"] = source + os.pathsep + env.get("PYTHONPATH", "")
        return subprocess.run(
            [sys.executable, "-m", "meiqx.train_cli", *args],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )

    def test_validate_example_config_needs_no_optional_training_packages(self):
        config = ROOT / "training" / "configs" / "coding-t4.example.json"
        result = self._run("validate", "--config", str(config))
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["status"], "preflight_passed")
        self.assertEqual(report["role"], "coding")
        self.assertEqual(report["dataset"]["total_examples"], 10)
        self.assertEqual(report["dataset"]["train_examples"], 8)
        self.assertEqual(report["dataset"]["validation_examples"], 2)
        self.assertEqual(report["execution"]["models_loaded_at_once"], 1)
        self.assertFalse(report["execution"]["automatic_hub_upload"])

    def test_dry_run_does_not_start_training_or_load_base_model(self):
        config = ROOT / "training" / "configs" / "coding-t4.example.json"
        result = self._run("run", "--config", str(config), "--dry-run")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["status"], "preflight_passed")
        self.assertEqual(report["training"]["method"], "QLoRA")
        self.assertIn("requires_cuda_gpu", report["execution"])

    def test_invalid_config_returns_clear_error(self):
        result = self._run("validate", "--config", "not-a-real-training-config.json")
        self.assertEqual(result.returncode, 2)
        self.assertIn("does not exist", result.stderr)

    def test_train_cli_help_explains_cpu_and_gpu_training_modes(self):
        result = self._run("--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("validate", result.stdout)
        self.assertIn("run", result.stdout)
        self.assertIn("CPU LoRA or CUDA", result.stdout)
        self.assertIn("4-bit QLoRA", result.stdout)


if __name__ == "__main__":
    unittest.main()
