import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from meiqx.diagnostics import doctor, model_profiles


class DiagnosticsTests(unittest.TestCase):
    def test_doctor_checks_worker_executable_and_memory(self):
        config = {
            "min_free_mb": 100,
            "models": {
                "echo": {
                    "command": [sys.executable, "-c", "pass"],
                    "default_context_tokens": 512,
                    "max_context_tokens": 2048,
                    "model_weights_mb": 200,
                    "runtime_overhead_mb": 50,
                    "kv_cache_mb_per_1k_tokens": 16,
                    "memory_reserve_mb": 100,
                }
            },
        }
        with patch("meiqx.diagnostics.available_memory_mb", return_value=1024):
            report = doctor(config)

        self.assertEqual(report["ready_model_count"], 1)
        model = report["models"][0]
        self.assertTrue(model["worker_executable_found"])
        self.assertTrue(model["memory_fit"])
        self.assertTrue(model["ready"])
        self.assertEqual(model["estimated_required_mb"], 359)

    def test_doctor_flags_missing_llama_server_and_model_file(self):
        config = {
            "models": {
                "coder": {
                    "command": [sys.executable, "-m", "meiqx.workers.llama_cpp_worker"],
                    "backend": "llama.cpp",
                    "llama_server": "/no/such/llama-server",
                    "model_path": "/no/such/model.gguf",
                    "default_context_tokens": 1024,
                    "max_context_tokens": 2048,
                }
            }
        }
        with patch("meiqx.diagnostics.available_memory_mb", return_value=8192):
            report = doctor(config)

        model = report["models"][0]
        self.assertTrue(model["worker_executable_found"])
        self.assertFalse(model["llama_server_found"])
        self.assertFalse(model["model_file_found"])
        self.assertFalse(model["ready"])

    def test_doctor_does_not_mark_unknown_ram_as_ready(self):
        config = {
            "models": {
                "echo": {
                    "command": [sys.executable, "-c", "pass"],
                    "default_context_tokens": 512,
                    "max_context_tokens": 1024,
                }
            }
        }
        with patch("meiqx.diagnostics.available_memory_mb", return_value=None):
            report = doctor(config)
        model = report["models"][0]
        self.assertIsNone(model["memory_fit"])
        self.assertFalse(model["ready"])
        self.assertTrue(any("unverified" in issue for issue in model["issues"]))

    def test_model_profiles_returns_invalid_context_errors(self):
        profiles = model_profiles({
            "models": {
                "bad": {
                    "default_context_tokens": 8192,
                    "max_context_tokens": 2048,
                }
            }
        })
        self.assertFalse(profiles[0]["valid"])
        self.assertIn("context", profiles[0]["error"].lower())


if __name__ == "__main__":
    unittest.main()
