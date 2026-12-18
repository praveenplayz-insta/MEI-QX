import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from meiqx.export import (
    _model_profile,
    estimate_kv_cache_mb_per_1k,
    export_dry_run_report,
    prepare_export,
    validate_export_config,
)


ROOT = Path(__file__).resolve().parents[1]


class ExportConfigTests(unittest.TestCase):
    def _raw(self):
        return {
            "adapter_dir": "adapter",
            "llama_cpp_dir": "llama.cpp",
            "output_dir": "out",
            "role": "coding",
            "quantization": "Q4_K_M",
        }

    def test_default_export_values_are_conservative_and_sequential(self):
        config = validate_export_config(self._raw())
        self.assertEqual(config["quantization"], "Q4_K_M")
        self.assertEqual(config["runtime_overhead_mb"], 768)
        self.assertEqual(config["memory_reserve_mb"], 512)
        self.assertFalse(config["keep_intermediates"])
        self.assertEqual(config["gpu_layers"], 0)

    def test_rejects_unknown_keys_and_invalid_quantization(self):
        with self.assertRaisesRegex(ValueError, "Unsupported export config keys"):
            validate_export_config({**self._raw(), "upload": True})
        with self.assertRaisesRegex(ValueError, "quantization must be one of"):
            validate_export_config({**self._raw(), "quantization": "NOT_A_QUANT"})
        with self.assertRaisesRegex(ValueError, "quantization must be one of"):
            validate_export_config({**self._raw(), "quantization": ["Q4_K_M"]})
        with self.assertRaisesRegex(ValueError, "role must be"):
            validate_export_config({**self._raw(), "role": "../coder"})
        with self.assertRaisesRegex(ValueError, "threads"):
            validate_export_config({**self._raw(), "threads": 0})

    def test_kv_cache_estimate_uses_grouped_query_attention(self):
        result = estimate_kv_cache_mb_per_1k({
            "num_hidden_layers": 28,
            "num_attention_heads": 12,
            "num_key_value_heads": 2,
            "hidden_size": 1536,
        })
        self.assertEqual(result, 27.344)

    def test_kv_cache_estimate_rejects_incomplete_model_config(self):
        with self.assertRaisesRegex(ValueError, "num_hidden_layers"):
            estimate_kv_cache_mb_per_1k({"hidden_size": 1024})

    def test_available_ram_uses_existing_cgroup_aware_runtime_detector(self):
        from meiqx.export import available_ram_gb
        with patch("meiqx.export._available_memory_mb", return_value=4096):
            self.assertEqual(available_ram_gb(), 4.0)
        with patch("meiqx.export._available_memory_mb", return_value=None):
            self.assertIsNone(available_ram_gb())

    def test_generated_profile_matches_existing_llama_cpp_worker_schema(self):
        config = validate_export_config({
            "adapter_dir": "adapter", "llama_cpp_dir": "llama.cpp",
            "output_dir": "out", "role": "coding"
        })
        profile = _model_profile(
            config,
            {
                "model_type": "qwen2",
                "num_hidden_layers": 28,
                "num_attention_heads": 12,
                "num_key_value_heads": 2,
                "hidden_size": 1536,
                "max_position_embeddings": 32768,
            },
            "/models/coding-q4km.gguf",
            1_500_000_000,
            "coding-adapter",
            "a" * 64,
        )
        self.assertEqual(profile["backend"], "llama.cpp")
        self.assertEqual(profile["architecture"], "qwen2")
        self.assertEqual(profile["roles"], ["coding"])
        self.assertEqual(profile["model_path"], "/models/coding-q4km.gguf")
        self.assertEqual(profile["default_context_tokens"], 2048)
        self.assertEqual(profile["max_context_tokens"], 32768)
        self.assertEqual(profile["model_weights_mb"], 1431)
        self.assertEqual(profile["quantization"], "Q4_K_M")


class ExportPreflightTests(unittest.TestCase):
    def _fixture(self, root):
        adapter = root / "adapter"
        adapter.mkdir()
        (adapter / "adapter_config.json").write_text(json.dumps({
            "peft_type": "LORA",
            "base_model_name_or_path": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
            "r": 16,
        }), encoding="utf-8")
        (adapter / "adapter_model.safetensors").write_bytes(b"safe-tensor-fixture")

        llama = root / "llama.cpp"
        llama.mkdir()
        (llama / "convert_hf_to_gguf.py").write_text("# fixture\n", encoding="utf-8")
        quantizer = llama / "build" / "bin" / "llama-quantize"
        quantizer.parent.mkdir(parents=True)
        quantizer.write_bytes(b"executable-fixture")

        config = {
            "adapter_dir": str(adapter),
            "llama_cpp_dir": str(llama),
            "output_dir": str(root / "export-output"),
            "role": "coding",
            "quantization": "Q4_K_M",
        }
        path = root / "export.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        return path, adapter, llama, config

    def test_preflight_validates_adapter_and_llama_cpp_tools(self):
        with tempfile.TemporaryDirectory() as directory:
            path, adapter, llama, raw = self._fixture(Path(directory))
            prepared = prepare_export(path)
            report = export_dry_run_report(prepared, free_ram_gb=20)
        self.assertEqual(report["status"], "preflight_passed")
        self.assertEqual(report["base_model"], "Qwen/Qwen2.5-Coder-1.5B-Instruct")
        self.assertEqual(report["quantization"], "Q4_K_M")
        self.assertEqual(report["safety"]["models_loaded_at_once"], 1)
        self.assertFalse(report["safety"]["automatic_hub_upload"])
        self.assertTrue(report["adapter_sha256"])

    def test_preflight_rejects_non_lora_adapter(self):
        with tempfile.TemporaryDirectory() as directory:
            path, adapter, _, _ = self._fixture(Path(directory))
            (adapter / "adapter_config.json").write_text(json.dumps({
                "peft_type": "PREFIX_TUNING",
                "base_model_name_or_path": "base",
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "LoRA adapters only"):
                prepare_export(path)

    def test_preflight_rejects_missing_safetensors_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            path, adapter, _, _ = self._fixture(Path(directory))
            (adapter / "adapter_model.safetensors").unlink()
            with self.assertRaisesRegex(ValueError, "adapter_model.safetensors"):
                prepare_export(path)

    def test_preflight_rejects_missing_quantizer(self):
        with tempfile.TemporaryDirectory() as directory:
            path, _, llama, _ = self._fixture(Path(directory))
            (llama / "build" / "bin" / "llama-quantize").unlink()
            with self.assertRaisesRegex(ValueError, "Missing llama-quantize"):
                prepare_export(path)

    def test_preflight_rejects_existing_output_files(self):
        with tempfile.TemporaryDirectory() as directory:
            path, _, _, raw = self._fixture(Path(directory))
            output = Path(raw["output_dir"])
            output.mkdir()
            (output / "do-not-overwrite.gguf").write_bytes(b"old")
            with self.assertRaisesRegex(ValueError, "not empty"):
                prepare_export(path)

    def test_cli_validate_does_not_import_ml_dependencies_or_run_export(self):
        with tempfile.TemporaryDirectory() as directory:
            path, _, _, _ = self._fixture(Path(directory))
            env = os.environ.copy()
            env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
            result = subprocess.run(
                [sys.executable, "-m", "meiqx.export_cli", "validate", "--config", str(path)],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["status"], "preflight_passed")
        self.assertEqual(report["quantization"], "Q4_K_M")

    def test_cli_help_explains_export_workflow(self):
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
        result = subprocess.run(
            [sys.executable, "-m", "meiqx.export_cli", "--help"],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("GGUF", result.stdout)
        self.assertIn("validate", result.stdout)
        self.assertIn("run", result.stdout)


if __name__ == "__main__":
    unittest.main()
