import json
import tempfile
import unittest
from pathlib import Path

from meiqx.training import (
    dry_run_report,
    load_and_split_dataset,
    prepare_training_run,
    validate_checks,
    validate_training_config,
)
from meiqx.qlora import _passes_checks


def _write_jsonl(path, rows):
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    return path


class TrainingDatasetTests(unittest.TestCase):
    def _rows(self, count=10):
        return [
            {
                "id": f"case-{index}",
                "role": "coding",
                "prompt": f"Write a Python function that handles case {index}.",
                "completion": f"def solve_{index}():\n    return {index}",
                "checks": {"contains_all": [f"return {index}"]},
            }
            for index in range(count)
        ]

    def test_deterministic_split_is_repeatable_and_disjoint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = _write_jsonl(Path(directory) / "data.jsonl", self._rows())
            train_a, valid_a, manifest_a = load_and_split_dataset(path, "coding", 0.2, 9)
            train_b, valid_b, manifest_b = load_and_split_dataset(path, "coding", 0.2, 9)
            self.assertEqual([x["id"] for x in train_a], [x["id"] for x in train_b])
            self.assertEqual([x["id"] for x in valid_a], [x["id"] for x in valid_b])
            self.assertEqual(manifest_a["dataset_sha256"], manifest_b["dataset_sha256"])
            self.assertEqual(len(train_a), 8)
            self.assertEqual(len(valid_a), 2)
            self.assertFalse(
                {x["prompt"] for x in train_a}.intersection({x["prompt"] for x in valid_a})
            )
            self.assertEqual(manifest_a["split_strategy"], "deterministic_prompt_group_split")

    def test_explicit_train_and_validation_splits_are_respected(self):
        rows = self._rows(4)
        for index, row in enumerate(rows):
            row["split"] = "train" if index < 3 else "validation"
        with tempfile.TemporaryDirectory() as directory:
            path = _write_jsonl(Path(directory) / "data.jsonl", rows)
            train, validation, manifest = load_and_split_dataset(path, "coding")
        self.assertEqual(len(train), 3)
        self.assertEqual(len(validation), 1)
        self.assertEqual(manifest["split_strategy"], "explicit")

    def test_duplicate_prompts_are_kept_in_the_same_automatic_split(self):
        rows = self._rows(8)
        rows.append({**rows[0], "id": "case-duplicate"})
        with tempfile.TemporaryDirectory() as directory:
            path = _write_jsonl(Path(directory) / "data.jsonl", rows)
            train, validation, _ = load_and_split_dataset(path, "coding", 0.25, 4)
        train_prompts = {item["prompt"] for item in train}
        validation_prompts = {item["prompt"] for item in validation}
        self.assertFalse(train_prompts.intersection(validation_prompts))
        self.assertEqual(
            sum(item["prompt"] == rows[0]["prompt"] for item in train + validation),
            2,
        )

    def test_instruction_input_output_schema_is_supported(self):
        rows = [
            {"id": "a", "role": "coding", "instruction": "Write a function.", "input": "Return 2.", "output": "def f(): return 2", "split": "train"},
            {"id": "b", "role": "coding", "instruction": "Write another function.", "output": "def g(): return 3", "split": "validation"},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = _write_jsonl(Path(directory) / "data.jsonl", rows)
            train, valid, _ = load_and_split_dataset(path, "coding")
        self.assertIn("Input:", train[0]["prompt"])
        self.assertEqual(valid[0]["completion"], "def g(): return 3")

    def test_rejects_missing_file_and_invalid_json(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing.jsonl"
            with self.assertRaisesRegex(ValueError, "does not exist"):
                load_and_split_dataset(missing, "coding")
            broken = Path(directory) / "broken.jsonl"
            broken.write_text("{bad json}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not valid UTF-8 JSON"):
                load_and_split_dataset(broken, "coding")

    def test_rejects_too_few_rows_and_empty_text(self):
        with tempfile.TemporaryDirectory() as directory:
            one = _write_jsonl(Path(directory) / "one.jsonl", self._rows(1))
            with self.assertRaisesRegex(ValueError, "at least two examples"):
                load_and_split_dataset(one, "coding")
            empty = _write_jsonl(Path(directory) / "empty.jsonl", [
                {"id": "a", "prompt": " ", "completion": "ok"},
                {"id": "b", "prompt": "another", "completion": "ok"},
            ])
            with self.assertRaisesRegex(ValueError, "cannot be empty"):
                load_and_split_dataset(empty, "coding")

    def test_rejects_role_mismatch_duplicate_ids_and_partial_split_columns(self):
        with tempfile.TemporaryDirectory() as directory:
            mismatch = _write_jsonl(Path(directory) / "mismatch.jsonl", [
                {"id": "a", "role": "research", "prompt": "x", "completion": "y"},
                {"id": "b", "prompt": "z", "completion": "w"},
            ])
            with self.assertRaisesRegex(ValueError, "does not match configured role"):
                load_and_split_dataset(mismatch, "coding")
            duplicate = _write_jsonl(Path(directory) / "duplicate.jsonl", [
                {"id": "same", "prompt": "x", "completion": "y"},
                {"id": "same", "prompt": "z", "completion": "w"},
            ])
            with self.assertRaisesRegex(ValueError, "Duplicate example id"):
                load_and_split_dataset(duplicate, "coding")
            mixed = _write_jsonl(Path(directory) / "mixed.jsonl", [
                {"id": "a", "prompt": "x", "completion": "y", "split": "train"},
                {"id": "b", "prompt": "z", "completion": "w"},
            ])
            with self.assertRaisesRegex(ValueError, "every JSONL row"):
                load_and_split_dataset(mixed, "coding")

    def test_rejects_explicit_prompt_leakage_and_missing_partition(self):
        with tempfile.TemporaryDirectory() as directory:
            leakage = _write_jsonl(Path(directory) / "leak.jsonl", [
                {"id": "a", "prompt": "same", "completion": "1", "split": "train"},
                {"id": "b", "prompt": " same ", "completion": "2", "split": "validation"},
            ])
            with self.assertRaisesRegex(ValueError, "same prompt appears"):
                load_and_split_dataset(leakage, "coding")
            no_validation = _write_jsonl(Path(directory) / "no-validation.jsonl", [
                {"id": "a", "prompt": "one", "completion": "1", "split": "train"},
                {"id": "b", "prompt": "two", "completion": "2", "split": "train"},
            ])
            with self.assertRaisesRegex(ValueError, "at least one train and one validation"):
                load_and_split_dataset(no_validation, "coding")

    def test_validation_fraction_and_role_are_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            path = _write_jsonl(Path(directory) / "data.jsonl", self._rows())
            with self.assertRaisesRegex(ValueError, "validation_fraction"):
                load_and_split_dataset(path, "coding", 0.01)
            with self.assertRaisesRegex(ValueError, "role must be"):
                load_and_split_dataset(path, "../coding")


class TrainingConfigTests(unittest.TestCase):
    def _config(self):
        return {
            "base_model": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
            "role": "coding",
            "dataset_path": "data.jsonl",
            "output_dir": "adapter-output",
        }

    def test_defaults_and_training_plan_are_explicitly_sequential(self):
        config = validate_training_config(self._config())
        self.assertEqual(config["lora_r"], 16)
        self.assertTrue(config["load_in_4bit"])
        self.assertEqual(config["gradient_accumulation_steps"], 8)
        self.assertEqual(config["max_seq_length"], 1024)

    def test_cpu_lora_config_is_valid_and_preflight_does_not_require_cuda(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [
                {"id": "a", "role": "coding", "prompt": "write a", "completion": "answer a", "split": "train"},
                {"id": "b", "role": "coding", "prompt": "write b", "completion": "answer b", "split": "validation"},
            ]
            dataset = _write_jsonl(root / "data.jsonl", rows)
            config = {
                **self._config(),
                "dataset_path": dataset.name,
                "output_dir": "cpu-adapter",
                "training_method": "lora_cpu",
                "load_in_4bit": False,
                "cpu_num_threads": 2,
            }
            config_path = root / "train.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            prepared = prepare_training_run(config_path)
            report = dry_run_report(prepared)
        self.assertEqual(report["training"]["method"], "LoRA (full-precision CPU)")
        self.assertFalse(report["execution"]["requires_cuda_gpu"])
        self.assertEqual(report["execution"]["device"], "cpu")
        self.assertEqual(report["execution"]["cpu_threads"], 2)

    def test_resumable_training_settings_are_validated(self):
        config = validate_training_config({
            **self._config(),
            "training_method": "lora_cpu",
            "load_in_4bit": False,
            "save_strategy": "steps",
            "save_steps": 25,
            "time_budget_minutes": 240,
            "resume_from_checkpoint": "auto",
        })
        self.assertEqual(config["save_strategy"], "steps")
        self.assertEqual(config["save_steps"], 25)
        self.assertEqual(config["time_budget_minutes"], 240)
        self.assertEqual(config["resume_from_checkpoint"], "auto")
        for invalid in (
            {"save_strategy": "minute"},
            {"time_budget_minutes": 301},
            {"resume_from_checkpoint": ""},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_training_config({
                    **self._config(),
                    "training_method": "lora_cpu",
                    "load_in_4bit": False,
                    **invalid,
                })

    def test_cpu_lora_rejects_4bit_quantization(self):
        with self.assertRaisesRegex(ValueError, "CPU LoRA requires load_in_4bit=false"):
            validate_training_config({
                **self._config(),
                "training_method": "lora_cpu",
                "load_in_4bit": True,
            })

    def test_rejects_unknown_keys_and_invalid_qlora_settings(self):
        with self.assertRaisesRegex(ValueError, "Unsupported training config keys"):
            validate_training_config({**self._config(), "trust_remote_code": True})
        with self.assertRaisesRegex(ValueError, "4-bit QLoRA only"):
            validate_training_config({**self._config(), "load_in_4bit": False})
        with self.assertRaisesRegex(ValueError, "learning_rate"):
            validate_training_config({**self._config(), "learning_rate": 0})
        with self.assertRaisesRegex(ValueError, "lora_target_modules"):
            validate_training_config({**self._config(), "lora_target_modules": []})
        with self.assertRaisesRegex(ValueError, "gradient_checkpointing"):
            validate_training_config({**self._config(), "gradient_checkpointing": "yes"})

    def test_check_rules_apply_case_sensitivity_and_lengths(self):
        checks = validate_checks(
            {"contains_all": ["Needle"], "min_chars": 3, "case_sensitive": True},
            "sample",
        )
        self.assertTrue(_passes_checks("Needle found", "", checks))
        self.assertFalse(_passes_checks("needle found", "", checks))
        self.assertFalse(_passes_checks("Needle", "", {"min_chars": 10}))
        self.assertTrue(_passes_checks("Needle", "", {"contains_any": ["needle"]}))

    def test_prepare_config_resolves_paths_and_generates_manifest(self):
        rows = [
            {"id": "a", "role": "coding", "prompt": "write a", "completion": "answer a", "split": "train"},
            {"id": "b", "role": "coding", "prompt": "write b", "completion": "answer b", "split": "validation"},
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = _write_jsonl(root / "data.jsonl", rows)
            config = self._config()
            config["dataset_path"] = dataset.name
            config["output_dir"] = "out"
            config["lock_file"] = "data/runtime.lock"
            config_path = root / "train.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            prepared = prepare_training_run(config_path)
            report = dry_run_report(prepared)
        self.assertEqual(prepared["config"]["dataset_path"], str(dataset.resolve()))
        self.assertEqual(prepared["dataset_manifest"]["train_examples"], 1)
        self.assertEqual(report["execution"]["models_loaded_at_once"], 1)
        self.assertFalse(report["execution"]["parallel_training_models"])
        self.assertFalse(report["execution"]["automatic_hub_upload"])
        self.assertEqual(report["training"]["method"], "QLoRA")

    def test_preflight_reports_small_dataset_warning(self):
        rows = [
            {"id": "a", "prompt": "write a", "completion": "answer a", "split": "train"},
            {"id": "b", "prompt": "write b", "completion": "answer b", "split": "validation"},
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = _write_jsonl(root / "data.jsonl", rows)
            config = self._config()
            config["dataset_path"] = str(dataset)
            config_path = root / "train.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            report = dry_run_report(prepare_training_run(config_path))
        self.assertTrue(report["warnings"])
        self.assertIn("smoke-test", report["warnings"][0])


if __name__ == "__main__":
    unittest.main()
