import inspect
import json
import tempfile
import unittest
from pathlib import Path

from meiqx.qlora import _make_training_arguments


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = {
    "coding": ROOT / "notebooks" / "MEI-QX_Coding_Specialist_Kaggle.ipynb",
    "reviewer": ROOT / "notebooks" / "MEI-QX_Code_Reviewer_Specialist_Kaggle.ipynb",
}


class KaggleSpecialistNotebookTests(unittest.TestCase):
    def test_both_notebooks_have_valid_python_code_cells(self):
        for role, path in NOTEBOOKS.items():
            notebook = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(notebook["nbformat"], 4)
            code_cells = [cell for cell in notebook["cells"] if cell.get("cell_type") == "code"]
            self.assertTrue(code_cells)
            for index, cell in enumerate(code_cells):
                source = "".join(cell.get("source", []))
                with self.subTest(role=role, cell=index):
                    compile(source, f"{role}-kaggle-cell-{index}", "exec")

    def test_coding_and_reviewer_configs_are_separate(self):
        coding = json.loads(NOTEBOOKS["coding"].read_text(encoding="utf-8"))
        reviewer = json.loads(NOTEBOOKS["reviewer"].read_text(encoding="utf-8"))
        coding_source = "\n".join("".join(c.get("source", [])) for c in coding["cells"])
        reviewer_source = "\n".join("".join(c.get("source", [])) for c in reviewer["cells"])
        self.assertIn('"role": "coding"', coding_source)
        self.assertIn('"role": "reviewer"', reviewer_source)
        self.assertIn("meiqx-coding-specialist-run", coding_source)
        self.assertIn("meiqx-code-reviewer-specialist-run", reviewer_source)
        self.assertIn("Nan-Do", coding_source)
        self.assertIn("irfanalee/github-code-review-full", reviewer_source)

    def test_notebooks_refresh_repo_and_verify_compatibility_fix(self):
        for role, path in NOTEBOOKS.items():
            notebook = json.loads(path.read_text(encoding="utf-8"))
            source = "\n".join("".join(c.get("source", [])) for c in notebook["cells"])
            with self.subTest(role=role):
                self.assertIn('fetch", "origin", "main"', source)
                self.assertIn('reset", "--hard", "origin/main"', source)
                self.assertIn('if "warmup_ratio" in parameters:', source)
                self.assertIn('RUN_TRAINING', source) if role == "coding" else self.assertIn('meiqx-train", "run"', source)
                self.assertIn('"training_method": "lora_cpu"', source)

    def test_training_arguments_omits_warmup_when_api_does_not_support_it(self):
        captured = {}

        class OlderTrainingArguments:
            def __init__(self, **kwargs):
                captured.update(kwargs)

        with tempfile.TemporaryDirectory() as directory:
            _make_training_arguments(
                OlderTrainingArguments,
                {
                    "num_train_epochs": 1,
                    "learning_rate": 1e-4,
                    "per_device_train_batch_size": 1,
                    "gradient_accumulation_steps": 1,
                    "save_strategy": "steps",
                    "save_steps": 25,
                    "gradient_checkpointing": True,
                    "seed": 42,
                },
                Path(directory),
                False,
                cpu_mode=True,
            )
        self.assertNotIn("warmup_ratio", captured)
        self.assertIn("evaluation_strategy", captured)

    def test_training_arguments_passes_warmup_only_when_api_supports_it(self):
        captured = {}

        class NewerTrainingArguments:
            def __init__(self, warmup_ratio=None, **kwargs):
                captured["warmup_ratio"] = warmup_ratio
                captured.update(kwargs)

        with tempfile.TemporaryDirectory() as directory:
            _make_training_arguments(
                NewerTrainingArguments,
                {
                    "num_train_epochs": 1,
                    "learning_rate": 1e-4,
                    "per_device_train_batch_size": 1,
                    "gradient_accumulation_steps": 1,
                    "save_strategy": "steps",
                    "save_steps": 25,
                    "gradient_checkpointing": True,
                    "seed": 42,
                },
                Path(directory),
                False,
                cpu_mode=True,
            )
        self.assertEqual(captured["warmup_ratio"], 0.03)


if __name__ == "__main__":
    unittest.main()
