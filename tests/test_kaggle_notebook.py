import ast
import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "MEI-QX_Coding_QLoRA_Kaggle.ipynb"


class KaggleNotebookTests(unittest.TestCase):
    def test_every_code_cell_has_valid_python_syntax(self):
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        self.assertEqual(notebook["nbformat"], 4)
        code_cells = [cell for cell in notebook["cells"] if cell.get("cell_type") == "code"]
        self.assertTrue(code_cells)
        for index, cell in enumerate(code_cells):
            source = "".join(cell.get("source", []))
            with self.subTest(cell=index):
                ast.parse(source, filename=f"kaggle-notebook-cell-{index}")

    def test_cpu_mode_is_the_default_and_training_cell_is_enabled(self):
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        sources = [
            "".join(cell.get("source", []))
            for cell in notebook["cells"]
            if cell.get("cell_type") == "code"
        ]
        combined = "\n".join(sources)
        self.assertIn('EXECUTION_MODE = "cpu"', combined)
        self.assertIn('"training_method": "lora_cpu"', combined)
        self.assertIn('RUN_TRAINING = True', combined)
        self.assertIn("training-cpu", combined)
        self.assertNotIn("nvidia-smi", combined)


if __name__ == "__main__":
    unittest.main()
