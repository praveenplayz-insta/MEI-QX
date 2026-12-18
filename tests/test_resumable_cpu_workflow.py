import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class ResumableCpuWorkflowTests(unittest.TestCase):
    def test_cpu_training_workflow_is_manual_and_checkpointed(self):
        workflow = (ROOT / ".github" / "workflows" / "cpu-specialist-training.yml").read_text(encoding="utf-8")
        self.assertIn("workflow_dispatch:", workflow)
        self.assertIn("runs-on: ubuntu-24.04", workflow)
        self.assertIn('training-cpu', (ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertIn("actions/download-artifact@v4", workflow)
        self.assertIn("actions/upload-artifact@v4", workflow)
        self.assertIn("resume_run_id", workflow)
        self.assertIn("createWorkflowDispatch", workflow)
        self.assertIn("time_budget_minutes", workflow)
        self.assertIn("Qwen/Qwen2.5-Coder-0.5B-Instruct", workflow)
        self.assertNotIn("RUN_EXPORT = True", workflow)


if __name__ == "__main__":
    unittest.main()
