import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest.mock import patch

from meiqx.orchestrator import Orchestrator, PipelineExecutionError
from meiqx.scheduler import Scheduler


FAKE_WORKER = r"""
import json
import os
import sys
import time

request = json.load(sys.stdin)
spec = request["model_config"]
marker = MARKER_PATH
try:
    fd = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(fd)
except FileExistsError:
    print("parallel model execution detected", file=sys.stderr)
    raise SystemExit(23)

try:
    time.sleep(0.04)
    if spec.get("kind") == "router":
        routing = json.loads(request["input"]["messages"][-1]["content"])
        original = routing["request"]
        if original == "missing-task":
            route = {"workflow": "coding-review"}
        else:
            selected = "not-allowed" if original == "invalid-route" else "coding-review"
            route = {"workflow": selected, "task": original}
        output = {"text": json.dumps(route)}
    else:
        context = json.loads(request["input"]["messages"][-1]["content"])
        output = {
            "label": spec["label"],
            "task": context["task"],
            "previous": context["previous_output"],
        }
    print(json.dumps({"ok": True, "output": output}))
finally:
    os.unlink(marker)
"""


class OrchestratorTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.marker = self.root / "one-model-at-a-time"
        self.worker = self.root / "worker.py"
        worker_source = FAKE_WORKER.replace("MARKER_PATH", repr(str(self.marker)))
        self.worker.write_text(textwrap.dedent(worker_source), encoding="utf-8")

        command = [sys.executable, str(self.worker)]
        self.config = {
            "database": str(self.root / "meiqx.sqlite3"),
            "lock_file": str(self.root / "scheduler.lock"),
            "min_free_mb": 1,
            "models": {
                "router": {
                    "command": command,
                    "kind": "router",
                    "default_context_tokens": 512,
                    "max_context_tokens": 2048,
                },
                "coder": {
                    "command": command,
                    "kind": "specialist",
                    "label": "coder",
                    "default_context_tokens": 1024,
                    "max_context_tokens": 4096,
                },
                "reviewer": {
                    "command": command,
                    "kind": "specialist",
                    "label": "reviewer",
                    "default_context_tokens": 1024,
                    "max_context_tokens": 4096,
                },
            },
            "coordinator": {
                "model": "router",
                "allowed_workflows": ["coding-review"],
                "context_tokens": 512,
            },
            "workflows": {
                "coding-review": {
                    "description": "Write code, then independently review it.",
                    "stages": [
                        {
                            "name": "coder",
                            "model": "coder",
                            "system_prompt": "Write the requested code.",
                        },
                        {
                            "name": "reviewer",
                            "model": "reviewer",
                            "system_prompt": "Review and improve the previous result.",
                        },
                    ],
                }
            },
        }
        self.scheduler = Scheduler(self.config)
        self.orchestrator = Orchestrator(self.scheduler)

    def tearDown(self):
        self.scheduler.close()
        self.temp_dir.cleanup()

    def test_coordinator_example_config_is_valid_and_all_routes_resolve(self):
        example_path = Path(__file__).resolve().parents[1] / "meiqx.coordinator.example.json"
        example = json.loads(example_path.read_text(encoding="utf-8"))
        scheduler = Scheduler({
            **example,
            "database": str(self.root / "example.sqlite3"),
            "lock_file": str(self.root / "example.lock"),
        })
        try:
            orchestrator = Orchestrator(scheduler)
            allowed = example["coordinator"]["allowed_workflows"]
            self.assertEqual(set(allowed), set(example["workflows"]))
            for workflow_name in allowed:
                stages = orchestrator._validate_workflow(workflow_name)
                self.assertGreaterEqual(len(stages), 1)
                self.assertTrue(all(stage["model"] in example["models"] for stage in stages))
        finally:
            scheduler.close()

    def test_router_selects_allowlisted_workflow_and_passes_results_forward(self):
        with patch("meiqx.scheduler.require_memory", return_value=4096):
            result = self.orchestrator.coordinate("build a calculator")

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["workflow"], "coding-review")
        self.assertEqual(result["route"]["task"], "build a calculator")

        final_output = result["result"]
        self.assertEqual(final_output["label"], "reviewer")
        self.assertEqual(final_output["previous"]["label"], "coder")
        self.assertIsNone(final_output["previous"]["previous"])

        detail = self.scheduler.store.pipeline_detail(result["run_id"])
        self.assertEqual(detail["status"], "completed")
        self.assertEqual(
            [step["name"] for step in detail["steps"]],
            ["coordinator-router", "coder", "reviewer"],
        )
        self.assertTrue(all(step["status"] == "completed" for step in detail["steps"]))
        self.assertTrue(all(step["metrics"] is not None for step in detail["steps"]))
        self.assertTrue(all(step["metrics"]["memory_samples"] > 0 for step in detail["steps"]))
        self.assertFalse(self.marker.exists())

    def test_router_cannot_select_a_workflow_outside_allowlist(self):
        with patch("meiqx.scheduler.require_memory", return_value=4096):
            with self.assertRaises(PipelineExecutionError) as raised:
                self.orchestrator.coordinate("invalid-route")

        detail = self.scheduler.store.pipeline_detail(raised.exception.run_id)
        self.assertEqual(detail["status"], "failed")
        self.assertEqual(len(detail["steps"]), 1)
        self.assertEqual(detail["steps"][0]["name"], "coordinator-router")
        self.assertFalse(self.marker.exists())

    def test_router_must_return_exact_required_schema(self):
        with patch("meiqx.scheduler.require_memory", return_value=4096):
            with self.assertRaises(PipelineExecutionError) as raised:
                self.orchestrator.coordinate("missing-task")
        detail = self.scheduler.store.pipeline_detail(raised.exception.run_id)
        self.assertEqual(detail["status"], "failed")
        self.assertEqual(len(detail["steps"]), 1)
        self.assertIn("exactly workflow and task", detail["error"])

    def test_direct_workflow_is_sequential_and_persisted(self):
        with patch("meiqx.scheduler.require_memory", return_value=4096):
            result = self.orchestrator.run_workflow(
                "coding-review", {"request": "write a test"}
            )
        self.assertEqual(result["status"], "completed")
        detail = self.scheduler.store.pipeline_detail(result["run_id"])
        self.assertEqual([s["model"] for s in detail["steps"]], ["coder", "reviewer"])
        self.assertFalse(self.marker.exists())

    def test_oversized_stage_output_fails_and_is_recorded(self):
        limited_config = dict(self.config)
        limited_config["max_pipeline_output_bytes"] = 1
        limited_scheduler = Scheduler(limited_config)
        try:
            orchestrator = Orchestrator(limited_scheduler)
            with patch("meiqx.scheduler.require_memory", return_value=4096):
                with self.assertRaises(PipelineExecutionError) as raised:
                    orchestrator.run_workflow("coding-review", "produce output")
            detail = limited_scheduler.store.pipeline_detail(raised.exception.run_id)
            self.assertEqual(detail["status"], "failed")
            self.assertEqual(detail["steps"][0]["status"], "failed")
        finally:
            limited_scheduler.close()

    def test_duplicate_run_id_does_not_corrupt_existing_completed_run(self):
        with patch("meiqx.scheduler.require_memory", return_value=4096):
            first = self.orchestrator.run_workflow(
                "coding-review", "first", run_id="stable-run-id"
            )
            with self.assertRaises(PipelineExecutionError):
                self.orchestrator.run_workflow(
                    "coding-review", "second", run_id="stable-run-id"
                )

        detail = self.scheduler.store.pipeline_detail("stable-run-id")
        self.assertEqual(first["status"], "completed")
        self.assertEqual(detail["status"], "completed")
        self.assertEqual(detail["input"], "first")


if __name__ == "__main__":
    unittest.main()
