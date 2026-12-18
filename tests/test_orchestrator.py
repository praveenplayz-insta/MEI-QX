import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest.mock import patch

from meiqx.adaptive import model_profile_fingerprint
from meiqx.calibration import benchmark_compatibility, benchmark_environment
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
                "coder-auto-small": {
                    "command": command,
                    "kind": "specialist",
                    "label": "coder-auto-small",
                    "roles": ["coding"],
                    "quantization": "Q4_K_M",
                    "gpu_layers": 0,
                    "threads": 4,
                    "default_context_tokens": 512,
                    "max_context_tokens": 2048,
                    "model_weights_mb": 160,
                    "runtime_overhead_mb": 80,
                    "kv_cache_mb_per_1k_tokens": 16,
                    "memory_reserve_mb": 64,
                },
                "coder-auto-large": {
                    "command": command,
                    "kind": "specialist",
                    "label": "coder-auto-large",
                    "roles": ["coding"],
                    "quantization": "Q4_K_M",
                    "gpu_layers": 0,
                    "threads": 4,
                    "default_context_tokens": 512,
                    "max_context_tokens": 2048,
                    "model_weights_mb": 700,
                    "runtime_overhead_mb": 120,
                    "kv_cache_mb_per_1k_tokens": 32,
                    "memory_reserve_mb": 128,
                },
                "coder-auto-unrunnable": {
                    "command": ["meiqx-no-such-worker-command"],
                    "kind": "specialist",
                    "label": "coder-auto-unrunnable",
                    "roles": ["coding"],
                    "default_context_tokens": 512,
                    "max_context_tokens": 2048,
                    "model_weights_mb": 10,
                    "runtime_overhead_mb": 10,
                    "kv_cache_mb_per_1k_tokens": 1,
                    "memory_reserve_mb": 32,
                },
                "reviewer-auto": {
                    "command": command,
                    "kind": "specialist",
                    "label": "reviewer-auto",
                    "roles": ["code-review"],
                    "default_context_tokens": 512,
                    "max_context_tokens": 2048,
                    "model_weights_mb": 220,
                    "runtime_overhead_mb": 90,
                    "kv_cache_mb_per_1k_tokens": 16,
                    "memory_reserve_mb": 64,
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
                },
                "coding-review-auto": {
                    "description": "Choose resource-eligible models by specialist role at each stage.",
                    "stages": [
                        {
                            "name": "auto-coder",
                            "model_role": "coding",
                            "context_tokens": 512,
                            "system_prompt": "Write the requested code.",
                        },
                        {
                            "name": "auto-reviewer",
                            "model_role": "code-review",
                            "context_tokens": 512,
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
                self.assertTrue(all(
                    stage["model"] in example["models"]
                    if stage["model"] is not None
                    else bool(stage["model_role"])
                    for stage in stages
                ))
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


    def test_role_based_workflow_selects_lowest_memory_eligible_models_sequentially(self):
        with patch("meiqx.scheduler.available_memory_mb", return_value=4096), patch(
            "meiqx.scheduler.require_memory", return_value=4096
        ):
            result = self.orchestrator.run_workflow(
                "coding-review-auto", {"request": "write a small program"}
            )

        self.assertEqual(result["status"], "completed")
        detail = self.scheduler.store.pipeline_detail(result["run_id"])
        self.assertEqual(
            [step["model"] for step in detail["steps"]],
            ["coder-auto-small", "reviewer-auto"],
        )
        self.assertEqual(
            [step["metrics"]["model_selection"]["role"] for step in detail["steps"]],
            ["coding", "code-review"],
        )
        self.assertTrue(all(
            step["metrics"]["model_selection"]["selection_policy"]
            == "lowest_estimated_memory_among_eligible"
            for step in detail["steps"]
        ))
        self.assertFalse(self.marker.exists())

    def test_role_based_workflow_fails_closed_when_no_model_fits_memory(self):
        with patch("meiqx.scheduler.available_memory_mb", return_value=1):
            with self.assertRaises(PipelineExecutionError) as raised:
                self.orchestrator.run_workflow(
                    "coding-review-auto", {"request": "write a small program"}
                )
        detail = self.scheduler.store.pipeline_detail(raised.exception.run_id)
        self.assertEqual(detail["status"], "failed")
        self.assertEqual(detail["steps"], [])
        self.assertIn("No verified runnable model", detail["error"])
        self.assertFalse(self.marker.exists())


    def test_benchmark_policy_selects_highest_scoring_comparable_specialist(self):
        environment = benchmark_environment()
        suite_sha = "c" * 64
        summaries = []
        for model_id, score in (
            ("coder-auto-small", 72.0),
            ("coder-auto-large", 96.0),
        ):
            spec = self.scheduler.models[model_id]
            compatibility = benchmark_compatibility(
                spec, suite_sha, environment["fingerprint"], 512
            )
            self.assertIsNotNone(compatibility)
            summaries.append({
                "model": model_id,
                "model_profile_fingerprint": model_profile_fingerprint(model_id, spec),
                "benchmark_compatibility": compatibility,
                "rubric_score_percent": score,
                "rubric_pass_rate_percent": score,
                "scored_cases": 4,
                "completed_cases": 4,
                "failed_cases": 0,
                "average_duration_seconds": 2.0,
                "peak_process_tree_rss_mb": 600,
            })
        self.scheduler.store.save_benchmark_model_results(
            "calibrated-selection-test",
            {"sha256": suite_sha, "name": "same-suite"},
            environment["fingerprint"],
            summaries,
        )
        self.orchestrator.workflows["coding-review-auto"]["stages"][0][
            "selection_policy"
        ] = "benchmark"

        with patch("meiqx.scheduler.available_memory_mb", return_value=4096), patch(
            "meiqx.scheduler.require_memory", return_value=4096
        ):
            result = self.orchestrator.run_workflow(
                "coding-review-auto", {"request": "write a small program"}
            )

        detail = self.scheduler.store.pipeline_detail(result["run_id"])
        self.assertEqual(detail["steps"][0]["model"], "coder-auto-large")
        selection = detail["steps"][0]["metrics"]["model_selection"]
        self.assertTrue(selection["benchmark_used"])
        self.assertEqual(
            selection["benchmark_calibration"]["rubric_score_percent"], 96.0
        )
        self.assertEqual(
            selection["selection_policy"],
            "benchmark_score_then_pass_rate_then_latency_then_memory",
        )
        self.assertFalse(self.marker.exists())

    def test_benchmark_only_policy_fails_when_history_is_missing(self):
        self.orchestrator.workflows["coding-review-auto"]["stages"][0][
            "selection_policy"
        ] = "benchmark"
        with patch("meiqx.scheduler.available_memory_mb", return_value=4096):
            with self.assertRaises(PipelineExecutionError) as raised:
                self.orchestrator.run_workflow(
                    "coding-review-auto", {"request": "write a small program"}
                )
        detail = self.scheduler.store.pipeline_detail(raised.exception.run_id)
        self.assertEqual(detail["status"], "failed")
        self.assertIn("Benchmark selection requires comparable", detail["error"])
        self.assertEqual(detail["steps"], [])
        self.assertFalse(self.marker.exists())

    def test_workflow_rejects_ambiguous_fixed_and_role_model_selection(self):
        self.orchestrator.workflows["ambiguous"] = {
            "stages": [{
                "name": "ambiguous",
                "model": "coder",
                "model_role": "coding",
            }]
        }
        with self.assertRaisesRegex(ValueError, "exactly one"):
            self.orchestrator._validate_workflow("ambiguous")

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
