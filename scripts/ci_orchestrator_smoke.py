"""Real llama.cpp multi-stage orchestrator smoke test for GitHub Actions."""

import json
import os
import tempfile
from pathlib import Path

from meiqx.orchestrator import Orchestrator
from meiqx.scheduler import Scheduler


model_path = os.environ["MEIQX_GGUF_PATH"]
llama_server = os.environ["MEIQX_LLAMA_SERVER"]

with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    model = {
        "command": ["python", "-m", "meiqx.workers.llama_cpp_worker"],
        "backend": "llama.cpp",
        "llama_server": llama_server,
        "model_path": model_path,
        "default_context_tokens": 1024,
        "max_context_tokens": 2048,
        "model_weights_mb": 750,
        "runtime_overhead_mb": 500,
        "kv_cache_mb_per_1k_tokens": 32,
        "memory_reserve_mb": 512,
        "gpu_layers": 0,
        "threads": 2,
        "startup_timeout_seconds": 180,
        "api_timeout_seconds": 600,
        "timeout_seconds": 900,
    }
    config = {
        "database": str(root / "pipelines.sqlite3"),
        "lock_file": str(root / "scheduler.lock"),
        "min_free_mb": 1200,
        "timeout_seconds": 900,
        "max_workflow_stages": 4,
        "max_pipeline_output_bytes": 512 * 1024,
        "models": {"tinyllama-ci": model},
        "workflows": {
            "tinyllama-two-stage": {
                "description": "Run two real model stages sequentially.",
                "stages": [
                    {
                        "name": "draft",
                        "model": "tinyllama-ci",
                        "context_tokens": 1024,
                        "temperature": 0.1,
                        "max_tokens": 16,
                        "system_prompt": "Write one short sentence that answers the task.",
                    },
                    {
                        "name": "review",
                        "model": "tinyllama-ci",
                        "context_tokens": 1024,
                        "temperature": 0.1,
                        "max_tokens": 16,
                        "system_prompt": "Review the previous answer and return a concise improved sentence.",
                    },
                ],
            }
        },
    }
    scheduler = Scheduler(config)
    try:
        result = Orchestrator(scheduler).run_workflow(
            "tinyllama-two-stage",
            "Explain why MEI-QX runs specialist models one at a time.",
        )
        detail = scheduler.store.pipeline_detail(result["run_id"])
        print(json.dumps(detail, indent=2))
        if result["status"] != "completed":
            raise SystemExit("MEI-QX orchestrator pipeline did not complete")
        if len(detail["steps"]) != 2:
            raise SystemExit("Expected exactly two model stages")
        if not all(step["status"] == "completed" for step in detail["steps"]):
            raise SystemExit("One or more model stages failed")
        if not all(
            step.get("metrics") and step["metrics"].get("memory_samples", 0) > 0
            for step in detail["steps"]
        ):
            raise SystemExit("Runtime telemetry missing from one or more model stages")
        if Path("/proc/self/status").exists() and not all(
            step["metrics"].get("process_tree_peak_rss_mb") is not None
            for step in detail["steps"]
        ):
            raise SystemExit("Linux process-tree RSS was not captured for every stage")
        if not isinstance(result["result"], dict) or not result["result"].get("text", "").strip():
            raise SystemExit("Final model stage returned no text")
        print("REAL LLAMA.CPP SEQUENTIAL ORCHESTRATOR TEST PASSED")
    finally:
        scheduler.close()
