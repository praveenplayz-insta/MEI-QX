"""Real-model benchmark-history and calibrated role-routing smoke test."""

import json
import os
import tempfile
from pathlib import Path

from meiqx.benchmark import run_benchmark
from meiqx.orchestrator import Orchestrator
from meiqx.scheduler import Scheduler


model_path = os.environ["MEIQX_GGUF_PATH"]
llama_server = os.environ["MEIQX_LLAMA_SERVER"]

with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    base_model = {
        "command": ["python", "-m", "meiqx.workers.llama_cpp_worker"],
        "backend": "llama.cpp",
        "quantization": "Q4_K_M",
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
        "database": str(root / "calibration.sqlite3"),
        "lock_file": str(root / "scheduler.lock"),
        "min_free_mb": 1200,
        "timeout_seconds": 900,
        "max_workflow_stages": 2,
        "max_pipeline_output_bytes": 512 * 1024,
        "models": {
            "tinyllama-coder-a": {
                **base_model,
                "roles": ["coding"],
            },
            "tinyllama-coder-b": {
                **base_model,
                "roles": ["coding"],
            },
        },
        "workflows": {
            "benchmark-aware-coding": {
                "description": "Run one coding specialist chosen by compatible benchmark history.",
                "stages": [
                    {
                        "name": "calibrated-coding-specialist",
                        "model_role": "coding",
                        "selection_policy": "benchmark",
                        "minimum_benchmark_samples": 3,
                        "benchmark_history_limit": 3,
                        "context_tokens": 1024,
                        "temperature": 0.1,
                        "max_tokens": 48,
                        "system_prompt": "Answer the task accurately in a short paragraph.",
                    }
                ],
            }
        },
    }

    scheduler = Scheduler(config)
    try:
        report = run_benchmark(
            scheduler,
            ["tinyllama-coder-a", "tinyllama-coder-b"],
            iterations=1,
            report_path=root / "tinyllama-calibration.json",
        )
        if len(report["models"]) != 2:
            raise SystemExit("Expected benchmark summaries for both candidate profiles")
        if not all(
            item.get("benchmark_compatibility") is not None
            and item.get("actual_context_tokens") == 1024
            and item.get("scored_cases", 0) >= 3
            and item.get("failed_cases") == 0
            for item in report["models"]
        ):
            raise SystemExit("Benchmark profiles did not produce comparable scored evidence")

        history = scheduler.store.benchmark_history(
            models=["tinyllama-coder-a", "tinyllama-coder-b"],
            limit=10,
        )
        if len(history) != 2:
            raise SystemExit("Benchmark summaries were not persisted in SQLite")
        if len({item["compatibility_fingerprint"] for item in history}) != 1:
            raise SystemExit("Benchmark summaries do not share a compatibility group")

        result = Orchestrator(scheduler).run_workflow(
            "benchmark-aware-coding",
            "Explain why MEI-QX selects one specialist model at a time.",
        )
        detail = scheduler.store.pipeline_detail(result["run_id"])
        if result["status"] != "completed" or len(detail["steps"]) != 1:
            raise SystemExit("Benchmark-aware workflow did not complete")
        step = detail["steps"][0]
        selection = (step.get("metrics") or {}).get("model_selection", {})
        if step["model"] not in {"tinyllama-coder-a", "tinyllama-coder-b"}:
            raise SystemExit("Workflow selected an unexpected model ID")
        if selection.get("benchmark_used") is not True:
            raise SystemExit("Workflow did not use persisted benchmark evidence")
        if selection.get("benchmark_comparison", {}).get("status") != "calibrated_comparison":
            raise SystemExit("Workflow did not produce a calibrated comparison")

        print(json.dumps({
            "benchmark_models": report["models"],
            "persisted_history_count": len(history),
            "selected_model": step["model"],
            "selection": selection,
        }, indent=2))
        print("REAL LLAMA.CPP BENCHMARK-CALIBRATED ROUTING TEST PASSED")
    finally:
        scheduler.close()
