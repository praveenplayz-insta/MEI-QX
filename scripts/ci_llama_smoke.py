"""Real llama.cpp end-to-end smoke test for GitHub Actions."""
import json
import os
import tempfile
from pathlib import Path
from meiqx.benchmark import run_benchmark
from meiqx.scheduler import Scheduler

model_path = os.environ["MEIQX_GGUF_PATH"]
llama_server = os.environ["MEIQX_LLAMA_SERVER"]
with tempfile.TemporaryDirectory() as temp:
    config = {
        "database": str(Path(temp) / "tasks.sqlite3"),
        "lock_file": str(Path(temp) / "scheduler.lock"),
        "min_free_mb": 1200,
        "timeout_seconds": 900,
        "models": {
            "tinyllama-ci": {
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
                "timeout_seconds": 900
            }
        }
    }
    scheduler = Scheduler(config)
    try:
        task_id = scheduler.submit(
            "tinyllama-ci",
            "Reply with exactly the words: MEI-QX integration works.",
            context_tokens=1024
        )
        processed = scheduler.run(max_tasks=1)
        row = scheduler.store.db.execute(
            "SELECT status,result,error,metrics FROM tasks WHERE id=?", (task_id,)
        ).fetchone()
        metrics = json.loads(row[3]) if row[3] else None
        print(json.dumps({
            "processed": processed,
            "status": row[0],
            "result": json.loads(row[1]) if row[1] else None,
            "error": row[2],
            "metrics": metrics,
        }, indent=2))
        if processed != 1 or row[0] != "completed":
            raise SystemExit(f"MEI-QX task did not complete: {row[2]}")
        result = json.loads(row[1])
        if not result.get("text", "").strip():
            raise SystemExit("Model returned an empty response")
        if not metrics or metrics.get("memory_samples", 0) < 1:
            raise SystemExit("Runtime memory telemetry was not recorded")
        if Path("/proc/self/status").exists() and metrics.get("process_tree_peak_rss_mb") is None:
            raise SystemExit("Linux process-tree RSS telemetry was not captured")
        benchmark_report = run_benchmark(
            scheduler,
            ["tinyllama-ci"],
            suite={
                "name": "TinyLlama CI benchmark smoke",
                "version": 1,
                "cases": [{
                    "id": "exact-token",
                    "category": "instruction-following",
                    "input": "Reply with exactly this token: MEIQX_BENCH_OK",
                    "checks": {"contains_all": ["MEIQX_BENCH_OK"]},
                }],
            },
            report_path=Path(temp) / "benchmark-report.json",
        )
        if len(benchmark_report["results"]) != 1:
            raise SystemExit("Benchmark did not record exactly one result")
        benchmark_result = benchmark_report["results"][0]
        if benchmark_result["status"] != "completed":
            raise SystemExit(
                f"Real-model benchmark failed: {benchmark_result.get('error')}"
            )
        if not benchmark_result.get("metrics", {}).get("memory_samples", 0):
            raise SystemExit("Benchmark did not preserve runtime telemetry")
        print(json.dumps({
            "benchmark_model_summary": benchmark_report["models"][0],
            "benchmark_result": benchmark_result,
        }, indent=2))
        print("REAL LLAMA.CPP BENCHMARK TEST PASSED")
        print("REAL LLAMA.CPP END-TO-END TEST PASSED")
    finally:
        scheduler.close()

# End-to-end smoke test is executed by .github/workflows/llama-smoke.yml.
