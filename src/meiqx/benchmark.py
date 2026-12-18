"""Sequential specialist benchmarking with persisted task telemetry and scored checks."""

import hashlib
import json
import math
import platform
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .adaptive import model_profile_fingerprint
from .calibration import benchmark_compatibility, benchmark_environment
from .context import resolve_context_tokens
from .locking import scheduler_lock
from .memory import available_memory_mb


DEFAULT_SUITE = {
    "name": "MEI-QX quick smoke",
    "version": 1,
    "description": (
        "A small instruction-following smoke suite. It is not a general model "
        "quality or intelligence ranking."
    ),
    "cases": [
        {
            "id": "exact-token",
            "category": "instruction-following",
            "input": {
                "messages": [
                    {
                        "role": "system",
                        "content": "Follow the instruction exactly. Output only the requested token.",
                    },
                    {
                        "role": "user",
                        "content": "Write exactly this token: MEIQX_BENCH_OK",
                    },
                ],
                "temperature": 0,
                "max_tokens": 32,
            },
            "checks": {"contains_all": ["MEIQX_BENCH_OK"]},
        },
        {
            "id": "basic-arithmetic",
            "category": "basic-reasoning",
            "input": {
                "messages": [
                    {
                        "role": "system",
                        "content": "Answer the question directly and briefly.",
                    },
                    {
                        "role": "user",
                        "content": "What is 19 + 23? Include the answer 42.",
                    },
                ],
                "temperature": 0,
                "max_tokens": 64,
            },
            "checks": {"contains_all": ["42"]},
        },
        {
            "id": "simple-explanation",
            "category": "explanation",
            "input": {
                "messages": [
                    {
                        "role": "system",
                        "content": "Answer in one clear sentence.",
                    },
                    {
                        "role": "user",
                        "content": "Why should a low-memory phone run only one large AI model at a time?",
                    },
                ],
                "temperature": 0,
                "max_tokens": 96,
            },
            "checks": {
                "contains_any": ["memory", "RAM"],
                "min_chars": 20,
            },
        },
    ],
}


def _json_bytes(value):
    return json.dumps(
        value, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode("utf-8")


def validate_suite(suite):
    """Validate an untrusted JSON benchmark suite without executing its contents."""
    if not isinstance(suite, dict):
        raise ValueError("Benchmark suite must be a JSON object")
    try:
        if len(_json_bytes(suite)) > 5_000_000:
            raise ValueError("Benchmark suite exceeds 5 MB")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Benchmark suite is not valid JSON data: {exc}") from exc
    version = suite.get("version", 1)
    if not isinstance(version, int) or isinstance(version, bool) or version <= 0:
        raise ValueError("Benchmark suite version must be a positive integer")
    name = suite.get("name")
    description = suite.get("description", "")
    cases = suite.get("cases")
    if not isinstance(description, str):
        raise ValueError("Benchmark suite description must be a string")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Benchmark suite name must be a non-empty string")
    if not isinstance(cases, list) or not cases:
        raise ValueError("Benchmark suite must contain a non-empty cases array")
    if len(cases) > 100:
        raise ValueError("Benchmark suite cannot contain more than 100 cases")

    seen = set()
    validated = []
    for index, case in enumerate(cases):
        if not isinstance(case, dict):
            raise ValueError(f"Benchmark case {index + 1} must be an object")
        case_id = case.get("id")
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError(f"Benchmark case {index + 1} needs a non-empty id")
        if case_id in seen:
            raise ValueError(f"Duplicate benchmark case id: {case_id}")
        seen.add(case_id)
        if "input" not in case:
            raise ValueError(f"Benchmark case {case_id} is missing input")
        try:
            if len(_json_bytes(case["input"])) > 1_000_000:
                raise ValueError(f"Benchmark case {case_id} input exceeds 1 MB")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Benchmark case {case_id} input is not valid JSON data: {exc}") from exc

        context = case.get("context_tokens")
        if context is not None and (
            not isinstance(context, int)
            or isinstance(context, bool)
            or context <= 0
        ):
            raise ValueError(
                f"Benchmark case {case_id} context_tokens must be a positive integer"
            )

        checks = case.get("checks", {})
        if not isinstance(checks, dict):
            raise ValueError(f"Benchmark case {case_id} checks must be an object")
        unknown_checks = set(checks) - {
            "contains_all", "contains_any", "min_chars", "max_chars", "case_sensitive"
        }
        if unknown_checks:
            raise ValueError(
                f"Benchmark case {case_id} has unsupported checks: {sorted(unknown_checks)}"
            )
        for key in ("contains_all", "contains_any"):
            phrases = checks.get(key, [])
            if (
                not isinstance(phrases, list)
                or not all(isinstance(item, str) and item for item in phrases)
            ):
                raise ValueError(
                    f"Benchmark case {case_id} checks.{key} must be an array of non-empty strings"
                )
        for key in ("min_chars", "max_chars"):
            value = checks.get(key)
            if key in checks and (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value < 0
            ):
                raise ValueError(
                    f"Benchmark case {case_id} checks.{key} must be a non-negative integer"
                )
        if (
            checks.get("min_chars") is not None
            and checks.get("max_chars") is not None
            and checks["min_chars"] > checks["max_chars"]
        ):
            raise ValueError(
                f"Benchmark case {case_id} min_chars cannot exceed max_chars"
            )
        case_sensitive = checks.get("case_sensitive", False)
        if not isinstance(case_sensitive, bool):
            raise ValueError(
                f"Benchmark case {case_id} checks.case_sensitive must be a boolean"
            )

        weight = case.get("weight", 1.0)
        if (
            not isinstance(weight, (int, float))
            or isinstance(weight, bool)
            or not math.isfinite(weight)
            or weight <= 0
        ):
            raise ValueError(f"Benchmark case {case_id} weight must be positive")
        category = case.get("category", "general")
        if not isinstance(category, str) or not category.strip():
            raise ValueError(f"Benchmark case {case_id} category must be a non-empty string")

        validated.append({
            "id": case_id,
            "category": category,
            "input": case["input"],
            "context_tokens": context,
            "checks": checks,
            "weight": float(weight),
        })

    suite_hash = hashlib.sha256(_json_bytes(suite)).hexdigest()
    return {
        "name": name.strip(),
        "version": version,
        "description": description,
        "cases": validated,
        "sha256": suite_hash,
    }


def load_suite(path=None):
    """Load a JSON suite from disk, or use the built-in quick smoke suite."""
    if path is None:
        source = DEFAULT_SUITE
    else:
        try:
            source = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
        except OSError as exc:
            raise ValueError(f"Cannot read benchmark suite {path}: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise ValueError(f"Benchmark suite {path} is not valid JSON: {exc}") from exc
    return validate_suite(source)


def _output_text(output):
    if isinstance(output, str):
        return output
    if isinstance(output, dict):
        for key in ("text", "content", "response"):
            if isinstance(output.get(key), str):
                return output[key]
    return json.dumps(output, ensure_ascii=False, sort_keys=True)


def _evaluate(text, checks):
    """Return an explicit rubric score; empty checks are reported as unscored."""
    case_sensitive = checks.get("case_sensitive", False)
    candidate = text if case_sensitive else text.casefold()
    results = []

    for phrase in checks.get("contains_all", []):
        needle = phrase if case_sensitive else phrase.casefold()
        results.append({
            "check": "contains",
            "value": phrase,
            "passed": needle in candidate,
        })

    alternatives = checks.get("contains_any", [])
    if alternatives:
        normalized = alternatives if case_sensitive else [x.casefold() for x in alternatives]
        results.append({
            "check": "contains_any",
            "value": alternatives,
            "passed": any(item in candidate for item in normalized),
        })

    if "min_chars" in checks:
        results.append({
            "check": "min_chars",
            "value": checks["min_chars"],
            "actual": len(text),
            "passed": len(text) >= checks["min_chars"],
        })
    if "max_chars" in checks:
        results.append({
            "check": "max_chars",
            "value": checks["max_chars"],
            "actual": len(text),
            "passed": len(text) <= checks["max_chars"],
        })

    if not results:
        return {
            "scored": False,
            "score": None,
            "passed": None,
            "checks": [],
        }

    passed_count = sum(1 for item in results if item["passed"])
    return {
        "scored": True,
        "score": passed_count / len(results),
        "passed": passed_count == len(results),
        "checks": results,
    }


def _token_count(usage, name):
    if not isinstance(usage, dict):
        return None
    value = usage.get(name)
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        return None
    return value


def _metric_max(samples, key):
    values = [
        item["metrics"].get(key)
        for item in samples
        if isinstance(item.get("metrics"), dict)
        and isinstance(item["metrics"].get(key), (int, float))
        and not isinstance(item["metrics"].get(key), bool)
    ]
    return max(values) if values else None


def _metric_min(samples, key):
    values = [
        item["metrics"].get(key)
        for item in samples
        if isinstance(item.get("metrics"), dict)
        and isinstance(item["metrics"].get(key), (int, float))
        and not isinstance(item["metrics"].get(key), bool)
    ]
    return min(values) if values else None


def _summarize_model(samples):
    completed = [item for item in samples if item["status"] == "completed"]
    scored = [item for item in completed if item["evaluation"]["scored"]]
    weighted_total = sum(item["weight"] for item in scored)
    weighted_score = (
        sum(item["evaluation"]["score"] * item["weight"] for item in scored)
        / weighted_total
        if weighted_total
        else None
    )
    token_rates = [
        item["end_to_end_completion_tokens_per_second"]
        for item in completed
        if item["end_to_end_completion_tokens_per_second"] is not None
    ]
    durations = [
        item["duration_seconds"]
        for item in completed
        if item["duration_seconds"] is not None
    ]
    successful_scored = [item for item in scored if item["evaluation"]["passed"]]
    return {
        "model": samples[0]["model"] if samples else None,
        "total_cases": len(samples),
        "completed_cases": len(completed),
        "failed_cases": len(samples) - len(completed),
        "scored_cases": len(scored),
        "unscored_cases": len(completed) - len(scored),
        "rubric_score_percent": (
            round(weighted_score * 100, 2) if weighted_score is not None else None
        ),
        "rubric_pass_rate_percent": (
            round(len(successful_scored) / len(scored) * 100, 2) if scored else None
        ),
        "average_duration_seconds": (
            round(sum(durations) / len(durations), 3) if durations else None
        ),
        "average_end_to_end_completion_tokens_per_second": (
            round(sum(token_rates) / len(token_rates), 3) if token_rates else None
        ),
        "peak_process_tree_rss_mb": _metric_max(samples, "process_tree_peak_rss_mb"),
        "lowest_available_memory_mb": _metric_min(
            samples, "minimum_available_memory_mb"
        ),
    }


def run_benchmark(
    scheduler,
    model_ids,
    suite=None,
    iterations=1,
    report_path=None,
):
    """Run each model and case sequentially under the global scheduler lock.

    Timings include worker/model start-up, inference, and worker shutdown.
    This makes them user-visible per-task latency measurements, not pure
    tokens-per-second kernel benchmarks.
    """
    validated = validate_suite(suite if suite is not None else DEFAULT_SUITE)
    if (
        not isinstance(iterations, int)
        or isinstance(iterations, bool)
        or not 1 <= iterations <= 20
    ):
        raise ValueError("iterations must be between 1 and 20")
    if (
        not isinstance(model_ids, list)
        or not model_ids
        or not all(isinstance(item, str) and item for item in model_ids)
    ):
        raise ValueError("model_ids must be a non-empty list of model IDs")
    if len(set(model_ids)) != len(model_ids):
        raise ValueError("model_ids cannot contain duplicates")
    if len(model_ids) * len(validated["cases"]) * iterations > 500:
        raise ValueError(
            "A benchmark run is limited to 500 total samples; reduce models, cases, or iterations"
        )
    for model_id in model_ids:
        if model_id not in scheduler.models:
            raise ValueError(f"Unknown model id: {model_id}")
        if not isinstance(scheduler.models[model_id], dict):
            raise ValueError(f"Model profile must be an object: {model_id}")

    run_id = str(uuid.uuid4())
    started_at = datetime.now(timezone.utc).isoformat()
    started_clock = time.monotonic()
    available_at_start = available_memory_mb()
    all_results = []
    sequence = 0

    with scheduler_lock(
        scheduler.lock_path, timeout=scheduler.lock_timeout_seconds
    ):
        # A benchmark is an exclusive measurement session. No queued task or
        # workflow from another MEI-QX process can interleave between samples.
        for model_id in model_ids:
            for iteration in range(1, iterations + 1):
                for case in validated["cases"]:
                    sequence += 1
                    task_id = f"benchmark-{run_id}-{sequence:04d}"
                    saved_payload = {
                        "_meiqx_context_tokens": case["context_tokens"],
                        "_meiqx_user_payload": case["input"],
                    }
                    scheduler.store.enqueue(task_id, model_id, saved_payload)
                    scheduler.store.set_status(task_id, "running")
                    task = {
                        "id": task_id,
                        "model": model_id,
                        "payload": saved_payload,
                    }
                    try:
                        profile_context = resolve_context_tokens(
                            scheduler.models[model_id], case["context_tokens"]
                        )
                    except (TypeError, ValueError):
                        profile_context = None
                    sample = {
                        "task_id": task_id,
                        "model": model_id,
                        "case_id": case["id"],
                        "category": case["category"],
                        "iteration": iteration,
                        "weight": case["weight"],
                        "status": "failed",
                        "error": None,
                        "duration_seconds": None,
                        "prompt_tokens": None,
                        "completion_tokens": None,
                        "end_to_end_completion_tokens_per_second": None,
                        "metrics": None,
                        "evaluation": {
                            "scored": False,
                            "score": None,
                            "passed": None,
                            "checks": [],
                        },
                        "response_excerpt": None,
                        "response_truncated": False,
                    }
                    try:
                        output = scheduler._execute(task)
                        metrics = scheduler.last_execution_metrics
                        response_text = _output_text(output)
                        usage = output.get("usage", {}) if isinstance(output, dict) else {}
                        completion_tokens = _token_count(usage, "completion_tokens")
                        prompt_tokens = _token_count(usage, "prompt_tokens")
                        duration = (
                            metrics.get("duration_seconds")
                            if isinstance(metrics, dict)
                            else None
                        )
                        token_rate = (
                            completion_tokens / duration
                            if completion_tokens is not None
                            and isinstance(duration, (int, float))
                            and duration > 0
                            else None
                        )
                        evaluation = _evaluate(response_text, case["checks"])
                        sample.update({
                            "status": "completed",
                            "duration_seconds": duration,
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "end_to_end_completion_tokens_per_second": (
                                round(token_rate, 3) if token_rate is not None else None
                            ),
                            "requested_context_tokens": case["context_tokens"],
                            "selected_context_tokens": (
                                metrics.get(
                                    "selected_context_tokens",
                                    metrics.get("context_tokens", profile_context),
                                )
                                if isinstance(metrics, dict)
                                else profile_context
                            ),
                            "metrics": metrics,
                            "evaluation": evaluation,
                            "response_excerpt": response_text[:4000],
                            "response_truncated": len(response_text) > 4000,
                        })
                        scheduler.store.set_status(
                            task_id,
                            "completed",
                            result=output,
                            metrics=metrics,
                        )
                    except Exception as exc:
                        metrics = scheduler.last_execution_metrics
                        sample["error"] = f"{type(exc).__name__}: {exc}"
                        sample["metrics"] = metrics
                        sample["requested_context_tokens"] = case["context_tokens"]
                        sample["selected_context_tokens"] = (
                            metrics.get(
                                "selected_context_tokens",
                                metrics.get("context_tokens", profile_context),
                            )
                            if isinstance(metrics, dict)
                            else profile_context
                        )
                        sample["duration_seconds"] = (
                            metrics.get("duration_seconds")
                            if isinstance(metrics, dict)
                            else None
                        )
                        scheduler.store.set_status(
                            task_id,
                            "failed",
                            error=sample["error"],
                            metrics=metrics,
                        )
                    all_results.append(sample)

    model_summaries = [
        _summarize_model([item for item in all_results if item["model"] == model_id])
        for model_id in model_ids
    ]
    hardware_profile = scheduler.config.get("hardware_profile")
    environment = benchmark_environment(hardware_profile)
    detailed_summaries = []
    for summary in model_summaries:
        model_id = summary["model"]
        spec = scheduler.models[model_id]
        model_samples = [item for item in all_results if item["model"] == model_id]
        selected_contexts = {
            item.get("selected_context_tokens")
            for item in model_samples
            if isinstance(item.get("selected_context_tokens"), int)
            and not isinstance(item.get("selected_context_tokens"), bool)
        }
        has_missing_context = any(
            item.get("selected_context_tokens") is None for item in model_samples
        )
        context_is_comparable = (
            len(selected_contexts) == 1
            and not has_missing_context
            and summary["failed_cases"] == 0
        )
        actual_context = next(iter(selected_contexts)) if context_is_comparable else None
        compatibility = (
            benchmark_compatibility(
                spec, validated["sha256"], environment["fingerprint"], actual_context,
                hardware_profile=hardware_profile,
            )
            if actual_context is not None
            else None
        )
        detailed_summaries.append({
            **summary,
            "backend": spec.get("backend", "custom"),
            "roles": spec.get("roles", []),
            "quantization": spec.get("quantization"),
            "gpu_layers": spec.get("gpu_layers"),
            "threads": spec.get("threads"),
            "default_context_tokens": spec.get("default_context_tokens"),
            "actual_context_tokens": actual_context,
            "model_profile_fingerprint": model_profile_fingerprint(model_id, spec),
            "benchmark_compatibility": compatibility,
            "calibration_note": (
                "Comparable calibration metadata recorded."
                if compatibility is not None
                else "Not eligible for cross-model calibration: quantization must be explicit, "
                     "and all samples must use one context with no failures."
            ),
        })
    report = {
        "schema_version": 1,
        "run_id": run_id,
        "started_at": started_at,
        "duration_seconds": round(time.monotonic() - started_clock, 3),
        "suite": {
            "name": validated["name"],
            "version": validated["version"],
            "description": validated["description"],
            "sha256": validated["sha256"],
            "case_count": len(validated["cases"]),
            "iterations": iterations,
        },
        "environment": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "available_memory_mb_at_start": available_at_start,
            "benchmark_identity": environment["identity"],
            "benchmark_fingerprint": environment["fingerprint"],
        },
        "execution_policy": {
            "models_run_sequentially": True,
            "cases_run_sequentially": True,
            "scheduler_lock_held_for_entire_run": True,
            "timing_includes_worker_startup_and_shutdown": True,
        },
        "interpretation": (
            "Rubric scores measure only the checks supplied by this suite. "
            "They are not a general intelligence, reasoning, or model-quality ranking. "
            "Compare models only with the same suite, prompts, context, backend, and hardware."
        ),
        "models": detailed_summaries,
        "results": all_results,
    }

    destination = (
        Path(report_path).expanduser()
        if report_path
        else Path("reports") / "benchmarks" / f"{run_id}.json"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    report["report_path"] = str(destination)
    destination.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    scheduler.store.save_benchmark_model_results(
        run_id,
        {"sha256": validated["sha256"], "name": validated["name"]},
        environment["fingerprint"],
        detailed_summaries,
    )
    return report
