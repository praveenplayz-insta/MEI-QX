"""Comparable benchmark fingerprints and conservative calibration ranking."""

import hashlib
import json
import math
import os
import platform

from .adaptive import model_profile_fingerprint
from .context import resolve_context_tokens


_RUNTIME_KEYS = ("backend", "quantization", "gpu_layers", "threads", "backend_version")


def _digest(value):
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def benchmark_environment(hardware_profile=None):
    """Return a stable description of the execution environment, not free RAM.

    hardware_profile is a user-supplied accelerator/device identifier, needed
    when the backend uses a GPU that platform/CPU metadata cannot identify.
    """
    if hardware_profile is not None and (
        not isinstance(hardware_profile, str) or not hardware_profile.strip()
    ):
        raise ValueError("hardware_profile must be a non-empty string or None")
    identity = {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "hardware_profile": hardware_profile.strip() if hardware_profile else None,
    }
    return {
        "identity": identity,
        "fingerprint": _digest(identity),
    }


def benchmark_compatibility(
    model_spec, suite_sha256, environment_fingerprint, context_tokens,
    hardware_profile=None,
):
    """Build an exact comparison key; unknown quantization is not comparable."""
    if not isinstance(model_spec, dict):
        return None
    quantization = model_spec.get("quantization")
    if not isinstance(quantization, str) or not quantization.strip():
        return None
    if not isinstance(suite_sha256, str) or len(suite_sha256) != 64:
        return None
    if not isinstance(environment_fingerprint, str) or not environment_fingerprint:
        return None
    if not isinstance(context_tokens, int) or isinstance(context_tokens, bool) or context_tokens <= 0:
        return None

    runtime = {}
    for key in _RUNTIME_KEYS:
        value = model_spec.get(key)
        if isinstance(value, (str, int, float, bool)) or value is None:
            runtime[key] = value
        else:
            return None
    if not runtime.get("backend"):
        runtime["backend"] = "custom"
    backend_name = str(runtime["backend"]).casefold()
    gpu_layers = model_spec.get("gpu_layers", 0)
    uses_gpu = (
        (isinstance(gpu_layers, int) and not isinstance(gpu_layers, bool) and gpu_layers > 0)
        or backend_name in {"vllm", "mlx", "cuda", "rocm", "metal"}
    )
    if uses_gpu and (
        not isinstance(hardware_profile, str) or not hardware_profile.strip()
    ):
        return None

    identity = {
        "schema_version": 1,
        "suite_sha256": suite_sha256,
        "environment_fingerprint": environment_fingerprint,
        "context_tokens": context_tokens,
        "runtime": runtime,
    }
    return {
        **identity,
        "fingerprint": _digest(identity),
    }


def _valid_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _aggregate_records(records, minimum_scored_samples):
    valid = []
    for record in records:
        summary = record.get("summary")
        if not isinstance(summary, dict):
            continue
        scored = summary.get("scored_cases")
        failed = summary.get("failed_cases")
        score = summary.get("rubric_score_percent")
        if (
            not isinstance(scored, int) or isinstance(scored, bool) or scored <= 0
            or not isinstance(failed, int) or isinstance(failed, bool) or failed != 0
            or not _valid_number(score)
        ):
            continue
        valid.append(record)

    scored_total = sum(item["summary"]["scored_cases"] for item in valid)
    run_count = len(valid)
    if scored_total < minimum_scored_samples:
        return {
            "status": "insufficient_samples",
            "scored_samples": scored_total,
            "run_count": run_count,
            "minimum_scored_samples": minimum_scored_samples,
        }

    score = sum(
        item["summary"]["rubric_score_percent"] * item["summary"]["scored_cases"]
        for item in valid
    ) / scored_total

    pass_items = [
        item for item in valid
        if _valid_number(item["summary"].get("rubric_pass_rate_percent"))
    ]
    pass_weight = sum(item["summary"]["scored_cases"] for item in pass_items)
    pass_rate = (
        sum(
            item["summary"]["rubric_pass_rate_percent"] * item["summary"]["scored_cases"]
            for item in pass_items
        ) / pass_weight
        if pass_weight else None
    )

    duration_items = [
        item for item in valid
        if _valid_number(item["summary"].get("average_duration_seconds"))
    ]
    duration_weight = sum(item["summary"]["completed_cases"] for item in duration_items)
    average_duration = (
        sum(
            item["summary"]["average_duration_seconds"] * item["summary"]["completed_cases"]
            for item in duration_items
        ) / duration_weight
        if duration_weight else None
    )

    peak_values = [
        item["summary"]["peak_process_tree_rss_mb"]
        for item in valid
        if _valid_number(item["summary"].get("peak_process_tree_rss_mb"))
    ]
    return {
        "status": "calibrated",
        "scored_samples": scored_total,
        "run_count": run_count,
        "minimum_scored_samples": minimum_scored_samples,
        "rubric_score_percent": round(score, 2),
        "rubric_pass_rate_percent": (
            round(pass_rate, 2) if pass_rate is not None else None
        ),
        "average_duration_seconds": (
            round(average_duration, 3) if average_duration is not None else None
        ),
        "peak_process_tree_rss_mb": max(peak_values) if peak_values else None,
        "suite_sha256": valid[0]["suite_sha256"],
        "suite_name": valid[0]["suite_name"],
        "compatibility_fingerprint": valid[0]["compatibility_fingerprint"],
        "latest_run_at": max(item["created"] for item in valid),
    }


def calibrate_candidates(
    candidates,
    model_specs,
    history,
    environment_fingerprint,
    requested_context_tokens=None,
    hardware_profile=None,
    minimum_scored_samples=3,
    history_limit=5,
):
    """Attach same-suite, same-device calibration; never mix incomparable runs."""
    if not isinstance(minimum_scored_samples, int) or isinstance(minimum_scored_samples, bool) or minimum_scored_samples < 1:
        raise ValueError("minimum_scored_samples must be a positive integer")
    if not isinstance(history_limit, int) or isinstance(history_limit, bool) or not 1 <= history_limit <= 100:
        raise ValueError("history_limit must be between 1 and 100")

    candidate_ids = [
        item["model"] for item in candidates if item.get("eligible") is True
    ]
    by_model = {model_id: {} for model_id in candidate_ids}

    for model_id in candidate_ids:
        spec = model_specs.get(model_id)
        if not isinstance(spec, dict):
            continue
        try:
            context = resolve_context_tokens(spec, requested_context_tokens)
        except (TypeError, ValueError):
            continue
        profile_fingerprint = model_profile_fingerprint(model_id, spec)
        for record in history:
            if record.get("model") != model_id:
                continue
            if record.get("model_profile_fingerprint") != profile_fingerprint:
                continue
            if record.get("environment_fingerprint") != environment_fingerprint:
                continue
            if record.get("context_tokens") != context:
                continue
            compatibility = benchmark_compatibility(
                spec,
                record.get("suite_sha256"),
                environment_fingerprint,
                context,
                hardware_profile=hardware_profile,
            )
            if (
                compatibility is None
                or record.get("compatibility_fingerprint") != compatibility["fingerprint"]
            ):
                continue
            by_model[model_id].setdefault(record["suite_sha256"], []).append(record)

    shared_suites = set.intersection(
        *(set(groups) for groups in by_model.values())
    ) if by_model else set()

    selected_suite = None
    if shared_suites:
        def suite_freshness(suite_hash):
            groups = [by_model[mid][suite_hash] for mid in candidate_ids]
            newest_common = min(
                max(item["created"] for item in group) for group in groups
            )
            total_rows = sum(len(group) for group in groups)
            return (newest_common, total_rows, suite_hash)
        selected_suite = max(shared_suites, key=suite_freshness)
    elif len(candidate_ids) == 1 and by_model:
        available = list(by_model[candidate_ids[0]])
        if available:
            selected_suite = max(
                available,
                key=lambda key: max(item["created"] for item in by_model[candidate_ids[0]][key]),
            )

    annotations = {}
    for item in candidates:
        model_id = item["model"]
        if not item.get("eligible"):
            continue
        groups = by_model.get(model_id, {})
        if selected_suite is None or selected_suite not in groups:
            annotations[model_id] = {
                "status": "incomparable_or_unavailable",
                "scored_samples": 0,
                "reason": (
                    "No shared benchmark suite matches this model profile, quantization, "
                    "runtime, context, and current device environment."
                ),
            }
            continue
        records = sorted(
            groups[selected_suite], key=lambda value: value["created"], reverse=True
        )[:history_limit]
        annotations[model_id] = _aggregate_records(
            records, minimum_scored_samples
        )

    calibrated = [
        model_id for model_id in candidate_ids
        if annotations.get(model_id, {}).get("status") == "calibrated"
    ]
    all_calibrated = bool(candidate_ids) and len(calibrated) == len(candidate_ids)
    comparison = {
        "status": (
            "calibrated_comparison"
            if all_calibrated
            else "incomplete_calibration"
        ),
        "suite_sha256": selected_suite,
        "candidate_count": len(candidate_ids),
        "calibrated_candidate_count": len(calibrated),
        "minimum_scored_samples": minimum_scored_samples,
        "history_limit": history_limit,
        "ranking": [],
        "recommended_model": None,
        "ranking_basis": (
            "Weighted rubric score on one identical benchmark suite, execution "
            "environment, quantization, backend settings, and context. This is "
            "suite-specific, not a general intelligence ranking."
        ),
    }
    if all_calibrated:
        ranked = sorted(
            candidate_ids,
            key=lambda model_id: (
                -annotations[model_id]["rubric_score_percent"],
                -(annotations[model_id].get("rubric_pass_rate_percent") or 0),
                annotations[model_id].get("average_duration_seconds")
                if annotations[model_id].get("average_duration_seconds") is not None
                else float("inf"),
                model_id.casefold(),
            ),
        )
        comparison["ranking"] = ranked
        comparison["recommended_model"] = ranked[0]
    else:
        comparison["reason"] = (
            "Benchmark evidence is missing, too small, failed, or not directly "
            "comparable for every memory-eligible candidate. Use resource-only "
            "selection or run the same suite on each candidate."
        )

    for item in candidates:
        if item.get("eligible"):
            item["benchmark_calibration"] = annotations.get(item["model"], {
                "status": "not_evaluated",
            })
            if all_calibrated:
                item["benchmark_rank"] = comparison["ranking"].index(item["model"]) + 1
        else:
            item["benchmark_calibration"] = {"status": "not_eligible"}

    return comparison
