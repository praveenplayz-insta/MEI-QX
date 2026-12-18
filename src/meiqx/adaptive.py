"""Memory-aware, downshift-only context planning from measured worker usage."""

import hashlib
import json
import math
from pathlib import Path

from .context import context_memory_requirement, resolve_context_tokens


_PROFILE_KEYS = (
    "backend",
    "model_path",
    "model_file",
    "model_version",
    "quantization",
    "architecture",
    "model_weights_mb",
    "runtime_overhead_mb",
    "kv_cache_mb_per_1k_tokens",
    "gpu_layers",
    "threads",
)


def model_profile_fingerprint(model_id, model_spec):
    """Hash stable, non-secret model identity and memory-calibration fields."""
    identity = {"model_id": model_id}
    for key in _PROFILE_KEYS:
        value = model_spec.get(key)
        if isinstance(value, (str, int, float, bool)) or value is None:
            identity[key] = value

    model_file = model_spec.get("model_path") or model_spec.get("model_file")
    if isinstance(model_file, str) and model_file:
        try:
            stat = Path(model_file).expanduser().stat()
            if Path(model_file).expanduser().is_file():
                identity["model_file_signature"] = {
                    "size_bytes": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                }
        except OSError:
            # Missing/unmounted files are already represented by their configured path.
            pass

    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _positive_int(name, value):
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"adaptive_context.{name} must be a positive integer")
    return value


def _non_negative_int(name, value):
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"adaptive_context.{name} must be a non-negative integer")
    return value


def _validate_settings(model_spec):
    settings = model_spec.get("adaptive_context", {})
    if not isinstance(settings, dict):
        raise ValueError("adaptive_context must be an object")
    enabled = settings.get("enabled", False)
    adapt_explicit = settings.get("adapt_explicit_requests", False)
    if not isinstance(enabled, bool) or not isinstance(adapt_explicit, bool):
        raise ValueError("adaptive_context enabled flags must be booleans")
    step = _positive_int("step_tokens", settings.get("step_tokens", 256))
    margin = _non_negative_int("memory_margin_mb", settings.get("memory_margin_mb", 384))
    history_limit = _positive_int("history_limit", settings.get("history_limit", 10))
    fraction = settings.get("max_downshift_fraction", 0.5)
    if (
        not isinstance(fraction, (int, float))
        or isinstance(fraction, bool)
        or not math.isfinite(fraction)
        or not 0 <= fraction < 1
    ):
        raise ValueError("adaptive_context.max_downshift_fraction must be in [0, 1)")
    return {
        "enabled": enabled,
        "adapt_explicit_requests": adapt_explicit,
        "step_tokens": step,
        "memory_margin_mb": margin,
        "history_limit": min(history_limit, 100),
        "max_downshift_fraction": float(fraction),
    }


def _measured_peak_for_context(history, context_tokens, kv_rate):
    """Project prior peak RSS to a candidate context using the configured KV slope."""
    projections = []
    for item in history:
        previous_context = item.get("context_tokens")
        peak = item.get("process_tree_peak_rss_mb")
        fingerprint = item.get("model_profile_fingerprint")
        if fingerprint is None:
            continue
        if (
            not isinstance(previous_context, int)
            or isinstance(previous_context, bool)
            or previous_context <= 0
            or not isinstance(peak, (int, float))
            or isinstance(peak, bool)
            or not math.isfinite(peak)
            or peak <= 0
        ):
            continue
        previous_kv = math.ceil(previous_context * kv_rate / 1000.0)
        candidate_kv = math.ceil(context_tokens * kv_rate / 1000.0)
        measured_fixed = max(0, int(math.ceil(peak)) - previous_kv)
        projections.append(measured_fixed + candidate_kv)
    return max(projections) if projections else None


def plan_context_tokens(
    model_id,
    model_spec,
    requested_context_tokens=None,
    available_memory_mb=None,
    fallback_min_free_mb=700,
    history=None,
):
    """Choose the requested context or a safer lower context; never upscale.

    Adaptive sizing is opt-in per model. It only downshifts, obeys model
    minimum/maximum context limits, and combines configured estimates with
    the largest recent measured process-tree peak for this exact profile.
    """
    requested = resolve_context_tokens(model_spec, requested_context_tokens)
    minimum = resolve_context_tokens(
        model_spec, model_spec.get("min_context_tokens", 1)
    )
    fingerprint = model_profile_fingerprint(model_id, model_spec)
    settings = _validate_settings(model_spec)
    base_required = context_memory_requirement(
        model_spec, requested, fallback_min_free_mb
    )

    result = {
        "model": model_id,
        "model_profile_fingerprint": fingerprint,
        "requested_context_tokens": requested,
        "selected_context_tokens": requested,
        "adapted": False,
        "reason": "adaptive_context_disabled",
        "available_memory_mb": available_memory_mb,
        "required_memory_mb": base_required,
        "history_samples_used": 0,
        "measured_peak_estimate_mb": None,
        "memory_margin_mb": settings["memory_margin_mb"],
        "fits_available_memory": (
            None if available_memory_mb is None
            else available_memory_mb >= base_required
        ),
    }

    if not settings["enabled"]:
        return result
    if requested_context_tokens is not None and not settings["adapt_explicit_requests"]:
        result["reason"] = "explicit_context_preserved"
        return result
    if available_memory_mb is None:
        result["reason"] = "available_memory_unknown"
        return result

    required_fields = (
        "model_weights_mb",
        "runtime_overhead_mb",
        "kv_cache_mb_per_1k_tokens",
    )
    if not all(key in model_spec for key in required_fields):
        result["reason"] = "model_memory_estimates_incomplete"
        return result

    kv_rate = model_spec["kv_cache_mb_per_1k_tokens"]
    if (
        not isinstance(kv_rate, (int, float))
        or isinstance(kv_rate, bool)
        or not math.isfinite(kv_rate)
        or kv_rate < 0
    ):
        raise ValueError("kv_cache_mb_per_1k_tokens must be a finite non-negative number")

    usable_history = [
        item for item in (history or [])
        if isinstance(item, dict)
        and item.get("model_profile_fingerprint") == fingerprint
    ][: settings["history_limit"]]
    result["history_samples_used"] = len(usable_history)

    lower_bound = max(
        minimum,
        int(math.ceil(requested * (1.0 - settings["max_downshift_fraction"]))),
    )
    step = settings["step_tokens"]
    candidates = [requested]
    candidate = requested - step
    while candidate > lower_bound:
        candidates.append(candidate)
        candidate -= step
    if candidates[-1] != lower_bound:
        candidates.append(lower_bound)

    for candidate in candidates:
        static_required = context_memory_requirement(
            model_spec, candidate, fallback_min_free_mb
        )
        measured_peak = _measured_peak_for_context(
            usable_history, candidate, float(kv_rate)
        )
        required = static_required
        if measured_peak is not None:
            required = max(
                required,
                measured_peak + settings["memory_margin_mb"],
            )
        if candidate == requested:
            result["measured_peak_estimate_mb"] = measured_peak
        if available_memory_mb >= required:
            result.update({
                "selected_context_tokens": candidate,
                "adapted": candidate != requested,
                "reason": (
                    "memory_fit_at_requested_context"
                    if candidate == requested
                    else "downshifted_to_fit_available_memory"
                ),
                "required_memory_mb": required,
                "measured_peak_estimate_mb": measured_peak,
                "fits_available_memory": True,
            })
            return result

    minimum_required = context_memory_requirement(
        model_spec, lower_bound, fallback_min_free_mb
    )
    minimum_peak = _measured_peak_for_context(
        usable_history, lower_bound, float(kv_rate)
    )
    if minimum_peak is not None:
        minimum_required = max(
            minimum_required,
            minimum_peak + settings["memory_margin_mb"],
        )
    result.update({
        "selected_context_tokens": lower_bound,
        "adapted": lower_bound != requested,
        "reason": "minimum_allowed_context_still_exceeds_memory",
        "required_memory_mb": minimum_required,
        "measured_peak_estimate_mb": minimum_peak,
        "fits_available_memory": False,
    })
    return result
