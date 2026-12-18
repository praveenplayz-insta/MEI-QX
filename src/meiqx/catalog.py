"""Role- and memory-aware model inventory and recommendation helpers.

Recommendations are resource/role eligibility hints, not model-quality rankings.
"""

from .context import context_memory_requirement, resolve_context_tokens


_MEMORY_FIELDS = (
    "model_weights_mb",
    "runtime_overhead_mb",
    "kv_cache_mb_per_1k_tokens",
)


def _validate_memory_override(value):
    if value is not None and (
        not isinstance(value, int) or isinstance(value, bool) or value < 0
    ):
        raise ValueError("available_memory_mb must be a non-negative integer or None")


def _validate_fallback(value):
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError("fallback_min_free_mb must be a non-negative integer")


def _roles(spec):
    value = spec.get("roles", [])
    if not isinstance(value, list) or not all(
        isinstance(item, str) and item.strip() for item in value
    ):
        raise ValueError("roles must be an array of non-empty strings")
    return sorted({item.strip() for item in value}, key=str.casefold)


def _memory_estimate(spec, context_tokens, fallback_min_free_mb):
    complete = all(key in spec for key in _MEMORY_FIELDS)
    required = context_memory_requirement(
        spec, context_tokens, fallback_min_free_mb
    )
    return required, complete


def model_catalog(models):
    """Return a stable, JSON-serializable inventory of configured model profiles."""
    if not isinstance(models, dict):
        raise ValueError("models must be an object keyed by model ID")

    entries = []
    for model_id, spec in sorted(models.items()):
        item = {"id": model_id, "valid": False}
        if not isinstance(spec, dict):
            item["error"] = "profile must be an object"
            entries.append(item)
            continue

        item.update({
            "backend": spec.get("backend", "custom"),
            "roles": spec.get("roles", []),
            "architecture": spec.get("architecture"),
            "quantization": spec.get("quantization"),
            "model_path": spec.get("model_path"),
            "model_weights_mb": spec.get("model_weights_mb"),
        })
        try:
            item["roles"] = _roles(spec)
            item["min_context_tokens"] = spec.get("min_context_tokens", 1)
            item["default_context_tokens"] = resolve_context_tokens(spec)
            item["max_context_tokens"] = spec.get(
                "max_context_tokens", item["default_context_tokens"]
            )
            item["valid"] = True
        except (TypeError, ValueError) as exc:
            item["error"] = str(exc)
        entries.append(item)
    return entries


def recommend_models(
    models,
    role,
    available_memory_mb=None,
    context_tokens=None,
    fallback_min_free_mb=700,
    limit=None,
    include_ineligible=True,
):
    """Rank configured profiles by role match and conservative memory eligibility.

    This never launches a worker and never claims a model is more intelligent.
    An entry is "eligible" only when its role matches, its context is valid,
    all memory-estimate fields are configured, and available RAM is known and
    sufficient for the estimated requirement.
    """
    if not isinstance(models, dict):
        raise ValueError("models must be an object keyed by model ID")
    if not isinstance(role, str) or not role.strip():
        raise ValueError("role must be a non-empty string")
    _validate_memory_override(available_memory_mb)
    _validate_fallback(fallback_min_free_mb)
    if context_tokens is not None and (
        not isinstance(context_tokens, int)
        or isinstance(context_tokens, bool)
        or context_tokens <= 0
    ):
        raise ValueError("context_tokens must be a positive integer or None")
    if limit is not None and (
        not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0
    ):
        raise ValueError("limit must be a positive integer or None")
    if not isinstance(include_ineligible, bool):
        raise ValueError("include_ineligible must be a boolean")

    wanted_role = role.strip().casefold()
    results = []
    for model_id, spec in sorted(models.items()):
        item = {
            "model": model_id,
            "role": role.strip(),
            "roles": [],
            "backend": None,
            "context_tokens": None,
            "estimated_required_mb": None,
            "available_memory_mb": available_memory_mb,
            "memory_estimate_complete": False,
            "fits_available_memory": None,
            "eligible": False,
            "status": "invalid_profile",
            "reasons": [],
        }
        if not isinstance(spec, dict):
            item["reasons"].append("profile must be an object")
            results.append(item)
            continue

        item["backend"] = spec.get("backend", "custom")
        try:
            roles = _roles(spec)
            item["roles"] = roles
            item["role_match"] = wanted_role in {r.casefold() for r in roles}
            selected_context = resolve_context_tokens(spec, context_tokens)
            item["context_tokens"] = selected_context
            required, complete = _memory_estimate(
                spec, selected_context, fallback_min_free_mb
            )
            item["estimated_required_mb"] = required
            item["memory_estimate_complete"] = complete
            if not item["role_match"]:
                item["status"] = "role_mismatch"
                item["reasons"].append(
                    f"configured roles do not include {role.strip()!r}"
                )
            elif not complete:
                item["status"] = "memory_estimate_incomplete"
                item["reasons"].append(
                    "one or more model weight/runtime/KV-cache estimates are missing; "
                    "eligibility cannot be verified"
                )
            elif available_memory_mb is None:
                item["status"] = "memory_unknown"
                item["reasons"].append(
                    "available RAM is unknown; memory fit cannot be verified"
                )
            else:
                fits = available_memory_mb >= required
                item["fits_available_memory"] = fits
                if fits:
                    item["eligible"] = True
                    item["status"] = "eligible"
                    item["reasons"].append(
                        "role matches and configured memory estimate fits available RAM"
                    )
                else:
                    item["status"] = "insufficient_memory"
                    item["reasons"].append(
                        f"estimated requirement is {required} MB; "
                        f"available RAM is {available_memory_mb} MB"
                    )
        except (TypeError, ValueError) as exc:
            item["status"] = "invalid_profile"
            item["reasons"].append(str(exc))
        results.append(item)

    status_order = {
        "eligible": 0,
        "insufficient_memory": 1,
        "memory_unknown": 2,
        "memory_estimate_incomplete": 3,
        "role_mismatch": 4,
        "invalid_profile": 5,
    }
    results.sort(key=lambda item: (
        status_order.get(item["status"], 99),
        item.get("estimated_required_mb")
        if isinstance(item.get("estimated_required_mb"), int)
        else float("inf"),
        str(item["model"]).casefold(),
    ))
    if not include_ineligible:
        results = [item for item in results if item["eligible"]]
    if limit is not None:
        results = results[:limit]

    return {
        "requested_role": role.strip(),
        "available_memory_mb": available_memory_mb,
        "requested_context_tokens": context_tokens,
        "candidate_count": len(results),
        "eligible_count": sum(1 for item in results if item["eligible"]),
        "models": results,
        "basis": (
            "Role match and configured memory/context estimates only. "
            "This is not an intelligence, quality, or speed ranking. "
            "Run comparable benchmarks on the target device before choosing "
            "a preferred specialist."
        ),
    }
