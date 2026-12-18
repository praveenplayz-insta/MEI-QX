"""Context-window validation and conservative memory budgeting."""

import math


def _positive_int(name, value):
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def resolve_context_tokens(model_spec, requested=None):
    minimum = _positive_int("min_context_tokens", model_spec.get("min_context_tokens", 1))
    default = _positive_int("default_context_tokens", model_spec.get("default_context_tokens", 2048))
    maximum = _positive_int("max_context_tokens", model_spec.get("max_context_tokens", default))

    if not minimum <= default <= maximum:
        raise ValueError(
            "Model context configuration must satisfy "
            "min_context_tokens <= default_context_tokens <= max_context_tokens"
        )

    tokens = default if requested is None else requested
    if not isinstance(tokens, int) or isinstance(tokens, bool) or not minimum <= tokens <= maximum:
        raise ValueError(
            f"context_tokens must be between {minimum} and {maximum} for this model"
        )
    return tokens


def context_memory_requirement(model_spec, context_tokens, fallback_min_free_mb=700):
    """Estimate free RAM needed from weights, runtime, KV cache, and reserve.

    Values are model/runtime-specific estimates supplied by the config. They
    are a preflight guard, not a measurement or guarantee of peak RSS.
    """
    _positive_int("context_tokens", context_tokens)
    if (
        not isinstance(fallback_min_free_mb, int)
        or isinstance(fallback_min_free_mb, bool)
        or fallback_min_free_mb < 0
    ):
        raise ValueError("fallback_min_free_mb must be a non-negative integer")

    keys = ("model_weights_mb", "runtime_overhead_mb", "kv_cache_mb_per_1k_tokens")
    if not all(key in model_spec for key in keys):
        fallback = model_spec.get("min_free_mb", fallback_min_free_mb)
        if not isinstance(fallback, int) or isinstance(fallback, bool) or fallback < 0:
            raise ValueError("min_free_mb must be a non-negative integer")
        return fallback

    integer_fields = {
        "model_weights_mb": model_spec["model_weights_mb"],
        "runtime_overhead_mb": model_spec["runtime_overhead_mb"],
        "memory_reserve_mb": model_spec.get("memory_reserve_mb", 512),
    }
    for name, value in integer_fields.items():
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")

    kv_rate = model_spec["kv_cache_mb_per_1k_tokens"]
    if (
        not isinstance(kv_rate, (int, float))
        or isinstance(kv_rate, bool)
        or not math.isfinite(kv_rate)
        or kv_rate < 0
    ):
        raise ValueError("kv_cache_mb_per_1k_tokens must be a finite non-negative number")

    kv_mb = math.ceil((context_tokens / 1000.0) * kv_rate)
    return (
        integer_fields["model_weights_mb"]
        + integer_fields["runtime_overhead_mb"]
        + kv_mb
        + integer_fields["memory_reserve_mb"]
    )
