"""Context-window validation and conservative memory budgeting."""

def resolve_context_tokens(model_spec, requested=None):
    default=int(model_spec.get("default_context_tokens",2048))
    maximum=int(model_spec.get("max_context_tokens",default))
    minimum=int(model_spec.get("min_context_tokens",1))
    tokens=default if requested is None else requested
    if minimum<=0 or default<=0 or maximum<minimum:
        raise ValueError("Invalid model context configuration")
    if not isinstance(tokens,int) or isinstance(tokens,bool) or tokens<minimum or tokens>maximum:
        raise ValueError(f"context_tokens must be between {minimum} and {maximum} for this model")
    return tokens

def context_memory_requirement(model_spec, context_tokens, fallback_min_free_mb=700):
    """Return estimated free RAM required; KV rate is configured per 1,000 tokens."""
    keys=("model_weights_mb","runtime_overhead_mb","kv_cache_mb_per_1k_tokens")
    if not all(k in model_spec for k in keys):
        return int(model_spec.get("min_free_mb",fallback_min_free_mb))
    weights=int(model_spec["model_weights_mb"])
    runtime=int(model_spec["runtime_overhead_mb"])
    kv_rate=float(model_spec["kv_cache_mb_per_1k_tokens"])
    reserve=int(model_spec.get("memory_reserve_mb",512))
    if min(weights,runtime,reserve)<0 or kv_rate<0:
        raise ValueError("Memory budget values cannot be negative")
    kv=int((context_tokens/1000.0)*kv_rate + 0.999)
    return weights+runtime+kv+reserve
