# MEI-QX

**Modular Expert Intelligence — Sequential eXecution**

Local-first AI orchestration for resource-constrained devices. The scheduler enforces one active specialist worker at a time.

## Phase 1 foundation
- Cross-process OS lock (POSIX flock; Windows byte-range lock).
- SQLite task queue and restart recovery.
- One worker subprocess at a time; shell execution disabled.
- Available-memory guard before worker launch.
- Worker timeout and process cleanup.
- Strict JSON response validation; Python standard library only.

## Context-window budgeting
- Each model declares its own `default_context_tokens` and `max_context_tokens`.
- Each submitted task can request a context size with `--context-tokens`; requests above the model limit are rejected.
- Optional memory estimates use `model_weights_mb`, `runtime_overhead_mb`, `kv_cache_mb_per_1k_tokens`, and `memory_reserve_mb`.
- If those memory-estimate fields are absent, MEI-QX uses the model's `min_free_mb` (or global fallback). This is a conservative preflight configuration, not a runtime guarantee.
- Large contexts are intended for capable cloud/GPU environments. On a 6 GB Android phone, keep context small unless measured memory headroom proves otherwise.
- Context length is limited by the model's actual trained/configured context capacity; increasing a config value cannot extend a model's capability.

Example submission:
```bash
meiqx --config meiqx.json submit --model coder --context-tokens 8192 --input '{"task":"review this function"}'
```

## Quick start
1. Install: python -m pip install -e .
2. Copy meiqx.example.json to meiqx.json.
3. Submit: python -m meiqx.cli --config meiqx.json submit --model demo --input '{"hello":"MEI-QX"}'
4. Run: python -m meiqx.cli --config meiqx.json run
5. Tests: python -m unittest discover -s tests -v

The example worker only echoes input; it is not an AI model. Model commands in the config are trusted code. Never load an untrusted config. The memory check is a pre-launch guard, not a guarantee; runtime monitoring is still required. Interrupted running tasks are requeued, so workers should be idempotent.

## Not yet implemented
llama.cpp integration, model downloads, specialist training, coordinator intelligence, runtime memory monitoring, and verified Android/Termux deployment. These are subsequent phases and must be tested before claiming support.

## Roadmap
1. Scheduler and tests.
2. llama.cpp/GGUF model manager, dynamic context and KV-cache budgeting.
3. Coding, reasoning, research, math, design specialists.
4. Coordinator/router.
5. LoRA/QLoRA training and evaluation on suitable GPUs.
6. Android/Termux + external SSD deployment.

## Worker protocol
Input JSON: `{"task_id":"...","input":{"your":"payload"},"context_tokens":2048}`
Output JSON: `{"ok":true,"output":{"result":"..."} }`
Workers must write diagnostics to stderr, not stdout.
