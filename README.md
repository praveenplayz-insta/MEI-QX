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

## Quick start
1. Install: python -m pip install -e .
2. Copy meiqx.example.json to meiqx.json.
3. Submit: python -m meiqx.cli --config meiqx.json submit --model demo --input '{"hello":"MEI-QX"}'
4. Run: python -m meiqx.cli --config meiqx.json run
5. Tests: python -m unittest discover -s tests -v

The example worker only echoes input; it is not an AI model. Model commands in the config are trusted code. Never load an untrusted config. The memory check is a pre-launch guard, not a guarantee; context/KV cache limits and runtime monitoring are still required. Interrupted running tasks are requeued, so workers should be idempotent.

## Not yet implemented
llama.cpp integration, model downloads, specialist training, coordinator intelligence, and verified Android/Termux deployment. These are subsequent phases and must be tested before claiming support.

## Roadmap
1. Scheduler and tests.
2. llama.cpp/GGUF model manager and context budgeting.
3. Coding, reasoning, research, math, design specialists.
4. Coordinator/router.
5. LoRA/QLoRA training and evaluation on suitable GPUs.
6. Android/Termux + external SSD deployment.

## Worker protocol
Input JSON: {"task_id":"...","input":{"your":"payload"}}
Output JSON: {"ok":true,"output":{"result":"..."}}
Workers must write diagnostics to stderr, not stdout.
