# MEI-QX

**Modular Expert Intelligence — Sequential eXecution**

A local-first AI orchestration foundation for resource-constrained devices. Its core rule is enforced by the runtime: **only one specialist worker/model may execute at a time across MEI-QX scheduler processes using the same lock file.**

## What is implemented

- SQLite task queue with persistent task results and restart recovery.
- Cross-process OS lock around the complete queue-drain operation.
- Sequential worker subprocess lifecycle; a worker must exit before the next task starts.
- Available-memory preflight before launching a worker; Linux detection respects cgroup v1/v2 limits as well as host MemAvailable.
- Per-model context limits, configurable KV-cache estimates, and opt-in memory-aware context downshifting.
- Role-aware model catalog and read-only memory/context eligibility recommendations; no model is loaded to generate a shortlist.
- Persisted benchmark calibration that compares only matching suites, device/runtime settings, quantization, model profiles, and context windows.
- Worker timeout, process-group cleanup, strict JSON output validation, and runtime process-tree memory telemetry.
- llama.cpp backend that starts one local `llama-server`, performs chat completion, and shuts it down before returning.
- Configured workflow orchestrator with an allow-listed LLM coordinator, ordered specialist stages, output hand-off, and persistent per-stage traces.
- Automated unit tests and a GitHub Actions end-to-end test that builds llama.cpp, downloads TinyLlama 1.1B Q4_K_M, and runs a real inference through the MEI-QX scheduler.

## Sequential execution guarantee

The scheduler takes an OS-level lock before recovering or reading queued tasks. The lock remains held for the entire run. A second scheduler process using the same lock file cannot launch a competing model worker while the first scheduler is active.

Within one run, tasks are executed in queue order, one subprocess at a time. The llama.cpp worker starts one server for its task and stops that server in a `finally` block before the scheduler can move to the next task. This intentionally prioritizes bounded memory over switching speed: unloading/reloading models adds latency.

Use the same absolute `lock_file` path for all MEI-QX processes that share a queue or device. The optional `scheduler_lock_timeout_seconds` config defaults to `0` (fail fast when another scheduler is active); set it to a positive value to wait for the current scheduler to release the lock.

## Runtime memory telemetry

Every worker execution is sampled while it runs. On Linux/Android, MEI-QX reads the worker and visible child processes from `/proc` and records the peak summed VmRSS. It also records the lowest available RAM observed during the task, elapsed time, and sample count. Pipeline stage traces retain the same metrics, so you can compare the coordinator, coder, reviewer, and other specialists separately.

The default sample interval is 0.5 seconds. Set `memory_sample_interval_seconds` in the top-level config to a value from 0.05 to 10 seconds. A shorter interval can catch shorter memory spikes but adds more sampling overhead.

**Measurement limits:** summed VmRSS can double-count shared pages, and a spike between samples can be missed. On platforms without accessible Linux `/proc`, MEI-QX still records available system RAM where possible but marks process-tree RSS unavailable. These measurements are telemetry, not a hard memory limit or Android low-memory-killer guarantee.

View task measurements with:

```bash
meiqx --config meiqx.json status
```

View each workflow stage's measurements with:

```bash
meiqx --config meiqx.coordinator.json pipeline-status --run-id RUN_ID
```

## Context-window and RAM budgeting

Each model profile can define:

- `min_context_tokens`, `default_context_tokens`, and `max_context_tokens`.
- `model_weights_mb`, `runtime_overhead_mb`, `kv_cache_mb_per_1k_tokens`, and `memory_reserve_mb`.

Each task can request a context size with `--context-tokens`; MEI-QX rejects values outside that profile's configured range. A preflight estimate includes model weights, runtime overhead, KV cache, and reserve. If the estimate fields are missing, MEI-QX falls back to `min_free_mb`.

These values must be calibrated for the exact model, quantization, context, backend, and device. On Linux, MEI-QX compares host MemAvailable with the remaining cgroup memory limit and uses the lower value. This helps prevent a container from being treated as if it can use all host RAM. The preflight check is **not** a guarantee of peak memory use; runtime telemetry helps measure actual runs but does not stop the OS from killing a process. Larger context consumes additional KV-cache RAM, and a config value cannot increase a model's trained context capability. On a 6 GB Android phone, start with a small context and measure real peak memory before increasing it.

Example submission:

```bash
meiqx --config meiqx.json submit --model coder --context-tokens 2048 --input '"Write a Python function that sorts a list."'
meiqx --config meiqx.json run
```

## Adaptive context control

Adaptive context is opt-in per model profile. Add an `adaptive_context` object to a model:

```json
{
  "adaptive_context": {
    "enabled": true,
    "adapt_explicit_requests": true,
    "step_tokens": 256,
    "max_downshift_fraction": 0.75,
    "memory_margin_mb": 512,
    "history_limit": 10
  }
}
```

Before launching a worker, MEI-QX checks current available RAM and configured model weights, runtime overhead, KV-cache rate, and reserve. If the requested context does not fit, it tries smaller context windows in configured steps. It never increases the requested/default context, exceeds `max_context_tokens`, or goes below `min_context_tokens`. If even the lowest permitted context does not fit, the normal memory preflight rejects the launch.

After successful executions, MEI-QX stores the selected context and measured process-tree peak RSS. Future plans use the largest recent measured peak for the same model-profile fingerprint and estimate how KV-cache usage changes with context. A changed model path, quantization, backend, or memory estimate produces a different fingerprint and therefore does not reuse old measurements. The additional `memory_margin_mb` is applied to measured peaks.

By default, explicitly requested context sizes are preserved. Set `adapt_explicit_requests` to `true` only when automatic downshifting of explicit task/workflow context values is acceptable. The coordinator example enables this setting so workflow stages can adapt to device headroom.

Preview a plan without starting a worker or model:

```bash
meiqx --config meiqx.coordinator.json context-plan --model coder
meiqx --config meiqx.coordinator.json context-plan --model coder --context-tokens 4096
```

The command reports requested and selected context, current RAM, estimated requirement, history samples, and the reason for any downshift. The first run has no measured history and relies on configured estimates. Measurements remain approximate: process-tree RSS can double-count shared pages and miss short spikes. Adaptive planning is a conservative preflight aid, not a hard memory limit or a guarantee against Android's low-memory killer. MEI-QX does not automatically retry a worker that was killed or crashed; that requires a separately verified, backend-specific recovery signal.

## Sequential specialist benchmarking

MEI-QX includes a small benchmark runner for comparing configured specialist profiles. It takes the same cross-process scheduler lock for the **entire benchmark session**, runs every model and case one at a time, and records each sample in the SQLite task history. A JSON report is written to `reports/benchmarks/` by default.

List configured model IDs first:

```bash
meiqx --config meiqx.coordinator.json models
```

Run the quick smoke suite against one model:

```bash
meiqx --config meiqx.coordinator.json benchmark --model coder
```

Compare several models serially using the same suite:

```bash
meiqx --config meiqx.coordinator.json benchmark --model coder --model reviewer --model researcher --suite benchmarks/quick-smoke.json --iterations 2
```

The order supplied with repeated `--model` options is the execution order. Each case is loaded and unloaded before the next case starts. Increase `--iterations` for repeated samples; it is limited to 20. The runner never starts multiple models in parallel, and other MEI-QX scheduler processes using the same lock wait or fail according to `scheduler_lock_timeout_seconds`.

A custom suite is a JSON file with a `name` and a `cases` array. Each case contains a unique `id`, an `input` payload compatible with its configured worker, and optional fields such as `category`, `context_tokens`, `weight`, and `checks`. Supported checks are `contains_all`, `contains_any`, `min_chars`, and `max_chars`. A case without checks is marked **unscored**, not silently counted as a pass. See `benchmarks/quick-smoke.json` for an editable example.

Reports include completed/failed case counts, explicit rubric scores, end-to-end latency, completion-token throughput when the worker supplies token usage, process-tree peak RSS, minimum available RAM, selected context when the worker reports it, and per-case response excerpts. Full task outputs and telemetry remain in SQLite. End-to-end latency includes worker startup, model loading, inference, and shutdown; it is not a raw GPU/kernel tokens-per-second benchmark.

**Important:** rubric scores measure only the checks in that suite. The built-in suite is a smoke test, not a general intelligence or quality ranking. Fair model comparisons require the same suite, prompt versions, context length, quantization, backend settings, and hardware. Some workers do not report token usage, in which case token throughput is shown as unavailable rather than guessed. A benchmark report is evidence about the tested setup, not proof of phone performance until it is run on the Android device itself.

To save a report at a chosen location:

```bash
meiqx --config meiqx.coordinator.json benchmark --model coder --output reports/coder-baseline.json
```

Each completed benchmark run is also saved in the configured SQLite database. MEI-QX stores the benchmark-suite hash, model-profile fingerprint, device/runtime fingerprint, explicit quantization, actual context, and per-model rubric/latency/memory summary. This lets later routing reuse results even when the JSON report file is moved or removed.

### Benchmark-calibrated recommendations

First run the **same suite** against every candidate model, using the same iteration count and execution settings:

```bash
meiqx --config meiqx.coordinator.json benchmark --model coder --model coder-small --suite benchmarks/quick-smoke.json --iterations 2
```

Then ask MEI-QX to rank coding candidates using only compatible history:

```bash
meiqx --config meiqx.coordinator.json recommend --role coding --benchmark-aware --minimum-benchmark-samples 3
```

A benchmark candidate is comparable only when all candidates share the exact suite hash, current device/environment fingerprint, backend settings, quantization label, and actual context size. The configured model profile must also match the profile used in the benchmark. Unknown quantization is not treated as equivalent. If a GPU backend or GPU layers are used, set a top-level `hardware_profile` in the config to identify the accelerator, for example a stable device/GPU name you verify on that machine. Without it, GPU benchmark records are not used for calibrated comparison.

The default minimum is three **scored samples** per candidate across the most recent five compatible runs. This is a coverage threshold, not a statistical confidence guarantee. Failed runs and incomplete evidence do not qualify. If any memory-eligible candidate is missing compatible calibration, MEI-QX reports the comparison as incomplete rather than mixing benchmark scores from different conditions. It then retains resource-only ordering for `recommend`.

Rubric scores are specific to the supplied suite. They are not a general intelligence ranking. Latency includes worker startup/model load/inference/shutdown, and is used only as a tie-breaker after rubric score and pass rate. Re-run benchmarks after changing a model file, quantization, backend settings, context, or device. Calibration records live in SQLite; use the same database when you want the history to remain available.

## Device-aware model catalog and recommendations

Inspect the configured specialist inventory without launching workers:

```bash
meiqx --config meiqx.coordinator.json catalog
```

Get a shortlist for one kind of work using detected free RAM (including cgroup limits on supported Linux systems):

```bash
meiqx --config meiqx.coordinator.json recommend --role coding
meiqx --config meiqx.coordinator.json recommend --role research --context-tokens 4096
```

For a what-if memory budget, pass an explicit number in MB. This is useful for checking a proposed device budget, but it is not a measurement of total installed RAM:

```bash
meiqx --config meiqx.coordinator.json recommend --role coding --available-memory-mb 2500
meiqx --config meiqx.coordinator.json recommend --role coding --available-memory-mb 2500 --eligible-only
```

A profile is marked **eligible** only when its declared role matches, the chosen context is within its configured limits, all three model weight/runtime/KV-cache estimates are present and valid, and the supplied/detected available RAM meets the estimated requirement. Missing estimates are marked unverified, not treated as a pass. Profiles without the requested role or with insufficient RAM remain visible unless `--eligible-only` is used.

These are resource-eligibility hints, not model-quality rankings. The catalog does not infer real GGUF file sizes, benchmark quality, or actual device performance. Replace illustrative config estimates with measured values, then run the same benchmark suite on the target device to compare actual outcomes. The recommendation command is read-only and never loads a model.

## llama.cpp backend

1. Build/install llama.cpp and make `llama-server` available on PATH (or set `llama_server` to its executable path).
2. Copy `meiqx.llama.example.json` and edit `model_path` to the actual GGUF file.
3. Set context values to limits supported by that model.
4. Calibrate memory estimates for the model and runtime.
5. Submit a prompt and run the scheduler.

The worker binds llama-server to `127.0.0.1` only. Server output is captured to a temporary log so startup failures include useful diagnostics. It is a per-task load/unload implementation; persistent model residency and fast model switching are not implemented yet.

### Verified CI integration

GitHub Actions currently verifies the following on an Ubuntu CPU runner:

1. Build llama.cpp from source.
2. Download a small public TinyLlama GGUF test model.
3. Launch it through the MEI-QX scheduler.
4. Receive and validate a real chat-completion response.
5. Report process peak RSS from `/usr/bin/time -v`.

This confirms the Linux CPU integration path, not Android/Termux compatibility or the phone's actual memory headroom.

## Device diagnostics and queue monitoring

Run a read-only preflight before loading any model:

```bash
meiqx --config meiqx.json doctor
meiqx --config meiqx.json models
```

`doctor` checks the configured worker executable, llama-server binary, GGUF path, context configuration, and estimated memory fit. It does not download or start models. Its memory result uses host MemAvailable and Linux cgroup limits when available.

Inspect queue counts and recent task results:

```bash
meiqx --config meiqx.json status
```

## Coordinator and sequential specialist workflows

MEI-QX supports explicit multi-stage workflows. Each stage can either pin a specific model with `model`, or request a specialist role with `model_role`. Role-based stages choose the lowest estimated-memory candidate that matches the role, supports the requested context, has complete configured memory estimates, and fits the **currently available RAM** at that stage. If MEI-QX cannot verify a candidate, the workflow fails closed instead of guessing.

The orchestrator holds the same OS-level scheduler lock for the entire run, starts one worker for a stage, waits for it to exit, passes its output to the next stage, and only then starts the next worker. It does not run specialists in parallel. The selected model ID and selection evidence are saved in each pipeline step's model/metrics fields.

A configured coordinator model can choose a workflow, but it can select only names in `coordinator.allowed_workflows`. Its response must be strict JSON with `workflow` and `task` fields. If the response is invalid or selects a disallowed workflow, the pipeline fails safely without starting specialist stages. The coordinator is a model-based workflow router, not an unrestricted tool-using agent.

Copy `meiqx.coordinator.example.json` and edit the seven GGUF paths and memory estimates for your actual router and specialist models. The values in that file are illustrative placeholders; they are not measured phone recommendations.

A stage can be pinned to a fixed model:
```json
{"name": "coder", "model": "coder"}
```

Or it can select a model from the current resource-eligible candidates by role:
```json
{"name": "coding-specialist", "model_role": "coding", "context_tokens": 2048}
```

A stage must define exactly one of `model` or `model_role`. Add the role to a model's `roles` array and provide calibrated `model_weights_mb`, `runtime_overhead_mb`, and `kv_cache_mb_per_1k_tokens` values. `memory_reserve_mb` is optional and defaults to 512 MB. Unknown free RAM or incomplete estimates make a candidate unverified. The selection policy is lowest configured estimated memory among eligible candidates; it is not a model intelligence ranking. In a multi-stage run, selection happens again before each stage, after the previous worker has exited.

Dynamic stages support three policies:

- `resource` (default): choose the lowest-memory runnable candidate that passes the RAM/context checks.
- `benchmark`: require a complete, comparable benchmark ranking; fail the workflow if evidence is missing or incomparable.
- `benchmark_or_resource`: use benchmark quality when every eligible candidate is calibrated; otherwise fall back explicitly to resource-only selection.

For example:
```json
{"name": "coding-specialist", "model_role": "coding", "selection_policy": "benchmark_or_resource", "context_tokens": 2048}
```

A successful benchmark-based decision is saved in the pipeline step metrics, including the selected model, suite hash, score, sample count, and selection policy. The RAM/runtime eligibility gate always runs first; a high benchmark score can never make an oversized or unavailable model eligible. The one-model-at-a-time lock and load/unload sequence are unchanged.

Run a fixed workflow:

```bash
meiqx --config meiqx.coordinator.json workflow --name coding-review --input '"Build a Python calculator"'
```

Let the coordinator select an allow-listed workflow:

```bash
meiqx --config meiqx.coordinator.json coordinate --input '"Build a Python calculator"'
```

Inspect recent runs or one full stage trace:

```bash
meiqx --config meiqx.coordinator.json pipeline-status
meiqx --config meiqx.coordinator.json pipeline-status --run-id RUN_ID
```

Pipeline state and every stage's input, output, status, and error are stored in SQLite. A stage output is size-limited to avoid unbounded growth. The workflow currently uses load-per-stage/unload-before-next semantics; this saves RAM at the cost of load latency. Automatic recovery/resumption of an interrupted multi-stage run is not enabled yet; interrupted runs remain visible for diagnosis rather than being silently restarted.

## Quick start

1. Install: `python -m pip install -e .`
2. Copy `meiqx.example.json` to `meiqx.json`.
3. Submit: `python -m meiqx.cli --config meiqx.json submit --model demo --input '{"hello":"MEI-QX"}'`
4. Run: `python -m meiqx.cli --config meiqx.json run`
5. Tests: `python -m unittest discover -s tests -v`

The example worker echoes input; it is not an AI model. Model commands in config are trusted code. Never load an untrusted config. Interrupted running tasks are requeued after scheduler restart, so workers should be idempotent.

## Not yet implemented

- Automatic recovery/resumption of interrupted multi-stage workflows.
- Large domain-specific evaluation suites and stronger statistical confidence estimates for specialist quality comparisons.
- Automatic retry after confirmed recoverable memory failures (not Android low-memory kills).
- Persistent single-model server residency for faster switching (current workers load and unload per stage).
- Model download/cache management, adapter-to-GGUF conversion, and deployment packaging for trained LoRA adapters.
- Verified Android/Termux deployment and on-device benchmarks.

## Roadmap

1. Sequential scheduler, llama.cpp CPU inference, and strict one-worker execution — implemented and real-model CI-tested.
2. Allow-listed coordinator and sequential coding, research, math, and design workflows — implemented and real two-stage CI-tested.
3. Runtime process-tree memory telemetry and SQLite metrics history — implemented; real-model telemetry assertion is in CI.
4. Opt-in measured-memory context downshifting — implemented; safe recoverable-failure retry and persistent model lifecycle are still pending.
5. Sequential specialist benchmark runner, SQLite calibration history, role/context/RAM eligibility, and strict comparable benchmark-based routing — implemented; larger domain-specific suites and stronger statistical confidence estimates remain pending.
6. Optional QLoRA training pipeline implemented; curate a larger licensed dataset and run the first actual specialist fine-tuning job on a CUDA GPU.
7. Android/Termux + external SSD deployment and real-device testing.

## Worker protocol

Input JSON:

```json
{"task_id":"...","input":{"your":"payload"},"context_tokens":2048}
```

Output JSON:

```json
{"ok":true,"output":{"result":"..."}}
```

Workers must write diagnostics to stderr, not stdout. Stdout must contain exactly one JSON response.


## Specialist fine-tuning (optional)

MEI-QX now includes an optional one-model-at-a-time 4-bit QLoRA training path for specialist adapters. The normal runtime remains lightweight; install the training extra only in a CUDA training environment.

Start with the training guide at [training/README.md](training/README.md), validate the example coding dataset without loading a model, and inspect the plan:

~~~bash
pip install -e ".[training]"
meiqx-train validate --config training/configs/coding-t4.example.json
meiqx-train run --config training/configs/coding-t4.example.json --dry-run
~~~

The actual CUDA training command is intentionally separate:

~~~bash
meiqx-train run --config training/configs/coding-t4.example.json
~~~

The [Kaggle QLoRA notebook](notebooks/MEI-QX_Coding_QLoRA_Kaggle.ipynb) is the starter workflow for a T4 GPU. The committed ten-example dataset is only a pipeline smoke-test sample; replace it with a larger, licensed coding dataset before evaluating a real specialist. Training saves a LoRA adapter and before/after held-out metrics; it does not modify the base weights or upload anything to a model hub. See the training guide for limitations and deployment notes.


### Export a trained specialist for llama.cpp

The training workflow saves a PEFT adapter. To use it with MEI-QX's existing llama.cpp runtime, merge it into its base model, convert the merged model to GGUF, then quantize it. See training/README.md for the full tool setup and safeguards.

~~~bash
meiqx-export validate --config training/configs/coding-export.example.json
meiqx-export run --config training/configs/coding-export.example.json --dry-run
meiqx-export run --config training/configs/coding-export.example.json
~~~

The generated meiqx-model-profile.json matches the current llama.cpp worker schema and can be copied into the models section of your runtime config. The profile's overhead remains an estimate until measured. A Q4_K_M file is only a candidate for a 6 GB phone, not a fit guarantee; check available RAM, context requirements, and measured RSS on the actual Android device.


### Prepare a larger Python coding dataset

The optional importer streams a public Python instruction dataset, checks its Apache-2.0 dataset-card declaration, resolves and records an immutable revision SHA, filters and deduplicates examples, and writes a JSONL file plus a provenance manifest. The source has 418,545 rows and mixes code generation with code explanation, so review samples and evaluate the resulting specialist rather than assuming every row is high quality.

~~~bash
meiqx-dataset prepare-python --output artifacts/datasets/coding-python-20k.jsonl --max-examples 20000 --max-scan 500000 --revision main --seed 42
~~~

Point training/configs/coding-t4.example.json at the generated JSONL before running the trainer. Full curation, license notes, filter limitations, and reproducibility details are in training/README.md.
