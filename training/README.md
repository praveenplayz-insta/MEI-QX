# MEI-QX specialist training and GGUF export

MEI-QX provides one-model-at-a-time CPU LoRA and 4-bit NF4 QLoRA training paths, plus a CPU-based LoRA adapter export path for llama.cpp. The normal runtime remains lightweight; install the ML extra only in a suitable training/export environment.

## Resumable GitHub CPU training

The public GitHub-hosted Ubuntu runner provides 4 vCPU, 16 GB RAM and 14 GB SSD. A hosted job has a hard six-hour ceiling. The Reviewer workflow therefore allows up to **300 minutes (five hours) inside the Trainer loop** and sets the job timeout to **360 minutes**, leaving up to one hour for checkout, dependency/model downloads, dataset preparation, evaluation, checkpoint packaging and artifact upload. It saves Trainer checkpoints and automatically dispatches a continuation run when the epoch is not complete. Training may therefore span more than one six-hour job window if CPU throughput is too low.

Start it from **Actions → MEI-QX Reviewer Specialist CPU training → Run workflow**. Defaults use Qwen/Qwen2.5-Coder-0.5B-Instruct, the cleaned review-training file processed/train_cleaned.jsonl, up to **8,000 curated examples**, one epoch and full-precision CPU LoRA. The dataset card describes approximately 8,275 cleaned training examples; curation may reject some records, so the actual accepted count is recorded in the manifest. The resolved dataset revision and JSONL hash are preserved in the workflow artifact so continuation runs train on exactly the same data. Actions artifacts have 14-day retention; a completed adapter is also published as a durable GitHub pre-release.

This is parameter-efficient fine-tuning of an existing model, **not pretraining a new foundation model from scratch**. Eight thousand examples do not guarantee a high-quality reviewer: the data is Python-focused, contains upstream repository-specific practices, and automated filters cannot establish whether every review comment is correct. CPU training speed also varies, so the six-hour job timeout is a ceiling, not a promise that all 8,000 examples will finish in one job. Evaluate on an independent, human-reviewed code-review benchmark before relying on the adapter.

## Prepare a larger coding dataset

The optional dataset importer uses Nan-Do's instructional Python dataset from Hugging Face. Its dataset card declares Apache-2.0 and lists 418,545 rows. The source mixes code-generation and code-explanation tasks; the importer keeps code-related prompt/response pairs, filters obvious unsafe topics and likely secret assignments, removes duplicate prompts, and caps the number of examples. It does not execute source code or certify semantic correctness.

The importer resolves the requested Hub revision to a full commit SHA, checks that the card still declares Apache-2.0, and writes a provenance sidecar containing the exact revision, row counts, filter counts, and output SHA-256. A streaming limit prevents downloading the whole corpus into RAM. The default cap is 20,000 examples and the scan limit is 500,000 rows.

After installing the training extra, run:

~~~bash
meiqx-dataset prepare-python --output artifacts/datasets/coding-python-20k.jsonl --max-examples 20000 --max-scan 500000 --revision main --seed 42
~~~

Use the generated JSONL as the dataset_path in the coding training config. The importer writes a matching manifest file ending in .manifest.json. Review random samples before training: filters are heuristic and cannot detect every low-quality answer, incorrect solution, or harmful topic. The source dataset card describes it as both code generation and code explanation, so expect a mixture. The dataset card declares Apache-2.0, but review the original upstream source-code licenses and preserve attribution before redistributing derived data or adapters.

A smaller starter sample remains in the repository for dependency-free pipeline smoke tests. Do not treat that ten-row file as training data.

## Train one specialist

On a CUDA-enabled Linux environment such as a Kaggle GPU notebook with Python 3.11 or newer:

~~~bash
pip install -e ".[training]"
~~~

The current optional training stack uses PyTorch 2.6+, Transformers 5.x, PEFT 0.22+, Accelerate 1.16+, and bitsandbytes 0.50+. For 4-bit QLoRA, bitsandbytes documents NVIDIA SM60+ as the minimum compute capability and SM75+ as recommended; an NVIDIA T4 is SM75-class.

Use UTF-8 JSON Lines: one object per line. The recommended schema is:

~~~json
{"id":"code-001","role":"coding","prompt":"Write a safe divide function.","completion":"def safe_divide(a, b):\n    if b == 0:\n        raise ValueError('b cannot be zero')\n    return a / b","checks":{"contains_all":["raise ValueError","return a / b"]}}
~~~

The alternative instruction/input/output schema is accepted. Optional split values are train, validation, or test (test is treated as validation in this first trainer). If every row provides a split, explicit partitions are used. Otherwise, MEI-QX creates a deterministic split by prompt group. Repeated prompts stay together to avoid evaluation leakage.

The committed coding-starter.jsonl has only ten tiny examples. It is a smoke-test fixture, **not a useful training corpus**. Replace it with a larger, diverse dataset you have permission to use. Keep private/unlicensed datasets and model weights out of GitHub.

Validate before downloading a model:

~~~bash
meiqx-train validate --config training/configs/coding-t4.example.json
meiqx-train run --config training/configs/coding-t4.example.json --dry-run
~~~

Then run one real QLoRA training job on the CUDA GPU:

~~~bash
meiqx-train run --config training/configs/coding-t4.example.json
~~~

The example config uses Qwen2.5-Coder-1.5B-Instruct, 4-bit NF4, context 1024, LoRA rank 16, batch size 1, and gradient accumulation 8. This is a conservative T4 starting point, not a guarantee. The trainer checks free VRAM before loading the model and takes the same scheduler lock used by MEI-QX inference when configured with the same lock path. A shared lock prevents training and inference from using the same device concurrently.

The output folder includes final_adapter/, checkpoints, evaluation_before.json, evaluation_after.json, training_config_used.json, and training_report.json. The adapter is not a standalone model and does not modify the base weights.

## Export a trained adapter to GGUF

The current phone runtime uses llama.cpp, which loads GGUF files. A PEFT LoRA adapter cannot be loaded directly by the existing llama.cpp worker. Export therefore merges the adapter back into the exact base model, converts the merged Hugging Face model to F16 GGUF, then quantizes that GGUF.

The official llama.cpp process has two conversion stages: convert_hf_to_gguf.py followed by llama-quantize. The exporter runs those stages sequentially and does not keep the FP16 model resident in GPU memory.

### Prepare llama.cpp tools

Use a Linux environment with sufficient free system RAM. CPU export is memory-heavy: the default guard requires 10 GiB free RAM. The merge loads the base model in FP16 on CPU, so a small GPU is not a requirement for export.

~~~bash
git clone --depth 1 https://github.com/ggml-org/llama.cpp third_party/llama.cpp
python -m pip install -r third_party/llama.cpp/requirements.txt
python -m pip install --upgrade "transformers>=5.17,<6"
cmake -S third_party/llama.cpp -B third_party/llama.cpp/build -DGGML_CUDA=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build third_party/llama.cpp/build --config Release --target llama-quantize -j 2
~~~

Keep the same Python environment that has the training extra dependencies. The llama.cpp converter is a Python script in the cloned repository; the quantizer executable is built under build/bin/llama-quantize.

### Validate and export

Review training/configs/coding-export.example.json. The adapter path should point to the trained run's final_adapter/. The llama.cpp path should point to the clone. The output folder must be new or empty.

~~~bash
meiqx-export validate --config training/configs/coding-export.example.json
meiqx-export run --config training/configs/coding-export.example.json --dry-run
meiqx-export run --config training/configs/coding-export.example.json
~~~

Supported initial quantizations are Q4_K_M, Q5_K_M, Q6_K, and Q8_0. Start with Q4_K_M as a compact general-purpose phone candidate, then benchmark alternatives. Quantization reduces file size and RAM demand but can change output quality; do not assume any quantization is lossless.

Export produces:

- A quantized GGUF model.
- meiqx-model-profile.json — a model profile matching the existing llama.cpp worker configuration.
- model-manifest.json — base model, adapter hash, GGUF hash, size, quantization, and generated runtime profile.
- export-report.json — concise export result.

The generated profile estimates weight memory from the GGUF file size and computes FP16 KV-cache MB per 1K tokens from the base model architecture. Runtime overhead remains an explicit estimate until measured. Copy the profile's object into the models section of meiqx.coordinator.example.json, use the actual model_path on the device, and add the model's role. Do not let benchmark-calibrated routing prefer it until it passes the same role-specific benchmark suite as its alternatives on that device.

A Q4_K_M file is not guaranteed to fit a 6 GB phone. Android memory available to apps is lower than installed RAM after the OS and other apps are included. Check MEI-QX memory preflight and real process-tree RSS on the actual phone; reduce context and test CPU/GPU layer settings before relying on it.

## Safety and reproducibility

- Training and export use trust_remote_code=False; they do not execute custom model repository Python code.
- Only PEFT LoRA adapters with adapter_model.safetensors are accepted by the exporter.
- No weights, adapters, datasets, checkpoints, or outputs are uploaded automatically.
- Existing output directories are rejected to protect previously exported models.
- The trainer uses deterministic greedy generation on the same held-out validation prompts before and after fine-tuning. These metrics are a narrow diagnostic, not a general intelligence score or correctness guarantee.
- Small datasets can overfit. Evaluate on a separate untouched test set and inspect task-specific performance before accepting an adapter.
- GitHub Actions run CPU unit tests only. They do not train or export full models. Real training/export still need to be run in the target GPU/host environment.


## GitHub-only Reviewer Specialist training

The supported Reviewer training path is GitHub Actions, not a hosted notebook session. Start **Actions → MEI-QX Reviewer Specialist CPU training → Run workflow** after this change is merged to `main`. The default run uses the existing Qwen/Qwen2.5-Coder-0.5B-Instruct base model, CPU LoRA, one epoch, and up to 8,000 curated examples from processed/train_cleaned.jsonl in the dedicated irfanalee/github-code-review-full dataset. It deliberately excludes the separate upstream evaluation file from training. Each job allows up to 300 Trainer-loop minutes with a six-hour total job ceiling; checkpoint continuation preserves progress if the epoch needs multiple jobs.

The Reviewer dataset is prepared by `meiqx-dataset prepare-reviewer`. Preparation checks the dataset card's Apache-2.0 declaration, pins the resolved dataset commit, filters malformed or non-review prompts, filters duplicate prompts and obvious secret assignments, and records the JSONL SHA-256 in a manifest. These automated filters do not prove that a review comment is correct. Preserve upstream attribution and check source-repository licensing before redistributing derivatives.

The Reviewer workflow shares the repository-wide `meiqx-cpu-specialist-training` concurrency group with the Coding workflow. Only one specialist training run can use the hosted CPU runner at a time. Each run saves its Trainer checkpoint, dataset, config, adapter and report in a 14-day Actions artifact. Incomplete runs automatically queue a continuation using that artifact. A completed run also publishes its final adapter, evaluation reports and dataset manifest as a **pre-release GitHub Release**, which is the durable copy; the Actions artifact is a recovery copy.

The final adapter remains a separate Reviewer LoRA adapter. It is not merged with the Coding adapter, and neither adapter changes the base model weights. The initial held-out evaluation is a narrow diagnostic, not a general code-review benchmark. Test both specialists against a separate, human-reviewed benchmark before integrating them into live routing.

### Preserve the already-completed Coding run

The completed Coding training run `50439573029` has an Actions artifact named `meiqx-cpu-training-state`. Its current retention deadline is **2 January 2027**. Before that date, run **Actions → Archive an existing MEI-QX specialist run → Run workflow**, keep the default run ID `50439573029`, artifact name `meiqx-cpu-training-state`, and specialist `coding`. The workflow validates the role and completion report before publishing the adapter and evidence as a durable GitHub Release asset. Do not use that archive workflow for an incomplete or mismatched run.

The old Kaggle notebooks are retained only as historical reference. They are not part of the supported training process for this project.


## GitHub-only Coordinator Specialist training

A dedicated CPU workflow is available at **Actions → MEI-QX Coordinator Specialist CPU training → Run workflow**. The default run creates 1,600 deterministic synthetic routing examples (400 for each allow-listed workflow: coding-review, research-synthesis, math-solve and design-brief), then fine-tunes a separate Qwen/Qwen2.5-Coder-0.5B-Instruct LoRA adapter using full-precision CPU LoRA. It does not overwrite or merge the Coding or Reviewer adapters.

The default Trainer-loop budget is 300 minutes per job, with a six-hour total job ceiling. If the trainer saves a resumable checkpoint before completing the epoch, the workflow uploads the complete state and automatically dispatches a continuation run. The workflow shares the `meiqx-cpu-specialist-training` concurrency group with Coding and Reviewer training so these jobs do not train simultaneously.

**Dataset limitation:** the initial Coordinator dataset is generated from transparent templates in the workflow, not collected from real user requests. It is a routing-behavior bootstrap set, not a general reasoning dataset. Template similarity can cause overfitting. The adapter must pass a separately authored, manually reviewed routing test set before it is wired into the production coordinator. Training completion alone does not establish routing accuracy or make it safe to replace the existing coordinator.

Completed adapters, before/after evaluation reports, training report and dataset manifest are published as a durable GitHub pre-release. Actions artifacts are retained for 14 days as recovery copies. The adapter is a LoRA adapter for the specified base model, not a standalone model.
