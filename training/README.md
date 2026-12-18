# MEI-QX specialist training

MEI-QX training is an optional companion to the lightweight runtime. The first trainer supports **one CUDA model at a time using 4-bit NF4 QLoRA**. It saves a LoRA adapter; it does not overwrite or retrain the base-model weights.

## What this milestone does

- Validates JSONL instruction/completion data before any model download.
- Uses deterministic prompt-group train/validation splitting, or respects explicit JSONL splits.
- Prevents identical prompts from leaking across the train and validation partitions.
- Loads one Hugging Face causal language model on one visible CUDA GPU.
- Uses 4-bit NF4 quantization, double quantization, LoRA adapters, and optional gradient checkpointing.
- Evaluates the base model and fine-tuned adapter on the same held-out prompts using greedy generation and optional rubric checks.
- Saves the adapter, tokenizer, training configuration, dataset hash, before/after metrics, and a training report locally.
- Takes the same scheduler lock file used by MEI-QX inference, preventing a training run and a MEI-QX inference run from using the same device at the same time when both use the same lock path.
- Does not push models or datasets to the Hugging Face Hub.

This is a first usable training pipeline, not a claim that a small starter dataset produces a strong specialist. Training quality depends mainly on a clean, diverse, correctly labelled dataset and an independent evaluation set.

## Install

The normal pip install -e . runtime does not install machine-learning dependencies. On a CUDA-enabled Linux environment such as a Kaggle GPU notebook with Python 3.11 or newer. The current optional training stack uses PyTorch 2.6+, Transformers 5.x, PEFT 0.22+, Accelerate 1.16+, and bitsandbytes 0.50+. The bitsandbytes GPU matrix lists NVIDIA SM60+ as the minimum for 4-bit QLoRA and SM75+ as recommended; a Tesla T4 is in the recommended SM75 class.

~~~bash
pip install -e ".[training]"
~~~

The Kaggle notebook in notebooks/MEI-QX_Coding_QLoRA_Kaggle.ipynb provides the first-run cells. Enable a GPU accelerator and internet access in the notebook settings so the selected base model can be downloaded.

## Dataset format

Use UTF-8 JSON Lines: one JSON object per line. The recommended schema is:

~~~json
{"id":"code-001","role":"coding","prompt":"Write a safe divide function.","completion":"def safe_divide(a, b):\n    if b == 0:\n        raise ValueError('b cannot be zero')\n    return a / b","checks":{"contains_all":["raise ValueError","return a / b"]}}
~~~

The alternative instruction / input / output schema is accepted. If role is present it must match the role in the training config. Optional split values are train, validation, or test (test is treated as validation in this initial trainer). If every row provides a split, explicit partitions are used. Otherwise the trainer makes a deterministic split by prompt group. Repeated prompts are kept in the same partition to avoid leakage.

Optional checks can contain contains_all, contains_any, min_chars, max_chars, and case_sensitive. Examples without checks are evaluated by normalized exact match. These simple checks are only a quick signal; they do not replace code execution, hidden tests, human review, or a separate untouched test set.

The committed coding-starter.jsonl contains only ten small examples to test data preparation. It is **not** a useful training corpus and should not be used to judge model improvement. Replace it with a larger dataset you have permission to use. Avoid committing private data, credentials, copyrighted data you are not licensed to use, large training corpora, or model weights to GitHub.

## First coding specialist on a Kaggle T4

The example config uses a small 1.5B coder model, 4-bit NF4, context length 1024, LoRA rank 16, micro-batch size 1, and gradient accumulation 8. Model loading uses the Transformers 5 `dtype` parameter. It is a conservative starting point for a 16 GB T4, not a guarantee for every model or dataset. Large prompt lengths, long completions, model architecture, and runtime versions all affect memory. The trainer checks the available GPU memory threshold before loading the base model.

Review and edit training/configs/coding-t4.example.json. Set dataset_path to your own JSONL file and choose a fresh output_dir for every run.

Run a dependency-free validation first:

~~~bash
meiqx-train validate --config training/configs/coding-t4.example.json
~~~

Then print the complete plan without downloading or loading a model:

~~~bash
meiqx-train run --config training/configs/coding-t4.example.json --dry-run
~~~

Start actual fine-tuning only on a CUDA GPU:

~~~bash
meiqx-train run --config training/configs/coding-t4.example.json
~~~

The output directory receives:

- final_adapter/ — LoRA adapter weights and tokenizer files.
- checkpoints/ — Trainer checkpoints, limited to the most recent two.
- evaluation_before.json and evaluation_after.json — same held-out generation evaluation before and after training.
- training_config_used.json — resolved settings used by the run.
- training_report.json — dataset hash, hardware, training metrics, evaluation delta, and limitations.

The adapter is not a standalone model. For inference, load the same base model and attach the adapter with PEFT. Conversion/merging to GGUF for llama.cpp is a separate deployment step and is not performed by this trainer.

## Safety and reproducibility notes

- The trainer uses trust_remote_code=False; it does not execute custom model repository Python code.
- It does not ask for or store a Hugging Face access token. Public models work without one; gated models require authentication to be configured securely in the environment by the user, not committed to the config.
- It never uploads datasets, checkpoints, or adapters.
- Existing non-empty output directories are rejected so a previous adapter is not silently overwritten.
- Training and validation prompts are kept disjoint. A small dataset can still overfit and give misleading metrics.
- Evaluation is greedy generation plus user-supplied simple checks. It is not a general intelligence score or an independent correctness guarantee.
- The same lock_file path must be used by the trainer and MEI-QX runtime processes on the same device to enforce cross-process serial execution.
- GitHub Actions run CPU-only unit tests and do not download base weights or perform real fine-tuning. The actual training job must be run in the CUDA notebook environment.
