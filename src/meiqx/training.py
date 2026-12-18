"""Dataset and configuration validation for single-model specialist fine-tuning.

This module uses only the Python standard library. It is safe to import on
machines that do not have CUDA, PyTorch, Transformers, or PEFT installed.
"""

import hashlib
import json
import math
import random
import re
from pathlib import Path


MAX_DATASET_BYTES = 100 * 1024 * 1024
MAX_LINE_BYTES = 2 * 1024 * 1024
MAX_EXAMPLES = 200_000
MAX_TEXT_CHARS = 500_000
_ROLE_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}$")
_ALLOWED_CHECKS = {"contains_all", "contains_any", "min_chars", "max_chars", "case_sensitive"}


def _positive_int(name, value, maximum):
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0 or value > maximum:
        raise ValueError(f"{name} must be an integer from 1 to {maximum}")
    return value


def _finite_number(name, value, minimum, maximum, *, minimum_inclusive=True):
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
        or value < minimum
        or value > maximum
        or (not minimum_inclusive and value == minimum)
    ):
        bracket = "[" if minimum_inclusive else "("
        raise ValueError(f"{name} must be in {bracket}{minimum}, {maximum}]")
    return float(value)


def validate_checks(checks, example_id):
    if checks is None or checks == {}:
        return {}
    if not isinstance(checks, dict):
        raise ValueError(f"Example {example_id}: checks must be an object")
    unknown = set(checks) - _ALLOWED_CHECKS
    if unknown:
        raise ValueError(f"Example {example_id}: unsupported checks: {sorted(unknown)}")
    result = {}
    for key in ("contains_all", "contains_any"):
        value = checks.get(key, [])
        if not isinstance(value, list) or not all(isinstance(item, str) and item.strip() for item in value):
            raise ValueError(f"Example {example_id}: checks.{key} must be an array of non-empty strings")
        result[key] = [item.strip() for item in value]
    for key in ("min_chars", "max_chars"):
        if key in checks:
            value = checks[key]
            if not isinstance(value, int) or isinstance(value, bool) or value < 0 or value > MAX_TEXT_CHARS:
                raise ValueError(f"Example {example_id}: checks.{key} must be an integer from 0 to {MAX_TEXT_CHARS}")
            result[key] = value
    if "min_chars" in result and "max_chars" in result and result["min_chars"] > result["max_chars"]:
        raise ValueError(f"Example {example_id}: min_chars cannot exceed max_chars")
    case_sensitive = checks.get("case_sensitive", False)
    if not isinstance(case_sensitive, bool):
        raise ValueError(f"Example {example_id}: checks.case_sensitive must be a boolean")
    result["case_sensitive"] = case_sensitive
    return result


def _normalise_row(row, line_number, role):
    if not isinstance(row, dict):
        raise ValueError(f"JSONL line {line_number}: each line must contain a JSON object")

    row_role = row.get("role")
    if row_role is not None and row_role != role:
        raise ValueError(
            f"JSONL line {line_number}: role {row_role!r} does not match configured role {role!r}"
        )

    if isinstance(row.get("prompt"), str) and isinstance(row.get("completion"), str):
        prompt = row["prompt"]
        completion = row["completion"]
    elif isinstance(row.get("instruction"), str) and isinstance(row.get("output"), str):
        prompt = row["instruction"]
        extra_input = row.get("input", "")
        if not isinstance(extra_input, str):
            raise ValueError(f"JSONL line {line_number}: input must be a string")
        if extra_input.strip():
            prompt = prompt.rstrip() + "\n\nInput:\n" + extra_input.strip()
        completion = row["output"]
    else:
        raise ValueError(
            f"JSONL line {line_number}: expected prompt/completion or instruction/output string fields"
        )

    prompt = prompt.strip()
    completion = completion.strip()
    if not prompt or not completion:
        raise ValueError(f"JSONL line {line_number}: prompt and completion cannot be empty")
    if len(prompt) > MAX_TEXT_CHARS or len(completion) > MAX_TEXT_CHARS:
        raise ValueError(f"JSONL line {line_number}: prompt or completion exceeds the text size limit")

    example_id = row.get("id", f"line-{line_number}")
    if not isinstance(example_id, str) or not example_id.strip() or len(example_id) > 128:
        raise ValueError(f"JSONL line {line_number}: id must be a non-empty string of at most 128 characters")

    split = row.get("split")
    if split is not None:
        if not isinstance(split, str):
            raise ValueError(f"JSONL line {line_number}: split must be train or validation")
        split = split.strip().lower()
        if split == "eval":
            split = "validation"
        if split == "test":
            split = "validation"
        if split not in {"train", "validation"}:
            raise ValueError(f"JSONL line {line_number}: split must be train, validation, or test")

    return {
        "id": example_id.strip(),
        "role": role,
        "prompt": prompt,
        "completion": completion,
        "checks": validate_checks(row.get("checks"), example_id),
        "split": split,
        "source_line": line_number,
    }


def load_and_split_dataset(path, role, validation_fraction=0.1, seed=42):
    """Read JSONL, validate rows, and create a deterministic leakage-aware split."""
    if not isinstance(role, str) or not _ROLE_RE.fullmatch(role):
        raise ValueError("role must be a simple identifier (letters, numbers, dot, underscore, hyphen)")
    fraction = _finite_number("validation_fraction", validation_fraction, 0.05, 0.5)
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0 or seed > 2**31 - 1:
        raise ValueError("seed must be an integer from 0 to 2147483647")

    dataset_path = Path(path).expanduser().resolve()
    if not dataset_path.is_file():
        raise ValueError(f"Dataset file does not exist: {dataset_path}")
    raw = dataset_path.read_bytes()
    if not raw:
        raise ValueError("Dataset file is empty")
    if len(raw) > MAX_DATASET_BYTES:
        raise ValueError(f"Dataset exceeds the {MAX_DATASET_BYTES // (1024 * 1024)} MB safety limit")

    records = []
    seen_ids = set()
    lines = raw.splitlines()
    for line_number, raw_line in enumerate(lines, start=1):
        if len(raw_line) > MAX_LINE_BYTES:
            raise ValueError(f"JSONL line {line_number} exceeds the 2 MB safety limit")
        if not raw_line.strip():
            continue
        try:
            row = json.loads(raw_line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"JSONL line {line_number} is not valid UTF-8 JSON: {exc}") from exc
        item = _normalise_row(row, line_number, role)
        if item["id"] in seen_ids:
            raise ValueError(f"Duplicate example id: {item['id']}")
        seen_ids.add(item["id"])
        records.append(item)
        if len(records) > MAX_EXAMPLES:
            raise ValueError(f"Dataset exceeds the {MAX_EXAMPLES} example safety limit")

    if len(records) < 2:
        raise ValueError("Dataset needs at least two examples so train and validation remain separate")

    explicit = [item["split"] is not None for item in records]
    if any(explicit) and not all(explicit):
        raise ValueError("Either every JSONL row must set split, or no rows should set split")

    # Keep every occurrence of the same prompt in one split to prevent prompt leakage.
    groups = {}
    for item in records:
        key = " ".join(item["prompt"].casefold().split())
        groups.setdefault(key, []).append(item)

    if all(explicit):
        prompt_splits = {}
        for prompt_key, items in groups.items():
            assigned = {item["split"] for item in items}
            if len(assigned) > 1:
                raise ValueError("The same prompt appears in both train and validation; this leaks evaluation data")
            prompt_splits[prompt_key] = assigned.pop()
        train = [item for item in records if item["split"] == "train"]
        validation = [item for item in records if item["split"] == "validation"]
        split_strategy = "explicit"
    else:
        if len(groups) < 2:
            raise ValueError("Dataset needs at least two unique prompts for a leakage-safe split")
        keys = list(groups)
        random.Random(seed).shuffle(keys)
        validation_groups = max(1, min(len(keys) - 1, round(len(keys) * fraction)))
        validation_keys = set(keys[:validation_groups])
        train = [item for key, items in groups.items() if key not in validation_keys for item in items]
        validation = [item for key, items in groups.items() if key in validation_keys for item in items]
        split_strategy = "deterministic_prompt_group_split"

    if not train or not validation:
        raise ValueError("Dataset split must contain at least one train and one validation example")

    train_prompts = {" ".join(item["prompt"].casefold().split()) for item in train}
    validation_prompts = {" ".join(item["prompt"].casefold().split()) for item in validation}
    if train_prompts.intersection(validation_prompts):
        raise ValueError("Train and validation contain overlapping prompts")

    digest = hashlib.sha256(raw).hexdigest()
    manifest = {
        "schema_version": 1,
        "dataset_path": str(dataset_path),
        "dataset_sha256": digest,
        "role": role,
        "total_examples": len(records),
        "train_examples": len(train),
        "validation_examples": len(validation),
        "unique_prompts": len(groups),
        "split_strategy": split_strategy,
        "validation_fraction": fraction if not all(explicit) else None,
        "seed": seed,
        "warnings": (
            ["Very small dataset: use this only to smoke-test the pipeline, not to judge model quality."]
            if len(records) < 50 else []
        ),
    }
    return train, validation, manifest


_DEFAULTS = {
    "validation_fraction": 0.1,
    "seed": 42,
    "max_seq_length": 1024,
    "num_train_epochs": 1.0,
    "learning_rate": 0.0002,
    "per_device_train_batch_size": 1,
    "gradient_accumulation_steps": 8,
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "load_in_4bit": True,
    "gradient_checkpointing": True,
    "max_eval_samples": 32,
    "max_new_tokens": 128,
    "min_gpu_memory_gb": 10.0,
    "training_method": "qlora",
    "cpu_num_threads": 4,
    "save_strategy": "epoch",
    "save_steps": 50,
    "time_budget_minutes": 0,
    "resume_from_checkpoint": "auto",
    "lock_file": "data/scheduler.lock",
}


def validate_training_config(raw):
    """Validate training settings without importing any ML framework."""
    if not isinstance(raw, dict):
        raise ValueError("Training config must be a JSON object")
    allowed = {
        "base_model", "role", "dataset_path", "output_dir",
        "validation_fraction", "seed", "max_seq_length", "num_train_epochs",
        "learning_rate", "per_device_train_batch_size", "gradient_accumulation_steps",
        "lora_r", "lora_alpha", "lora_dropout", "lora_target_modules",
        "load_in_4bit", "gradient_checkpointing", "max_eval_samples",
        "max_new_tokens", "min_gpu_memory_gb", "lock_file",
        "training_method", "cpu_num_threads", "save_strategy", "save_steps",
        "time_budget_minutes", "resume_from_checkpoint",
    }
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"Unsupported training config keys: {sorted(unknown)}")
    config = {**_DEFAULTS, **raw}

    for key in ("base_model", "role", "dataset_path", "output_dir", "lock_file"):
        value = config.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} must be a non-empty string")
    if not _ROLE_RE.fullmatch(config["role"]):
        raise ValueError("role must be a simple identifier (letters, numbers, dot, underscore, hyphen)")
    config["base_model"] = config["base_model"].strip()
    for key in ("dataset_path", "output_dir", "lock_file"):
        config[key] = config[key].strip()

    config["validation_fraction"] = _finite_number(
        "validation_fraction", config["validation_fraction"], 0.05, 0.5
    )
    if not isinstance(config["seed"], int) or isinstance(config["seed"], bool) or config["seed"] < 0 or config["seed"] > 2**31 - 1:
        raise ValueError("seed must be an integer from 0 to 2147483647")
    config["max_seq_length"] = _positive_int("max_seq_length", config["max_seq_length"], 32768)
    if config["max_seq_length"] < 128:
        raise ValueError("max_seq_length must be at least 128")
    config["num_train_epochs"] = _finite_number(
        "num_train_epochs", config["num_train_epochs"], 0.0, 20.0, minimum_inclusive=False
    )
    config["learning_rate"] = _finite_number(
        "learning_rate", config["learning_rate"], 0.0, 0.01, minimum_inclusive=False
    )
    for key, maximum in (
        ("per_device_train_batch_size", 64),
        ("gradient_accumulation_steps", 1024),
        ("lora_r", 256),
        ("lora_alpha", 512),
        ("max_eval_samples", 500),
        ("max_new_tokens", 2048),
        ("cpu_num_threads", 128),
        ("save_steps", 10000),
    ):
        config[key] = _positive_int(key, config[key], maximum)
    if config["max_new_tokens"] >= config["max_seq_length"] - 32:
        raise ValueError("max_new_tokens must be at least 32 tokens smaller than max_seq_length")
    config["lora_dropout"] = _finite_number("lora_dropout", config["lora_dropout"], 0.0, 0.99)
    config["min_gpu_memory_gb"] = _finite_number(
        "min_gpu_memory_gb", config["min_gpu_memory_gb"], 1.0, 1024.0
    )
    modules = config["lora_target_modules"]
    if (
        not isinstance(modules, list)
        or not modules
        or len(modules) > 32
        or not all(isinstance(item, str) and re.fullmatch(r"[A-Za-z0-9_.]+", item) for item in modules)
        or len(set(modules)) != len(modules)
    ):
        raise ValueError("lora_target_modules must be a non-empty list of unique module names")
    if config["training_method"] not in {"qlora", "lora_cpu"}:
        raise ValueError("training_method must be 'qlora' or 'lora_cpu'")
    if config["save_strategy"] not in {"epoch", "steps"}:
        raise ValueError("save_strategy must be 'epoch' or 'steps'")
    if not isinstance(config["time_budget_minutes"], int) or isinstance(config["time_budget_minutes"], bool) or not 0 <= config["time_budget_minutes"] <= 300:
        raise ValueError("time_budget_minutes must be an integer from 0 to 300")
    resume = config["resume_from_checkpoint"]
    if not isinstance(resume, str) or not resume.strip():
        raise ValueError("resume_from_checkpoint must be 'auto' or a non-empty path")
    config["resume_from_checkpoint"] = resume.strip()
    if config["training_method"] == "qlora" and config["load_in_4bit"] is not True:
        raise ValueError("This trainer supports 4-bit QLoRA only: QLoRA requires load_in_4bit=true")
    if config["training_method"] == "lora_cpu" and config["load_in_4bit"] is not False:
        raise ValueError("CPU LoRA requires load_in_4bit=false; bitsandbytes quantization is not used on CPU")
    if not isinstance(config["gradient_checkpointing"], bool):
        raise ValueError("gradient_checkpointing must be a boolean")
    return config


def prepare_training_run(config_path):
    """Load a JSON config, resolve its paths, and validate its dataset."""
    path = Path(config_path).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"Training config does not exist: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read training config {path}: {exc}") from exc

    config = validate_training_config(raw)
    base = path.parent
    for key in ("dataset_path", "output_dir", "lock_file"):
        candidate = Path(config[key]).expanduser()
        if not candidate.is_absolute():
            candidate = base / candidate
        config[key] = str(candidate.resolve())

    if config["resume_from_checkpoint"] != "auto":
        resume_path = Path(config["resume_from_checkpoint"]).expanduser()
        if not resume_path.is_absolute():
            resume_path = base / resume_path
        config["resume_from_checkpoint"] = str(resume_path.resolve())

    train, validation, manifest = load_and_split_dataset(
        config["dataset_path"], config["role"],
        config["validation_fraction"], config["seed"],
    )
    return {
        "config_path": str(path),
        "config": config,
        "train_examples": train,
        "validation_examples": validation,
        "dataset_manifest": manifest,
    }


def dry_run_report(prepared):
    """Produce a preflight report without downloading or loading a model."""
    config = prepared["config"]
    manifest = prepared["dataset_manifest"]
    cpu_mode = config["training_method"] == "lora_cpu"
    return {
        "status": "preflight_passed",
        "model": config["base_model"],
        "role": config["role"],
        "dataset": manifest,
        "training": {
            "method": "LoRA (full-precision CPU)" if cpu_mode else "QLoRA",
            "quantization": "none; base weights loaded in float32" if cpu_mode else "4-bit NF4 with double quantization",
            "max_seq_length": config["max_seq_length"],
            "epochs": config["num_train_epochs"],
            "learning_rate": config["learning_rate"],
            "micro_batch_size": config["per_device_train_batch_size"],
            "gradient_accumulation_steps": config["gradient_accumulation_steps"],
            "effective_batch_size": (
                config["per_device_train_batch_size"] * config["gradient_accumulation_steps"]
            ),
            "lora_rank": config["lora_r"],
            "lora_alpha": config["lora_alpha"],
            "gradient_checkpointing": config["gradient_checkpointing"],
            "max_eval_samples": config["max_eval_samples"],
        },
        "execution": {
            "models_loaded_at_once": 1,
            "parallel_training_models": False,
            "automatic_hub_upload": False,
            "requires_cuda_gpu": not cpu_mode,
            "requires_optional_training_dependencies": True,
            "device": "cpu" if cpu_mode else "cuda",
            "cpu_threads": config["cpu_num_threads"] if cpu_mode else None,
            "lock_file": config["lock_file"],
        },
        "warnings": manifest["warnings"] + (
            ["CPU LoRA is substantially slower than GPU QLoRA; this small starter run is a smoke test, not a quality claim."]
            if cpu_mode else []
        ),
        "next_action": (
            "Run meiqx-train run --config CONFIG on CPU. This trains one LoRA adapter in float32."
            if cpu_mode else
            "Run meiqx-train run --config CONFIG on a CUDA GPU after reviewing the dataset and model license."
        ),
    }

