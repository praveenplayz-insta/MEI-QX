"""Optional single-GPU 4-bit QLoRA training backend.

Imports for PyTorch, Transformers, bitsandbytes, and PEFT are intentionally
inside the runtime function so normal MEI-QX use stays lightweight.
"""

import inspect
import json
import os
import platform
import sys
import time
from pathlib import Path

from .locking import scheduler_lock


def _write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _render_prompt(tokenizer, prompt):
    """Use a model chat template when one is available; otherwise keep plain text."""
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return prompt


def _encode_prompt(tokenizer, prompt, **kwargs):
    rendered = _render_prompt(tokenizer, prompt)
    kwargs["add_special_tokens"] = not bool(getattr(tokenizer, "chat_template", None))
    return tokenizer(rendered, **kwargs)


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "item"):
        try:
            return _json_safe(value.item())
        except (TypeError, ValueError):
            pass
    return str(value)


class _CausalLoraDataset:
    def __init__(self, examples, tokenizer, max_seq_length):
        self.rows = []
        eos = tokenizer.eos_token_id
        if eos is None:
            raise ValueError("The selected tokenizer has no EOS token; this trainer requires one")
        for item in examples:
            prompt_ids = _encode_prompt(
                tokenizer,
                item["prompt"],
                truncation=True,
                max_length=max_seq_length - 1,
            )["input_ids"]
            target_ids = tokenizer(
                item["completion"],
                add_special_tokens=False,
                truncation=False,
            )["input_ids"]
            if not target_ids:
                continue
            target_ids = target_ids[: max_seq_length - 1]
            if target_ids[-1] != eos:
                target_ids = target_ids[:-1] + [eos] if len(target_ids) >= max_seq_length - 1 else target_ids + [eos]
            prompt_budget = max(0, max_seq_length - len(target_ids))
            if len(prompt_ids) > prompt_budget:
                prompt_ids = prompt_ids[-prompt_budget:] if prompt_budget else []
            input_ids = prompt_ids + target_ids
            labels = ([-100] * len(prompt_ids)) + target_ids
            if not input_ids or all(label == -100 for label in labels):
                continue
            self.rows.append({
                "input_ids": input_ids,
                "attention_mask": [1] * len(input_ids),
                "labels": labels,
            })
        if not self.rows:
            raise ValueError("No usable training examples remained after tokenization")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


class _CausalLoraCollator:
    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, features):
        import torch

        maximum = max(len(item["input_ids"]) for item in features)
        input_ids, attention_mask, labels = [], [], []
        for item in features:
            padding = maximum - len(item["input_ids"])
            input_ids.append(item["input_ids"] + [self.pad_token_id] * padding)
            attention_mask.append(item["attention_mask"] + [0] * padding)
            labels.append(item["labels"] + [-100] * padding)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def _normalise(value):
    return " ".join(value.casefold().split())


def _passes_checks(generated, expected, checks):
    checks = checks or {}
    case_sensitive = checks.get("case_sensitive", False)
    actual = generated if case_sensitive else generated.casefold()
    target = expected if case_sensitive else expected.casefold()
    contains_all = checks.get("contains_all", [])
    contains_any = checks.get("contains_any", [])
    if not all((item in actual) if case_sensitive else (item.casefold() in actual) for item in contains_all):
        return False
    if contains_any and not any((item in actual) if case_sensitive else (item.casefold() in actual) for item in contains_any):
        return False
    if len(generated) < checks.get("min_chars", 0):
        return False
    if "max_chars" in checks and len(generated) > checks["max_chars"]:
        return False
    if not checks:
        return _normalise(generated) == _normalise(expected)
    return True


def _generation_evaluation(model, tokenizer, examples, config, torch):
    model.eval()
    original_cache = getattr(model.config, "use_cache", None)
    model.config.use_cache = True
    device = model.get_input_embeddings().weight.device
    evaluated = 0
    exact_matches = 0
    rubric_passes = 0
    try:
        with torch.inference_mode():
            for item in examples[: config["max_eval_samples"]]:
                prompt = _encode_prompt(
                    tokenizer,
                    item["prompt"],
                    return_tensors="pt",
                    truncation=True,
                    max_length=max(32, config["max_seq_length"] - config["max_new_tokens"]),
                )
                prompt = {key: value.to(device) for key, value in prompt.items()}
                generated_ids = model.generate(
                    **prompt,
                    max_new_tokens=config["max_new_tokens"],
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
                completion_ids = generated_ids[0][prompt["input_ids"].shape[1]:]
                generated = tokenizer.decode(completion_ids, skip_special_tokens=True).strip()
                evaluated += 1
                if _normalise(generated) == _normalise(item["completion"]):
                    exact_matches += 1
                if _passes_checks(generated, item["completion"], item.get("checks", {})):
                    rubric_passes += 1
    finally:
        if original_cache is not None:
            model.config.use_cache = original_cache
    denominator = max(1, evaluated)
    return {
        "evaluated_examples": evaluated,
        "exact_match_count": exact_matches,
        "exact_match_percent": round(100.0 * exact_matches / denominator, 2),
        "rubric_pass_count": rubric_passes,
        "rubric_pass_rate_percent": round(100.0 * rubric_passes / denominator, 2),
        "evaluation_method": "greedy generation on the same held-out examples before and after fine-tuning",
    }


def _make_training_arguments(TrainingArguments, config, output_dir, bf16, *, cpu_mode=False):
    parameters = inspect.signature(TrainingArguments.__init__).parameters
    kwargs = {
        "output_dir": str(output_dir / "checkpoints"),
        "num_train_epochs": config["num_train_epochs"],
        "learning_rate": config["learning_rate"],
        "per_device_train_batch_size": config["per_device_train_batch_size"],
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": config["gradient_accumulation_steps"],
        "logging_steps": 5,
        "save_strategy": config["save_strategy"],
        "save_total_limit": 2,
        "save_steps": config["save_steps"],
        "fp16": False if cpu_mode else not bf16,
        "bf16": False if cpu_mode else bf16,
        "optim": "adamw_torch" if cpu_mode else "paged_adamw_8bit",
        "gradient_checkpointing": config["gradient_checkpointing"],
        "report_to": "none",
        "remove_unused_columns": False,
        "dataloader_num_workers": 0,
        "dataloader_pin_memory": not cpu_mode,
        "seed": config["seed"],
        "data_seed": config["seed"],
        "max_grad_norm": 0.3,
    }
    # Transformers versions differ: pass warmup_ratio only when supported.
    if "warmup_ratio" in parameters:
        kwargs["warmup_ratio"] = 0.03
    evaluation_key = "eval_strategy" if "eval_strategy" in parameters else "evaluation_strategy"
    kwargs[evaluation_key] = "epoch"
    if "gradient_checkpointing_kwargs" in parameters:
        kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    if "save_safetensors" in parameters:
        kwargs["save_safetensors"] = True
    return TrainingArguments(**kwargs)


def run_qlora_training(prepared):
    """Run one CUDA QLoRA or CPU LoRA job and save its adapter and evaluation report."""
    if sys.version_info < (3, 11):
        raise RuntimeError("Specialist training requires Python 3.11 or newer; normal MEI-QX runtime still supports Python 3.10.")

    try:
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            Trainer,
            TrainerCallback,
            TrainingArguments,
            set_seed,
        )
        from transformers.trainer_utils import get_last_checkpoint
    except ImportError as exc:
        raise RuntimeError(
            "Training dependencies are missing. Install MEI-QX with the matching extra: "
            "pip install -e '.[training-cpu]' for CPU LoRA or '.[training]' for CUDA QLoRA."
        ) from exc

    config = prepared["config"]
    training_method = config.get("training_method", "qlora")
    if training_method not in {"qlora", "lora_cpu"}:
        raise ValueError(f"Unsupported training method: {training_method}")
    cpu_mode = training_method == "lora_cpu"
    output_dir = Path(config["output_dir"]).expanduser().resolve()
    checkpoint_dir = output_dir / "checkpoints"
    resume_setting = config.get("resume_from_checkpoint", "auto")
    if resume_setting == "auto":
        resume_checkpoint = get_last_checkpoint(str(checkpoint_dir)) if checkpoint_dir.is_dir() else None
    else:
        resume_checkpoint = str(Path(resume_setting).expanduser().resolve())
        if not Path(resume_checkpoint).is_dir():
            raise ValueError(f"Resume checkpoint does not exist: {resume_checkpoint}")
    if output_dir.exists() and any(output_dir.iterdir()) and not resume_checkpoint:
        raise ValueError(
            f"Output directory is not empty and contains no resumable Trainer checkpoint: {output_dir}. "
            "Choose a new output_dir or restore the saved checkpoint artifact."
        )
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        raise RuntimeError("Distributed/multi-process training is disabled; MEI-QX trains one specialist model at a time.")

    if cpu_mode:
        if config["load_in_4bit"]:
            raise ValueError("CPU LoRA cannot use 4-bit bitsandbytes quantization; set load_in_4bit=false.")
        cpu_threads = config["cpu_num_threads"]
        torch.set_num_threads(cpu_threads)
        bf16 = False
        compute_dtype = torch.float32
        accelerator_name = f"CPU ({cpu_threads} PyTorch threads)"
        total_memory_gb = None
        free_memory_gb = None
        gpu_index = None
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("This configuration uses 4-bit QLoRA and requires CUDA. Select training_method='lora_cpu' for CPU LoRA.")
        from peft import prepare_model_for_kbit_training
        from transformers import BitsAndBytesConfig

        gpu_index = torch.cuda.current_device()
        accelerator_name = torch.cuda.get_device_name(gpu_index)
        total_memory_gb = torch.cuda.get_device_properties(gpu_index).total_memory / (1024 ** 3)
        free_bytes, _ = torch.cuda.mem_get_info(gpu_index)
        free_memory_gb = free_bytes / (1024 ** 3)
        if free_memory_gb < config["min_gpu_memory_gb"]:
            raise RuntimeError(
                f"GPU has {free_memory_gb:.1f} GiB free of {total_memory_gb:.1f} GiB total; "
                f"config requires at least {config['min_gpu_memory_gb']:.1f} GiB free. "
                "Close other GPU workloads or choose a smaller base model/configuration."
            )
        bf16 = bool(torch.cuda.is_bf16_supported())
        compute_dtype = torch.bfloat16 if bf16 else torch.float16

    lock_path = config["lock_file"]
    output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(config["seed"])
    started = time.time()
    dtype_name = "float32" if cpu_mode else ("bf16" if bf16 else "fp16")
    print(
        f"MEI-QX training: one model only | {accelerator_name} | "
        f"{dtype_name} compute"
        + (f" | {free_memory_gb:.1f} GiB GPU memory free" if not cpu_mode else "")
    )
    print(
        f"Dataset: {prepared['dataset_manifest']['train_examples']} train / "
        f"{prepared['dataset_manifest']['validation_examples']} validation examples"
    )

    with scheduler_lock(lock_path, timeout=0):
        tokenizer = AutoTokenizer.from_pretrained(
            config["base_model"],
            use_fast=True,
            trust_remote_code=False,
        )
        if tokenizer.eos_token_id is None:
            raise RuntimeError("Base model tokenizer must define an EOS token")
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"

        if cpu_mode:
            model = AutoModelForCausalLM.from_pretrained(
                config["base_model"],
                device_map={"": "cpu"},
                dtype=torch.float32,
                low_cpu_mem_usage=True,
                trust_remote_code=False,
            )
        else:
            quantization = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            )
            model = AutoModelForCausalLM.from_pretrained(
                config["base_model"],
                quantization_config=quantization,
                device_map={"": gpu_index},
                dtype=compute_dtype,
                trust_remote_code=False,
            )

        model.config.use_cache = True
        eval_examples = prepared["validation_examples"][: config["max_eval_samples"]]
        baseline = _generation_evaluation(model, tokenizer, eval_examples, config, torch)
        _write_json(output_dir / "evaluation_before.json", baseline)
        print(f"Baseline held-out rubric pass rate: {baseline['rubric_pass_rate_percent']}%")

        if not cpu_mode:
            model = prepare_model_for_kbit_training(
                model,
                use_gradient_checkpointing=config["gradient_checkpointing"],
            )
        elif config["gradient_checkpointing"] and hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

        adapter_config = LoraConfig(
            r=config["lora_r"],
            lora_alpha=config["lora_alpha"],
            lora_dropout=config["lora_dropout"],
            target_modules=config["lora_target_modules"],
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, adapter_config)
        model.config.use_cache = False
        model.print_trainable_parameters()

        train_dataset = _CausalLoraDataset(
            prepared["train_examples"], tokenizer, config["max_seq_length"]
        )
        validation_dataset = _CausalLoraDataset(
            eval_examples, tokenizer, config["max_seq_length"]
        )
        args = _make_training_arguments(
            TrainingArguments, config, output_dir, bf16, cpu_mode=cpu_mode
        )
        trainer_kwargs = {
            "model": model,
            "args": args,
            "train_dataset": train_dataset,
            "eval_dataset": validation_dataset,
            "data_collator": _CausalLoraCollator(tokenizer.pad_token_id),
        }
        trainer_parameters = inspect.signature(Trainer.__init__).parameters
        tokenizer_parameter = (
            "processing_class" if "processing_class" in trainer_parameters else "tokenizer"
        )
        trainer_kwargs[tokenizer_parameter] = tokenizer

        callbacks = []
        if config["time_budget_minutes"] > 0:
            class _TimeBudgetCallback(TrainerCallback):
                def __init__(self, budget_minutes):
                    self.budget_seconds = budget_minutes * 60
                    self.started_at = None
                    self.triggered = False

                def on_train_begin(self, args, state, control, **kwargs):
                    self.started_at = time.monotonic()
                    return control

                def on_step_end(self, args, state, control, **kwargs):
                    if (
                        self.started_at is not None
                        and not self.triggered
                        and time.monotonic() - self.started_at >= self.budget_seconds
                    ):
                        self.triggered = True
                        control.should_save = True
                        control.should_training_stop = True
                        print("MEI-QX time budget reached; saving a resumable checkpoint.")
                    return control

            time_budget_callback = _TimeBudgetCallback(config["time_budget_minutes"])
            callbacks.append(time_budget_callback)
        else:
            time_budget_callback = None

        trainer = Trainer(**trainer_kwargs, callbacks=callbacks)
        train_result = trainer.train(resume_from_checkpoint=resume_checkpoint)
        final_adapter = output_dir / "final_adapter"
        trainer.save_model(str(final_adapter))
        tokenizer.save_pretrained(final_adapter)

        model.config.use_cache = True
        after = _generation_evaluation(model, tokenizer, eval_examples, config, torch)
        _write_json(output_dir / "evaluation_after.json", after)

        global_step = int(trainer.state.global_step)
        planned_steps = int(trainer.state.max_steps)
        training_complete = global_step >= planned_steps
        latest_checkpoint = get_last_checkpoint(str(checkpoint_dir)) if checkpoint_dir.is_dir() else None
        report = {
            "schema_version": 1,
            "status": "training_completed" if training_complete else "checkpoint_saved_resume_available",
            "task_role": config["role"],
            "base_model": config["base_model"],
            "method": "CPU LoRA (float32)" if cpu_mode else "4-bit QLoRA",
            "dataset": prepared["dataset_manifest"],
            "hardware": {
                "device": "cpu" if cpu_mode else accelerator_name,
                "gpu_total_memory_gb": round(total_memory_gb, 2) if total_memory_gb is not None else None,
                "gpu_free_memory_before_load_gb": round(free_memory_gb, 2) if free_memory_gb is not None else None,
                "compute_dtype": dtype_name,
                "cpu_threads": config["cpu_num_threads"] if cpu_mode else None,
                "python": platform.python_version(),
                "torch": torch.__version__,
            },
            "training": {
                "epochs": config["num_train_epochs"],
                "global_step": global_step,
                "planned_steps": planned_steps,
                "save_strategy": config["save_strategy"],
                "resume_checkpoint_used": resume_checkpoint,
                "latest_checkpoint": latest_checkpoint,
                "learning_rate": config["learning_rate"],
                "lora_rank": config["lora_r"],
                "lora_alpha": config["lora_alpha"],
                "max_seq_length": config["max_seq_length"],
                "train_examples": len(train_dataset),
                "validation_examples": len(validation_dataset),
                "trainer_metrics": _json_safe(train_result.metrics),
            },
            "evaluation_before": baseline,
            "evaluation_after": after,
            "rubric_pass_rate_delta_percentage_points": round(
                after["rubric_pass_rate_percent"] - baseline["rubric_pass_rate_percent"], 2
            ),
            "adapter_path": str(final_adapter),
            "duration_seconds": round(time.time() - started, 2),
            "resume_available": bool(latest_checkpoint),
            "limitations": [
                "A held-out exact-match/rubric score is only as useful as its evaluation examples and checks.",
                "The ten-example starter dataset is only a smoke test; it is not enough to establish coding quality.",
                "CPU LoRA is slower than GPU QLoRA and uses full-precision base weights.",
                "The base model weights are not modified; the output is a LoRA adapter.",
            ],
        }
        _write_json(output_dir / "training_report.json", report)
        _write_json(output_dir / "training_config_used.json", config)
        print(json.dumps({
            "status": report["status"],
            "global_step": global_step,
            "planned_steps": planned_steps,
            "latest_checkpoint": latest_checkpoint,
            "method": report["method"],
            "adapter_path": report["adapter_path"],
            "before_rubric_pass_rate": baseline["rubric_pass_rate_percent"],
            "after_rubric_pass_rate": after["rubric_pass_rate_percent"],
            "delta_percentage_points": report["rubric_pass_rate_delta_percentage_points"],
            "report_path": str(output_dir / "training_report.json"),
        }, indent=2))
        return report
