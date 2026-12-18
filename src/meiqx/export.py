"""Export a trained PEFT LoRA adapter into a quantized llama.cpp GGUF.

This module keeps ML imports inside the actual export function. Validation and
dry-run work with the Python standard library only.
"""

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


_ALLOWED_QUANTIZATIONS = {"Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"}
_ROLE_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_MAX_CONFIG_BYTES = 1024 * 1024


def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def available_ram_gb():
    """Return Linux MemAvailable in GiB, or None when it cannot be measured."""
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return None
    try:
        for line in meminfo.read_text(encoding="ascii").splitlines():
            if line.startswith("MemAvailable:"):
                kib = int(line.split()[1])
                return kib / (1024 * 1024)
    except (OSError, ValueError, IndexError):
        return None
    return None


def estimate_kv_cache_mb_per_1k(config):
    """Estimate FP16 key+value cache size per 1,000 tokens from model config."""
    if not isinstance(config, dict):
        raise ValueError("Merged model config must be a JSON object")

    layers = config.get("num_hidden_layers", config.get("n_layer"))
    attention_heads = config.get("num_attention_heads", config.get("n_head"))
    kv_heads = config.get("num_key_value_heads", attention_heads)
    hidden_size = config.get("hidden_size", config.get("n_embd"))
    head_dim = config.get("head_dim")

    for name, value in (
        ("num_hidden_layers", layers),
        ("num_attention_heads", attention_heads),
        ("num_key_value_heads", kv_heads),
    ):
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"Cannot estimate KV cache: model config needs a positive {name}")

    if head_dim is None:
        if not isinstance(hidden_size, int) or isinstance(hidden_size, bool) or hidden_size <= 0:
            raise ValueError("Cannot estimate KV cache: model config needs hidden_size or head_dim")
        if hidden_size % attention_heads != 0:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        head_dim = hidden_size // attention_heads

    if not isinstance(head_dim, int) or isinstance(head_dim, bool) or head_dim <= 0:
        raise ValueError("head_dim must be a positive integer")

    # 2 (keys + values) * layers * KV heads * head dimension * 2 bytes (FP16).
    bytes_per_token = 2 * layers * kv_heads * head_dim * 2
    return round(bytes_per_token * 1000 / (1024 * 1024), 3)


def _load_adapter_metadata(adapter_dir):
    path = Path(adapter_dir).expanduser().resolve()
    if not path.is_dir():
        raise ValueError(f"Adapter directory does not exist: {path}")

    config_path = path / "adapter_config.json"
    if not config_path.is_file():
        raise ValueError(f"Missing PEFT adapter metadata: {config_path}")
    try:
        if config_path.stat().st_size > _MAX_CONFIG_BYTES:
            raise ValueError("adapter_config.json is unexpectedly large")
        metadata = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read adapter metadata: {exc}") from exc

    if not isinstance(metadata, dict):
        raise ValueError("adapter_config.json must contain a JSON object")
    peft_type = metadata.get("peft_type")
    if not isinstance(peft_type, str) or peft_type.upper() != "LORA":
        raise ValueError("This exporter supports PEFT LoRA adapters only")
    base_model = metadata.get("base_model_name_or_path")
    if not isinstance(base_model, str) or not base_model.strip():
        raise ValueError("Adapter metadata has no base_model_name_or_path")
    weights_path = path / "adapter_model.safetensors"
    if not weights_path.is_file() or weights_path.stat().st_size <= 0:
        raise ValueError("Missing or empty adapter_model.safetensors; only safe-tensors adapters are accepted")

    return {
        "adapter_dir": str(path),
        "adapter_metadata": metadata,
        "base_model": base_model.strip(),
        "adapter_weights_path": str(weights_path),
        "adapter_sha256": sha256_file(weights_path),
    }


def validate_export_config(raw):
    if not isinstance(raw, dict):
        raise ValueError("Export config must be a JSON object")
    allowed = {
        "adapter_dir", "llama_cpp_dir", "output_dir", "role",
        "quantization", "runtime_overhead_mb", "memory_reserve_mb",
        "min_free_ram_gb", "default_context_tokens", "threads",
        "gpu_layers", "timeout_seconds", "keep_intermediates",
        "llama_server",
    }
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"Unsupported export config keys: {sorted(unknown)}")

    config = {
        "runtime_overhead_mb": 768,
        "memory_reserve_mb": 512,
        "min_free_ram_gb": 10.0,
        "default_context_tokens": 2048,
        "threads": 4,
        "gpu_layers": 0,
        "timeout_seconds": 10800,
        "keep_intermediates": False,
        "quantization": "Q4_K_M",
        "llama_server": "llama-server",
        **raw,
    }
    for key in ("adapter_dir", "llama_cpp_dir", "output_dir", "role"):
        value = config.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} must be a non-empty string")
        config[key] = value.strip()

    if not _ROLE_PATTERN.fullmatch(config["role"]):
        raise ValueError("role must be a simple identifier")
    if not isinstance(config["quantization"], str) or config["quantization"] not in _ALLOWED_QUANTIZATIONS:
        raise ValueError(f"quantization must be one of: {', '.join(sorted(_ALLOWED_QUANTIZATIONS))}")
    for key in ("runtime_overhead_mb", "memory_reserve_mb", "threads", "timeout_seconds", "default_context_tokens"):
        value = config[key]
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if (
        not isinstance(config["gpu_layers"], int)
        or isinstance(config["gpu_layers"], bool)
        or config["gpu_layers"] < 0
    ):
        raise ValueError("gpu_layers must be a non-negative integer")
    if (
        not isinstance(config["min_free_ram_gb"], (int, float))
        or isinstance(config["min_free_ram_gb"], bool)
        or not math.isfinite(config["min_free_ram_gb"])
        or config["min_free_ram_gb"] <= 0
    ):
        raise ValueError("min_free_ram_gb must be a finite positive number")
    if not isinstance(config["keep_intermediates"], bool):
        raise ValueError("keep_intermediates must be a boolean")
    if not isinstance(config["llama_server"], str) or not config["llama_server"].strip():
        raise ValueError("llama_server must be a non-empty string")
    config["llama_server"] = config["llama_server"].strip()
    config["min_free_ram_gb"] = float(config["min_free_ram_gb"])
    return config


def prepare_export(config_path):
    path = Path(config_path).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"Export config does not exist: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read export config {path}: {exc}") from exc
    config = validate_export_config(raw)

    for key in ("adapter_dir", "llama_cpp_dir", "output_dir"):
        candidate = Path(config[key]).expanduser()
        if not candidate.is_absolute():
            candidate = path.parent / candidate
        config[key] = str(candidate.resolve())

    adapter = _load_adapter_metadata(config["adapter_dir"])
    llama_cpp_dir = Path(config["llama_cpp_dir"])
    converter = llama_cpp_dir / "convert_hf_to_gguf.py"
    quantizer_candidates = (
        llama_cpp_dir / "build" / "bin" / "llama-quantize",
        llama_cpp_dir / "build" / "bin" / "Release" / "llama-quantize",
    )
    quantizer = next((candidate for candidate in quantizer_candidates if candidate.is_file()), None)
    if not converter.is_file():
        raise ValueError(f"Missing llama.cpp converter script: {converter}")
    if quantizer is None:
        raise ValueError(
            "Missing llama-quantize executable. Build it with "
            "cmake --build build --config Release --target llama-quantize -j 2."
        )

    output_dir = Path(config["output_dir"])
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(
            f"Output directory is not empty: {output_dir}. Choose a new output_dir to protect existing models."
        )

    base_name = Path(adapter["adapter_dir"]).name or "specialist"
    model_id = re.sub(r"[^A-Za-z0-9_.-]+", "-", f"{config['role']}-{base_name}").strip("-")
    output_name = f"{model_id}-{config['quantization']}.gguf"
    return {
        "config_path": str(path),
        "config": config,
        "adapter": adapter,
        "converter": str(converter.resolve()),
        "quantizer": str(quantizer.resolve()),
        "model_id": model_id,
        "output_path": str((output_dir / output_name).resolve()),
    }


def export_dry_run_report(prepared, free_ram_gb=None):
    config = prepared["config"]
    if free_ram_gb is None:
        free_ram_gb = available_ram_gb()
    return {
        "status": "preflight_passed",
        "model_id": prepared["model_id"],
        "role": config["role"],
        "base_model": prepared["adapter"]["base_model"],
        "adapter_dir": prepared["adapter"]["adapter_dir"],
        "adapter_sha256": prepared["adapter"]["adapter_sha256"],
        "quantization": config["quantization"],
        "output_path": prepared["output_path"],
        "available_ram_gb": None if free_ram_gb is None else round(free_ram_gb, 2),
        "minimum_free_ram_gb": config["min_free_ram_gb"],
        "tools": {
            "converter": prepared["converter"],
            "quantizer": prepared["quantizer"],
        },
        "steps": [
            "Load the base model on CPU in FP16 with remote code disabled.",
            "Load the LoRA adapter and merge it into the base weights.",
            "Convert the merged Hugging Face model to an F16 GGUF.",
            f"Quantize the F16 GGUF to {config['quantization']}.",
            "Write a MEI-QX llama.cpp model profile and SHA-256 manifest.",
        ],
        "safety": {
            "models_loaded_at_once": 1,
            "training_is_not_repeated": True,
            "automatic_hub_upload": False,
            "existing_output_overwrite": False,
            "only_safetensors_adapter_weights": True,
        },
        "warning": (
            "The generated runtime overhead is a conservative estimate. "
            "Benchmark the GGUF on the target Android device and update the profile from measured telemetry."
        ),
    }


def _write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _tail(path, limit=5000):
    try:
        with Path(path).open("rb") as stream:
            stream.seek(0, os.SEEK_END)
            end = stream.tell()
            stream.seek(max(0, end - limit))
            return stream.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def _run_logged(command, log_path, timeout_seconds):
    with Path(log_path).open("wb") as log:
        try:
            subprocess.run(
                command,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                shell=False,
                check=True,
                timeout=timeout_seconds,
            )
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(
                f"Command timed out after {timeout_seconds} seconds: {command[0]}\n{_tail(log_path)}"
            ) from exc
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(
                f"Command failed with exit code {exc.returncode}: {command[0]}\n{_tail(log_path)}"
            ) from exc


def _model_profile(config, model_config, output_path, file_size_bytes, model_id, adapter_sha256):
    if not isinstance(model_config, dict):
        raise ValueError("Merged model config must be a JSON object")
    max_context = model_config.get(
        "max_position_embeddings",
        model_config.get("max_seq_len", model_config.get("n_ctx")),
    )
    if not isinstance(max_context, int) or isinstance(max_context, bool) or max_context <= 0:
        raise ValueError(
            "Cannot build a safe MEI-QX profile: base model config has no supported context limit"
        )
    kv_rate = estimate_kv_cache_mb_per_1k(model_config)
    weights_mb = math.ceil(file_size_bytes / (1024 * 1024))
    default_context = min(config["default_context_tokens"], max_context)
    min_context = min(256, default_context)
    profile = {
        "command": ["python", "-m", "meiqx.workers.llama_cpp_worker"],
        "backend": "llama.cpp",
        "architecture": model_config.get("model_type"),
        "roles": [config["role"]],
        "llama_server": config["llama_server"],
        "model_path": str(Path(output_path).resolve()),
        "default_context_tokens": default_context,
        "max_context_tokens": max_context,
        "min_context_tokens": min_context,
        "model_weights_mb": weights_mb,
        "runtime_overhead_mb": config["runtime_overhead_mb"],
        "kv_cache_mb_per_1k_tokens": kv_rate,
        "memory_reserve_mb": config["memory_reserve_mb"],
        "gpu_layers": config["gpu_layers"],
        "threads": config["threads"],
        "quantization": config["quantization"],
        "model_version": adapter_sha256[:16],
        "adaptive_context": {
            "enabled": True,
            "adapt_explicit_requests": True,
            "step_tokens": 256,
            "max_downshift_fraction": 0.75,
            "memory_margin_mb": 512,
            "history_limit": 10,
        },
    }
    return profile


def run_adapter_export(prepared):
    """Merge a trained adapter and produce an actual llama.cpp GGUF quant."""
    config = prepared["config"]
    free_ram = available_ram_gb()
    if free_ram is not None and free_ram < config["min_free_ram_gb"]:
        raise RuntimeError(
            f"Only {free_ram:.1f} GiB RAM is available; export requires at least "
            f"{config['min_free_ram_gb']:.1f} GiB free. Close other workloads or use a larger machine."
        )

    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Export dependencies are missing. Install MEI-QX with: pip install -e '.[training]'"
        ) from exc

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise ValueError(f"Output directory became non-empty after validation: {output_dir}")

    work_dir = Path(tempfile.mkdtemp(prefix=".meiqx-export-", dir=output_dir))
    keep_intermediates = config["keep_intermediates"]
    try:
        merged_dir = work_dir / "merged-hf"
        f16_gguf = work_dir / "model-f16.gguf"
        quantized_tmp = work_dir / Path(prepared["output_path"]).name

        base_model = AutoModelForCausalLM.from_pretrained(
            prepared["adapter"]["base_model"],
            dtype=torch.float16,
            device_map={"": "cpu"},
            low_cpu_mem_usage=True,
            trust_remote_code=False,
        )
        adapter_model = PeftModel.from_pretrained(
            base_model,
            prepared["adapter"]["adapter_dir"],
            is_trainable=False,
        )
        merged_model = adapter_model.merge_and_unload(safe_merge=True)
        merged_model.save_pretrained(
            merged_dir,
            safe_serialization=True,
            max_shard_size="2GB",
        )
        tokenizer = AutoTokenizer.from_pretrained(
            prepared["adapter"]["base_model"],
            use_fast=True,
            trust_remote_code=False,
        )
        tokenizer.save_pretrained(merged_dir)

        del merged_model, adapter_model, base_model, tokenizer
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        converter_log = work_dir / "converter.log"
        converter_command = [
            sys.executable,
            prepared["converter"],
            "--outfile",
            str(f16_gguf),
            "--outtype",
            "f16",
            str(merged_dir),
        ]
        _run_logged(converter_command, converter_log, config["timeout_seconds"])
        if not f16_gguf.is_file() or f16_gguf.stat().st_size <= 0:
            raise RuntimeError("llama.cpp converter finished without creating a non-empty F16 GGUF")

        quantizer_log = work_dir / "quantizer.log"
        quantizer_command = [
            prepared["quantizer"],
            str(f16_gguf),
            str(quantized_tmp),
            config["quantization"],
        ]
        _run_logged(quantizer_command, quantizer_log, config["timeout_seconds"])
        if not quantized_tmp.is_file() or quantized_tmp.stat().st_size <= 0:
            raise RuntimeError("llama-quantize finished without creating a non-empty quantized GGUF")

        merged_config_path = merged_dir / "config.json"
        model_config = json.loads(merged_config_path.read_text(encoding="utf-8"))
        final_path = Path(prepared["output_path"])
        size_bytes = quantized_tmp.stat().st_size
        adapter_hash = prepared["adapter"]["adapter_sha256"]
        profile = _model_profile(
            config, model_config, final_path, size_bytes,
            prepared["model_id"], adapter_hash,
        )
        gguf_hash = sha256_file(quantized_tmp)
        shutil.move(str(quantized_tmp), final_path)
        model_manifest = {
            "schema_version": 1,
            "status": "gguf_export_completed",
            "model_id": prepared["model_id"],
            "role": config["role"],
            "base_model": prepared["adapter"]["base_model"],
            "adapter_sha256": adapter_hash,
            "gguf_path": str(final_path.resolve()),
            "gguf_sha256": gguf_hash,
            "gguf_size_bytes": size_bytes,
            "gguf_size_mb": round(size_bytes / (1024 * 1024), 2),
            "quantization": config["quantization"],
            "conversion": {
                "format": "GGUF",
                "intermediate_format": "F16",
                "merge_device": "CPU",
                "remote_code_enabled": False,
            },
            "meiqx_model_profile": profile,
            "limitations": [
                "The runtime overhead field is an estimate until measured on the target device.",
                "KV-cache sizing assumes FP16 K/V cache; change the profile if a different cache type is configured.",
                "Run a task benchmark on the target device before allowing benchmark-calibrated routing to prefer this model.",
            ],
        }
        _write_json(output_dir / "model-manifest.json", model_manifest)
        _write_json(output_dir / "meiqx-model-profile.json", profile)
        summary = {
            "status": "gguf_export_completed",
            "gguf_path": str(final_path.resolve()),
            "gguf_size_mb": model_manifest["gguf_size_mb"],
            "quantization": config["quantization"],
            "profile_path": str((output_dir / "meiqx-model-profile.json").resolve()),
            "manifest_path": str((output_dir / "model-manifest.json").resolve()),
        }
        _write_json(output_dir / "export-report.json", summary)
        print(json.dumps(summary, indent=2))
        return model_manifest
    finally:
        if keep_intermediates:
            preserved = output_dir / "intermediates"
            if preserved.exists():
                raise RuntimeError(f"Cannot preserve intermediates; directory already exists: {preserved}")
            shutil.move(str(work_dir), preserved)
        else:
            shutil.rmtree(work_dir, ignore_errors=True)
