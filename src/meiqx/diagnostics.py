"""Read-only environment and model-profile diagnostics."""

import os
import platform
import shutil
from pathlib import Path

from .context import context_memory_requirement, resolve_context_tokens
from .memory import available_memory_mb


def _executable_available(value):
    if not isinstance(value, str) or not value:
        return False
    expanded = os.path.expanduser(value)
    if os.path.isabs(expanded) or os.sep in expanded:
        path = Path(expanded)
        return path.is_file() and (os.name == "nt" or os.access(path, os.X_OK))
    return shutil.which(expanded) is not None


def model_profiles(config):
    """Return a compact, JSON-serializable summary of configured specialists."""
    models = config.get("models", {})
    if not isinstance(models, dict):
        raise ValueError("models must be an object keyed by model id")

    profiles = []
    for model_id, spec in sorted(models.items()):
        if not isinstance(spec, dict):
            profiles.append({"id": model_id, "valid": False, "error": "profile must be an object"})
            continue

        profile = {
            "id": model_id,
            "backend": spec.get("backend", "custom"),
            "roles": spec.get("roles", []),
            "model_path": spec.get("model_path"),
        }
        try:
            context = resolve_context_tokens(spec)
            profile["default_context_tokens"] = context
            profile["max_context_tokens"] = spec.get("max_context_tokens", context)
            profile["estimated_required_mb"] = context_memory_requirement(
                spec, context, int(config.get("min_free_mb", 700))
            )
            profile["valid"] = True
        except (TypeError, ValueError) as exc:
            profile["valid"] = False
            profile["error"] = str(exc)
        profiles.append(profile)

    return profiles


def doctor(config):
    """Inspect model profiles without starting model or worker processes."""
    available_mb = available_memory_mb()
    models = config.get("models", {})
    if not isinstance(models, dict):
        return {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "available_memory_mb": available_mb,
            "error": "models must be an object keyed by model id",
            "models": [],
        }

    report = []
    fallback_minimum = int(config.get("min_free_mb", 700))

    for model_id, spec in sorted(models.items()):
        issues = []
        if not isinstance(spec, dict):
            report.append({
                "id": model_id,
                "ready": False,
                "issues": ["model profile must be an object"],
            })
            continue

        command = spec.get("command")
        worker_found = (
            isinstance(command, list)
            and bool(command)
            and all(isinstance(item, str) for item in command)
            and _executable_available(command[0])
        )
        if not worker_found:
            issues.append("worker command is missing or its executable cannot be found")

        backend = spec.get("backend", "custom")
        server_found = None
        model_file_found = None
        if backend == "llama.cpp":
            server_found = _executable_available(spec.get("llama_server", "llama-server"))
            if not server_found:
                issues.append("llama-server executable was not found")
            model_path = spec.get("model_path")
            model_file_found = bool(
                isinstance(model_path, str) and Path(model_path).expanduser().is_file()
            )
            if not model_file_found:
                issues.append("GGUF model_path does not point to an existing file")

        try:
            context_tokens = resolve_context_tokens(spec)
            required_mb = context_memory_requirement(
                spec, context_tokens, fallback_minimum
            )
            memory_fit = None if available_mb is None else available_mb >= required_mb
            if memory_fit is False:
                issues.append(
                    f"estimated RAM requirement is {required_mb} MB, "
                    f"but only {available_mb} MB is available"
                )
            elif memory_fit is None:
                issues.append("available RAM could not be determined; memory fit is unverified")
        except (TypeError, ValueError) as exc:
            context_tokens = None
            required_mb = None
            memory_fit = False
            issues.append(f"invalid context/RAM configuration: {exc}")

        report.append({
            "id": model_id,
            "backend": backend,
            "worker_executable_found": worker_found,
            "llama_server_found": server_found,
            "model_file_found": model_file_found,
            "default_context_tokens": context_tokens,
            "estimated_required_mb": required_mb,
            "available_memory_mb": available_mb,
            "memory_fit": memory_fit,
            "ready": not issues and memory_fit is True,
            "issues": issues,
        })

    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "available_memory_mb": available_mb,
        "model_count": len(report),
        "ready_model_count": sum(1 for item in report if item.get("ready")),
        "models": report,
        "note": "Read-only checks only; no model is downloaded or started.",
    }
