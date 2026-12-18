"""Single-worker scheduler with cross-process execution and runtime telemetry."""

import json
import math
import os
import signal
import shutil
import subprocess
import time
import uuid
from pathlib import Path

from .adaptive import model_profile_fingerprint, plan_context_tokens
from .calibration import benchmark_environment, calibrate_candidates
from .catalog import recommend_models
from .locking import scheduler_lock
from .memory import available_memory_mb, require_memory
from .state import TaskStore
from .telemetry import RuntimeSampler


def _executable_available(value):
    if not isinstance(value, str) or not value:
        return False
    expanded = os.path.expanduser(value)
    if os.path.isabs(expanded) or os.sep in expanded:
        path = Path(expanded)
        return path.is_file() and (os.name == "nt" or os.access(path, os.X_OK))
    return shutil.which(expanded) is not None


def _profile_runtime_issue(spec):
    """Return why a configured worker cannot currently be launched, if any."""
    command = spec.get("command")
    if (
        not isinstance(command, list)
        or not command
        or not all(isinstance(item, str) for item in command)
        or not _executable_available(command[0])
    ):
        return "worker command or executable is unavailable"

    if spec.get("backend") == "llama.cpp":
        server = spec.get("llama_server", "llama-server")
        if not _executable_available(server):
            return "llama-server executable is unavailable"
        model_path = spec.get("model_path")
        if not isinstance(model_path, str) or not Path(model_path).expanduser().is_file():
            return "GGUF model file is unavailable"
    return None


def _stop_worker(process):
    """Stop the worker and its child process group when possible."""
    if process.poll() is not None:
        return

    if os.name != "nt":
        try:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=2)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    else:
        process.terminate()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()

    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass


class Scheduler:
    """Execute queued tasks one at a time across all MEI-QX processes."""

    def __init__(self, config):
        self.config = config
        self.store = TaskStore(config.get("database", "data/meiqx.sqlite3"))
        self.lock_path = str(
            Path(config.get("lock_file", "data/scheduler.lock")).expanduser().resolve()
        )
        self.min_free_mb = int(config.get("min_free_mb", 700))
        self.default_timeout = int(config.get("timeout_seconds", 600))
        self.lock_timeout_seconds = float(
            config.get("scheduler_lock_timeout_seconds", 0.0)
        )
        self.memory_sample_interval_seconds = float(
            config.get("memory_sample_interval_seconds", 0.5)
        )
        if not math.isfinite(self.lock_timeout_seconds) or self.lock_timeout_seconds < 0:
            raise ValueError(
                "scheduler_lock_timeout_seconds must be a finite non-negative number"
            )
        if (
            not math.isfinite(self.memory_sample_interval_seconds)
            or not 0.05 <= self.memory_sample_interval_seconds <= 10
        ):
            raise ValueError(
                "memory_sample_interval_seconds must be between 0.05 and 10"
            )

        self.models = config.get("models", {})
        if not isinstance(self.models, dict):
            raise ValueError("models must be an object keyed by model id")
        self.last_execution_metrics = None

    def submit(self, model, payload, task_id=None, context_tokens=None):
        if model not in self.models:
            raise ValueError(f"Unknown model id: {model}")
        task_id = task_id or str(uuid.uuid4())
        if context_tokens is not None and (
            not isinstance(context_tokens, int)
            or isinstance(context_tokens, bool)
            or context_tokens <= 0
        ):
            raise ValueError("context_tokens must be a positive integer")
        self.store.enqueue(
            task_id,
            model,
            {
                "_meiqx_context_tokens": context_tokens,
                "_meiqx_user_payload": payload,
            },
        )
        return task_id

    def run(self, max_tasks=None):
        if max_tasks is not None and (
            not isinstance(max_tasks, int)
            or isinstance(max_tasks, bool)
            or max_tasks < 0
        ):
            raise ValueError("max_tasks must be a non-negative integer or None")

        processed = 0
        # Hold the cross-process lock for the complete queue drain.
        with scheduler_lock(self.lock_path, timeout=self.lock_timeout_seconds):
            self.store.recover_interrupted()
            while max_tasks is None or processed < max_tasks:
                task = self.store.next_queued()
                if task is None:
                    break

                self.store.set_status(task["id"], "running")
                self.last_execution_metrics = None
                try:
                    result = self._execute(task)
                except Exception as exc:
                    self.store.set_status(
                        task["id"],
                        "failed",
                        error=f"{type(exc).__name__}: {exc}",
                        metrics=self.last_execution_metrics,
                    )
                else:
                    self.store.set_status(
                        task["id"],
                        "completed",
                        result=result,
                        metrics=self.last_execution_metrics,
                    )
                processed += 1

        return processed

    def _execute(self, task):
        started = time.monotonic()
        sampler = RuntimeSampler(self.memory_sample_interval_seconds)
        context_info = {}
        try:
            return self._execute_worker(task, sampler, context_info)
        finally:
            metrics = sampler.as_dict(time.monotonic() - started)
            metrics.update(context_info)
            self.last_execution_metrics = metrics

    def _model_memory_history(self, model_id, model_spec):
        settings = model_spec.get("adaptive_context", {})
        if not isinstance(settings, dict) or settings.get("enabled") is not True:
            return []
        limit = settings.get("history_limit", 10)
        if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
            limit = 10
        fingerprint = model_profile_fingerprint(model_id, model_spec)
        return self.store.recent_model_metrics(
            model_id, fingerprint, min(limit, 100)
        )

    def context_plan(self, model_id, context_tokens=None):
        """Return a read-only memory-aware context recommendation for a model."""
        if model_id not in self.models:
            raise ValueError(f"Unknown model id: {model_id}")
        spec = self.models[model_id]
        if not isinstance(spec, dict):
            raise ValueError(f"Model profile must be an object: {model_id}")
        history = self._model_memory_history(model_id, spec)
        return plan_context_tokens(
            model_id,
            spec,
            requested_context_tokens=context_tokens,
            available_memory_mb=available_memory_mb(),
            fallback_min_free_mb=self.min_free_mb,
            history=history,
        )

    def recommend_for_role(
        self,
        role,
        context_tokens=None,
        benchmark_aware=False,
        minimum_benchmark_samples=3,
        benchmark_history_limit=5,
        available_memory_override=None,
    ):
        """Return runnable role candidates, optionally enriched with calibration."""
        if available_memory_override is not None and (
            not isinstance(available_memory_override, int)
            or isinstance(available_memory_override, bool)
            or available_memory_override < 0
        ):
            raise ValueError("available_memory_override must be a non-negative integer")
        memory = (
            available_memory_override
            if available_memory_override is not None
            else available_memory_mb()
        )
        report = recommend_models(
            self.models,
            role=role,
            available_memory_mb=memory,
            context_tokens=context_tokens,
            fallback_min_free_mb=self.min_free_mb,
            include_ineligible=True,
        )

        runnable_ids = []
        for item in report["models"]:
            item["runnable"] = False
            if not item["eligible"]:
                continue
            issue = _profile_runtime_issue(self.models[item["model"]])
            if issue is not None:
                item["eligible"] = False
                item["status"] = "runtime_unavailable"
                item["reasons"].append(issue)
                continue
            item["runnable"] = True
            runnable_ids.append(item["model"])

        report["eligible_count"] = len(runnable_ids)
        report["runnable_count"] = len(runnable_ids)
        report["memory_source"] = (
            "command_line_override"
            if available_memory_override is not None
            else "host_and_cgroup_detection"
        )

        if benchmark_aware:
            hardware_profile = self.config.get("hardware_profile")
            environment = benchmark_environment(hardware_profile)
            history = self.store.benchmark_history(
                models=runnable_ids,
                limit=500,
            )
            comparison = calibrate_candidates(
                report["models"],
                self.models,
                history,
                environment["fingerprint"],
                requested_context_tokens=context_tokens,
                hardware_profile=hardware_profile,
                minimum_scored_samples=minimum_benchmark_samples,
                history_limit=benchmark_history_limit,
            )
            report["benchmark_comparison"] = comparison
            if comparison.get("status") == "calibrated_comparison":
                rank = {
                    model_id: index
                    for index, model_id in enumerate(comparison["ranking"])
                }
                report["models"].sort(key=lambda item: (
                    0 if item.get("model") in rank else 1,
                    rank.get(item.get("model"), 10_000),
                    item.get("estimated_required_mb")
                    if isinstance(item.get("estimated_required_mb"), int)
                    else float("inf"),
                    str(item.get("model", "")).casefold(),
                ))
            else:
                report["benchmark_fallback"] = (
                    "No complete, comparable calibration exists for every runnable "
                    "candidate. Resource ordering is retained."
                )
        else:
            report["benchmark_comparison"] = {
                "status": "not_requested",
                "reason": "Use benchmark_aware=True to include compatible benchmark history.",
            }

        return report

    def select_model_for_role(
        self,
        role,
        context_tokens=None,
        selection_policy="resource",
        minimum_benchmark_samples=3,
        benchmark_history_limit=5,
    ):
        """Select one runnable specialist without weakening the memory gate.

        Policies:
        - resource: smallest configured memory estimate among runnable candidates.
        - benchmark: require comparable, sufficiently sampled benchmark history.
        - benchmark_or_resource: use compatible benchmark quality where complete,
          otherwise explicitly fall back to the resource-only ordering.
        """
        allowed_policies = {"resource", "benchmark", "benchmark_or_resource"}
        if selection_policy not in allowed_policies:
            raise ValueError(
                "selection_policy must be resource, benchmark, or benchmark_or_resource"
            )

        report = self.recommend_for_role(
            role,
            context_tokens,
            benchmark_aware=selection_policy != "resource",
            minimum_benchmark_samples=minimum_benchmark_samples,
            benchmark_history_limit=benchmark_history_limit,
        )
        eligible = [
            item for item in report["models"]
            if item.get("eligible") and item.get("runnable")
        ]
        if not eligible:
            reasons = []
            for item in report["models"]:
                if item.get("role_match") or item.get("status") in {
                    "memory_unknown", "runtime_unavailable"
                }:
                    reason = "; ".join(item.get("reasons", []))
                    reasons.append(f'{item["model"]} ({item["status"]}): {reason}')
            detail = " | ".join(reasons[:5]) or "no configured model declares this role"
            raise MemoryError(
                f"No verified runnable model for role {role!r}: {detail}"
            )

        comparison = report.get("benchmark_comparison", {})
        benchmark_used = (
            selection_policy != "resource"
            and comparison.get("status") == "calibrated_comparison"
        )
        if selection_policy == "benchmark" and not benchmark_used:
            raise MemoryError(
                "Benchmark selection requires comparable, sufficiently sampled results: "
                + comparison.get("reason", "calibration unavailable")
            )

        selected_model = (
            comparison["recommended_model"]
            if benchmark_used
            else eligible[0]["model"]
        )
        selected = next(item for item in eligible if item["model"] == selected_model)
        return {
            "model": selected["model"],
            "role": role,
            "context_tokens": selected["context_tokens"],
            "estimated_required_mb": selected["estimated_required_mb"],
            "available_memory_mb": selected["available_memory_mb"],
            "selection_policy": (
                "benchmark_score_then_pass_rate_then_latency_then_memory"
                if benchmark_used
                else "lowest_estimated_memory_among_eligible"
            ),
            "benchmark_selection_requested": selection_policy,
            "benchmark_used": benchmark_used,
            "benchmark_calibration": selected.get("benchmark_calibration"),
            "benchmark_comparison": comparison if selection_policy != "resource" else None,
            "reason": (
                "highest rubric score in the shared compatible benchmark group"
                if benchmark_used
                else (
                    "benchmark evidence incomplete; explicitly fell back to resource ordering"
                    if selection_policy == "benchmark_or_resource"
                    else "role matched and configured memory estimate fits current available RAM"
                )
            ),
        }

    def _execute_worker(self, task, sampler, context_info=None):
        # Capture the pre-load memory baseline, including tasks rejected by
        # the memory preflight before a worker process is created.
        sampler.sample()
        spec = self.models[task["model"]]
        command = spec.get("command")
        if (
            not isinstance(command, list)
            or not command
            or not all(isinstance(item, str) for item in command)
        ):
            raise ValueError("Model command must be a non-empty string array")

        saved = task["payload"]
        if not isinstance(saved, dict) or "_meiqx_user_payload" not in saved:
            raise ValueError("Invalid queued task payload")

        requested_context_tokens = saved.get("_meiqx_context_tokens")
        history = self._model_memory_history(task["model"], spec)
        plan = plan_context_tokens(
            task["model"],
            spec,
            requested_context_tokens=requested_context_tokens,
            available_memory_mb=available_memory_mb(),
            fallback_min_free_mb=self.min_free_mb,
            history=history,
        )
        context_tokens = plan["selected_context_tokens"]
        required_memory = plan["required_memory_mb"]
        if context_info is not None:
            context_info.update(plan)
            context_info["context_tokens"] = context_tokens
        require_memory(required_memory)

        timeout = int(spec.get("timeout_seconds", self.default_timeout))
        if timeout <= 0:
            raise ValueError("Worker timeout_seconds must be positive")

        request = {
            "task_id": task["id"],
            "input": saved["_meiqx_user_payload"],
            "context_tokens": context_tokens,
            "model_config": {
                key: value
                for key, value in spec.items()
                if key not in ("command", "timeout_seconds", "min_free_mb")
            },
        }

        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            shell=False,
            start_new_session=(os.name != "nt"),
        )
        deadline = time.monotonic() + timeout
        pending_input = json.dumps(request)
        sampler.sample(process.pid)

        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(command, timeout)
                try:
                    stdout, stderr = process.communicate(
                        pending_input,
                        timeout=min(self.memory_sample_interval_seconds, remaining),
                    )
                    break
                except subprocess.TimeoutExpired:
                    pending_input = None
                    sampler.sample(process.pid)
                    if time.monotonic() >= deadline:
                        raise subprocess.TimeoutExpired(command, timeout)
        except subprocess.TimeoutExpired as exc:
            sampler.sample(process.pid)
            _stop_worker(process)
            try:
                process.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            raise TimeoutError(f"Worker exceeded {timeout} seconds") from exc
        except BaseException:
            sampler.sample(process.pid)
            _stop_worker(process)
            raise
        finally:
            sampler.sample(process.pid)

        if process.returncode:
            raise RuntimeError(
                f"Worker exited {process.returncode}: {stderr[-2000:]}"
            )
        try:
            response = json.loads(stdout)
        except json.JSONDecodeError as exc:
            raise ValueError("Worker stdout must be one JSON value") from exc
        if (
            not isinstance(response, dict)
            or response.get("ok") is not True
            or "output" not in response
        ):
            raise ValueError("Worker schema: {ok: true, output: ...}")
        return response["output"]

    def close(self):
        self.store.close()
