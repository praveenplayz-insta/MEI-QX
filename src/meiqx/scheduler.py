"""Single-worker scheduler with a cross-process execution lock."""

import json
import math
import os
import signal
import subprocess
import uuid
from pathlib import Path

from .context import context_memory_requirement, resolve_context_tokens
from .locking import scheduler_lock
from .memory import require_memory
from .state import TaskStore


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
        self.lock_path = str(Path(config.get("lock_file", "data/scheduler.lock")).expanduser().resolve())
        self.min_free_mb = int(config.get("min_free_mb", 700))
        self.default_timeout = int(config.get("timeout_seconds", 600))
        self.lock_timeout_seconds = float(config.get("scheduler_lock_timeout_seconds", 0.0))
        if not math.isfinite(self.lock_timeout_seconds) or self.lock_timeout_seconds < 0:
            raise ValueError("scheduler_lock_timeout_seconds must be a finite non-negative number")
        self.models = config.get("models", {})
        if not isinstance(self.models, dict):
            raise ValueError("models must be an object keyed by model id")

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
        # This lock is held for the complete queue-drain operation. It prevents
        # a second CLI/process from loading another model at the same time.
        with scheduler_lock(self.lock_path, timeout=self.lock_timeout_seconds):
            self.store.recover_interrupted()
            while max_tasks is None or processed < max_tasks:
                task = self.store.next_queued()
                if task is None:
                    break

                self.store.set_status(task["id"], "running")
                try:
                    result = self._execute(task)
                except Exception as exc:
                    self.store.set_status(
                        task["id"],
                        "failed",
                        error=f"{type(exc).__name__}: {exc}",
                    )
                else:
                    self.store.set_status(task["id"], "completed", result=result)
                processed += 1

        return processed

    def _execute(self, task):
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

        context_tokens = resolve_context_tokens(
            spec, saved.get("_meiqx_context_tokens")
        )
        required_memory = context_memory_requirement(
            spec, context_tokens, self.min_free_mb
        )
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
        try:
            stdout, stderr = process.communicate(json.dumps(request), timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            _stop_worker(process)
            try:
                process.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            raise TimeoutError(f"Worker exceeded {timeout} seconds") from exc
        except BaseException:
            _stop_worker(process)
            raise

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
