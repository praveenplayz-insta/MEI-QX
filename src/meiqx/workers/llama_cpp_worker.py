"""Sequential llama.cpp worker using llama-server's local chat API.

Each task starts exactly one llama-server process and always stops it before
returning control to the scheduler. Server logs are captured to a temporary
file so startup failures are diagnosable without retaining unbounded logs in RAM.
"""

import json
import math
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request


def free_port():
    """Ask the OS for an available loopback port."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def build_server_command(spec, port, context_tokens):
    model_path = spec.get("model_path")
    if not isinstance(model_path, str) or not model_path:
        raise ValueError("llama.cpp model_path is required")
    if not isinstance(context_tokens, int) or isinstance(context_tokens, bool) or context_tokens <= 0:
        raise ValueError("context_tokens must be a positive integer")

    executable = spec.get("llama_server", "llama-server")
    if not isinstance(executable, str) or not executable:
        raise ValueError("llama_server must be a non-empty executable path")

    command = [
        executable,
        "--model", model_path,
        "--host", "127.0.0.1",
        "--port", str(int(port)),
        "--ctx-size", str(context_tokens),
    ]

    gpu_layers = spec.get("gpu_layers")
    if gpu_layers is not None:
        gpu_layers = int(gpu_layers)
        if gpu_layers < 0:
            raise ValueError("gpu_layers cannot be negative")
        command.extend(["--n-gpu-layers", str(gpu_layers)])

    threads = spec.get("threads")
    if threads is not None:
        threads = int(threads)
        if threads <= 0:
            raise ValueError("threads must be positive")
        command.extend(["--threads", str(threads)])

    return command


def http_json(url, payload=None, timeout=30):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        raw = response.read()
    return json.loads(raw.decode("utf-8")) if raw else {}


def _positive_timeout(spec, key, default):
    value = float(spec.get(key, default))
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{key} must be a finite positive number")
    return value


def _tail_log(log_file, limit=4000):
    log_file.flush()
    log_file.seek(0, os.SEEK_END)
    end = log_file.tell()
    log_file.seek(max(0, end - limit))
    return log_file.read().decode("utf-8", errors="replace")


def stop_process(process):
    """Stop the server process group, escalating to a hard kill if needed."""
    if process.poll() is not None:
        return

    if os.name != "nt":
        try:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=5)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    else:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()

    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass


def run_request(request):
    spec = request.get("model_config") or {}
    if spec.get("backend") != "llama.cpp":
        raise ValueError("Worker requires model_config.backend='llama.cpp'")

    prompt = request.get("input")
    if isinstance(prompt, str):
        messages = [{"role": "user", "content": prompt}]
        temperature = 0.2
        max_tokens = None
    elif isinstance(prompt, dict) and isinstance(prompt.get("messages"), list):
        messages = prompt["messages"]
        temperature = prompt.get("temperature", 0.2)
        max_tokens = prompt.get("max_tokens")
    else:
        raise ValueError("input must be a prompt string or {messages: [...]}")

    if not messages:
        raise ValueError("messages must contain at least one message")
    for message in messages:
        if (
            not isinstance(message, dict)
            or message.get("role") not in ("system", "user", "assistant")
            or not isinstance(message.get("content"), str)
        ):
            raise ValueError(
                "each message must have a system/user/assistant role and string content"
            )

    if (
        not isinstance(temperature, (int, float))
        or isinstance(temperature, bool)
        or not math.isfinite(temperature)
        or not 0 <= temperature <= 2
    ):
        raise ValueError("temperature must be a finite number between 0 and 2")
    if max_tokens is not None and (
        not isinstance(max_tokens, int)
        or isinstance(max_tokens, bool)
        or max_tokens <= 0
    ):
        raise ValueError("max_tokens must be a positive integer")

    port = free_port()
    context_tokens = request.get("context_tokens")
    command = build_server_command(spec, port, context_tokens)
    startup_timeout = _positive_timeout(spec, "startup_timeout_seconds", 120)
    api_timeout = _positive_timeout(spec, "api_timeout_seconds", 600)
    base_url = f"http://127.0.0.1:{port}"

    with tempfile.TemporaryFile(mode="w+b") as server_log:
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=server_log,
            stderr=subprocess.STDOUT,
            shell=False,
            start_new_session=(os.name != "nt"),
        )
        try:
            deadline = time.monotonic() + startup_timeout
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    detail = _tail_log(server_log)
                    raise RuntimeError(
                        f"llama-server exited during startup "
                        f"(code {process.returncode}): {detail}"
                    )
                try:
                    http_json(base_url + "/health", timeout=2)
                    break
                except Exception:
                    time.sleep(0.5)
            else:
                detail = _tail_log(server_log)
                raise TimeoutError(
                    f"llama-server did not become healthy within "
                    f"{startup_timeout} seconds: {detail}"
                )

            body = {
                "messages": messages,
                "temperature": float(temperature),
                "stream": False,
            }
            if max_tokens is not None:
                body["max_tokens"] = max_tokens

            result = http_json(
                base_url + "/v1/chat/completions",
                body,
                timeout=api_timeout,
            )
            choices = result.get("choices") if isinstance(result, dict) else None
            if not choices:
                raise ValueError("llama-server returned no completion choices")

            message = choices[0].get("message", {})
            text = message.get("content", "") if isinstance(message, dict) else ""
            if not isinstance(text, str):
                raise ValueError("llama-server returned non-text message content")

            return {"text": text, "usage": result.get("usage", {})}
        finally:
            stop_process(process)


def main():
    request = json.load(sys.stdin)
    output = run_request(request)
    print(json.dumps({"ok": True, "output": output}))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(
            f"llama.cpp worker error: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        raise
