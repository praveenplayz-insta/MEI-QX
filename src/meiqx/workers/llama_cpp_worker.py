"""Sequential llama.cpp server worker using llama-server's OpenAI-compatible API.

Configure a trusted model entry with backend="llama.cpp", model_path and
optionally llama_server, gpu_layers, startup_timeout_seconds, and api_timeout_seconds.
"""
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def build_server_command(spec, port, context_tokens):
    model_path = spec.get("model_path")
    if not isinstance(model_path, str) or not model_path:
        raise ValueError("llama.cpp model_path is required")
    executable = spec.get("llama_server", "llama-server")
    cmd = [executable, "--model", model_path, "--host", "127.0.0.1",
           "--port", str(port), "--ctx-size", str(context_tokens)]
    gpu_layers = spec.get("gpu_layers")
    if gpu_layers is not None:
        cmd.extend(["--n-gpu-layers", str(int(gpu_layers))])
    threads = spec.get("threads")
    if threads is not None:
        cmd.extend(["--threads", str(int(threads))])
    return cmd


def http_json(url, payload=None, timeout=30):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=data,
        headers={"Content-Type": "application/json"} if data is not None else {})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        raw = response.read()
    return json.loads(raw.decode("utf-8")) if raw else {}


def stop_process(proc):
    if proc.poll() is not None:
        return
    if os.name != "nt":
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=5)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    else:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass


def run_request(request):
    spec = request.get("model_config") or {}
    if spec.get("backend") != "llama.cpp":
        raise ValueError("Worker requires model_config.backend='llama.cpp'")
    prompt = request.get("input")
    if isinstance(prompt, str):
        messages = [{"role": "user", "content": prompt}]
    elif isinstance(prompt, dict) and isinstance(prompt.get("messages"), list):
        messages = prompt["messages"]
    else:
        raise ValueError("input must be a prompt string or {messages: [...]}")
    port = free_port()
    context_tokens = int(request["context_tokens"])
    command = build_server_command(spec, port, context_tokens)
    proc = subprocess.Popen(command, stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, shell=False,
        start_new_session=(os.name != "nt"))
    base = f"http://127.0.0.1:{port}"
    startup_timeout = float(spec.get("startup_timeout_seconds", 120))
    api_timeout = float(spec.get("api_timeout_seconds", 600))
    try:
        deadline = time.monotonic() + startup_timeout
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server exited during startup (code {proc.returncode})")
            try:
                http_json(base + "/health", timeout=2)
                break
            except Exception:
                time.sleep(0.5)
        else:
            raise TimeoutError("llama-server did not become healthy before startup timeout")
        body = {"messages": messages,
                "temperature": float(prompt.get("temperature", 0.2)) if isinstance(prompt, dict) else 0.2,
                "stream": False}
        if isinstance(prompt, dict) and "max_tokens" in prompt:
            body["max_tokens"] = int(prompt["max_tokens"])
        result = http_json(base + "/v1/chat/completions", body, timeout=api_timeout)
        choices = result.get("choices") or []
        if not choices:
            raise ValueError("llama-server returned no completion choices")
        return {"text": choices[0].get("message", {}).get("content", ""),
                "usage": result.get("usage", {})}
    finally:
        stop_process(proc)


def main():
    request = json.load(sys.stdin)
    output = run_request(request)
    print(json.dumps({"ok": True, "output": output}))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"llama.cpp worker error: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
