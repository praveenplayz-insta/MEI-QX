import unittest
from unittest.mock import patch

from meiqx.workers import llama_cpp_worker
from meiqx.workers.llama_cpp_worker import build_server_command


class LlamaCppWorkerTests(unittest.TestCase):
    def test_builds_server_command_with_context_and_gpu_layers(self):
        command = build_server_command(
            {
                "model_path": "/models/example.gguf",
                "llama_server": "/usr/bin/llama-server",
                "gpu_layers": 20,
                "threads": 4,
            },
            8080,
            8192,
        )
        self.assertEqual(
            command,
            [
                "/usr/bin/llama-server",
                "--model", "/models/example.gguf",
                "--host", "127.0.0.1",
                "--port", "8080",
                "--ctx-size", "8192",
                "--n-gpu-layers", "20",
                "--threads", "4",
            ],
        )

    def test_requires_model_path(self):
        with self.assertRaises(ValueError):
            build_server_command({}, 8080, 2048)

    def test_server_inherits_worker_process_group_for_emergency_cleanup(self):
        fake_process = unittest.mock.Mock()
        fake_process.poll.return_value = None
        request = {
            "model_config": {
                "backend": "llama.cpp",
                "model_path": "/models/example.gguf",
            },
            "input": "hello",
            "context_tokens": 1024,
        }
        completion = {
            "choices": [{"message": {"content": "ok"}}],
            "usage": {"total_tokens": 2},
        }

        with (
            patch.object(llama_cpp_worker, "free_port", return_value=8080),
            patch.object(llama_cpp_worker.subprocess, "Popen", return_value=fake_process) as popen,
            patch.object(llama_cpp_worker, "http_json", side_effect=[{}, completion]),
            patch.object(llama_cpp_worker, "stop_process") as stop_process,
        ):
            result = llama_cpp_worker.run_request(request)

        self.assertEqual(result["text"], "ok")
        self.assertFalse(popen.call_args.kwargs["start_new_session"])
        stop_process.assert_called_once_with(fake_process)


if __name__ == "__main__":
    unittest.main()
