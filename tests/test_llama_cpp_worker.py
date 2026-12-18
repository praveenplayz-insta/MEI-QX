import unittest
from meiqx.workers.llama_cpp_worker import build_server_command

class LlamaCppWorkerTests(unittest.TestCase):
    def test_builds_server_command_with_context_and_gpu_layers(self):
        cmd = build_server_command({
            "model_path": "/models/example.gguf",
            "llama_server": "/usr/bin/llama-server",
            "gpu_layers": 20,
            "threads": 4
        }, 8080, 8192)
        self.assertEqual(cmd, [
            "/usr/bin/llama-server", "--model", "/models/example.gguf",
            "--host", "127.0.0.1", "--port", "8080", "--ctx-size", "8192",
            "--n-gpu-layers", "20", "--threads", "4"
        ])

    def test_requires_model_path(self):
        with self.assertRaises(ValueError):
            build_server_command({}, 8080, 2048)

if __name__ == "__main__":
    unittest.main()
