import unittest

from meiqx.adaptive import model_profile_fingerprint
from meiqx.calibration import (
    benchmark_compatibility,
    benchmark_environment,
    calibrate_candidates,
)


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.environment = benchmark_environment()["fingerprint"]
        self.models = {
            "coder-a": {
                "backend": "llama.cpp",
                "quantization": "Q4_K_M",
                "gpu_layers": 0,
                "threads": 4,
                "default_context_tokens": 1024,
                "max_context_tokens": 4096,
                "model_weights_mb": 1200,
                "runtime_overhead_mb": 300,
                "kv_cache_mb_per_1k_tokens": 32,
                "memory_reserve_mb": 256,
            },
            "coder-b": {
                "backend": "llama.cpp",
                "quantization": "Q4_K_M",
                "gpu_layers": 0,
                "threads": 4,
                "default_context_tokens": 1024,
                "max_context_tokens": 4096,
                "model_weights_mb": 1600,
                "runtime_overhead_mb": 300,
                "kv_cache_mb_per_1k_tokens": 32,
                "memory_reserve_mb": 256,
            },
        }
        self.suite = "a" * 64

    def _record(self, model, score, run_id="run-1", created=100.0):
        spec = self.models[model]
        compatibility = benchmark_compatibility(
            spec, self.suite, self.environment, 1024
        )
        return {
            "run_id": run_id,
            "model": model,
            "model_profile_fingerprint": model_profile_fingerprint(model, spec),
            "compatibility_fingerprint": compatibility["fingerprint"],
            "suite_sha256": self.suite,
            "suite_name": "same-suite",
            "environment_fingerprint": self.environment,
            "context_tokens": 1024,
            "quantization": "Q4_K_M",
            "created": created,
            "summary": {
                "scored_cases": 4,
                "completed_cases": 4,
                "failed_cases": 0,
                "rubric_score_percent": score,
                "rubric_pass_rate_percent": score,
                "average_duration_seconds": 2.0,
                "peak_process_tree_rss_mb": 1200,
            },
        }

    def _candidates(self):
        return [
            {"model": "coder-a", "eligible": True, "estimated_required_mb": 1800},
            {"model": "coder-b", "eligible": True, "estimated_required_mb": 2200},
        ]

    def test_ranks_only_candidates_with_same_suite_device_quantization_and_context(self):
        history = [
            self._record("coder-a", 75.0),
            self._record("coder-b", 92.0),
        ]
        candidates = self._candidates()
        comparison = calibrate_candidates(
            candidates, self.models, history, self.environment,
            requested_context_tokens=1024, minimum_scored_samples=3,
        )
        self.assertEqual(comparison["status"], "calibrated_comparison")
        self.assertEqual(comparison["recommended_model"], "coder-b")
        self.assertEqual(comparison["ranking"], ["coder-b", "coder-a"])
        self.assertEqual(
            next(x for x in candidates if x["model"] == "coder-b")
            ["benchmark_calibration"]["rubric_score_percent"],
            92.0,
        )

    def test_different_suite_hashes_are_never_combined(self):
        record_a = self._record("coder-a", 99.0)
        record_b = self._record("coder-b", 40.0)
        record_b["suite_sha256"] = "b" * 64
        # A mismatched compatibility key must not be accepted as the old suite.
        record_b["compatibility_fingerprint"] = benchmark_compatibility(
            self.models["coder-b"], "b" * 64, self.environment, 1024
        )["fingerprint"]
        comparison = calibrate_candidates(
            self._candidates(), self.models, [record_a, record_b],
            self.environment, requested_context_tokens=1024,
        )
        self.assertEqual(comparison["status"], "incomplete_calibration")
        self.assertIsNone(comparison["recommended_model"])

    def test_different_device_or_context_history_is_not_reused(self):
        record_a = self._record("coder-a", 99.0)
        record_b = self._record("coder-b", 90.0)
        record_b["environment_fingerprint"] = "another-device"
        comparison = calibrate_candidates(
            self._candidates(), self.models, [record_a, record_b],
            self.environment, requested_context_tokens=1024,
        )
        self.assertEqual(comparison["status"], "incomplete_calibration")

        comparison = calibrate_candidates(
            self._candidates(), self.models,
            [record_a, self._record("coder-b", 90.0)],
            self.environment, requested_context_tokens=2048,
        )
        self.assertEqual(comparison["status"], "incomplete_calibration")

    def test_unknown_quantization_is_not_calibrated(self):
        models = {key: dict(value) for key, value in self.models.items()}
        models["coder-b"].pop("quantization")
        record_a = self._record("coder-a", 90.0)
        record_b = self._record("coder-b", 95.0)
        comparison = calibrate_candidates(
            self._candidates(), models, [record_a, record_b],
            self.environment, requested_context_tokens=1024,
        )
        self.assertEqual(comparison["status"], "incomplete_calibration")
        self.assertIsNone(comparison["recommended_model"])

    def test_failed_or_low_sample_runs_do_not_count_as_calibration(self):
        records = [
            self._record("coder-a", 100.0),
            self._record("coder-b", 100.0),
        ]
        records[1]["summary"]["failed_cases"] = 1
        comparison = calibrate_candidates(
            self._candidates(), self.models, records, self.environment,
            requested_context_tokens=1024, minimum_scored_samples=3,
        )
        self.assertEqual(comparison["status"], "incomplete_calibration")

        records[1]["summary"]["failed_cases"] = 0
        records[1]["summary"]["scored_cases"] = 2
        comparison = calibrate_candidates(
            self._candidates(), self.models, records, self.environment,
            requested_context_tokens=1024, minimum_scored_samples=3,
        )
        self.assertEqual(comparison["status"], "incomplete_calibration")


    def test_gpu_benchmarks_need_an_explicit_hardware_profile(self):
        gpu_model = {
            **self.models["coder-a"],
            "backend": "llama.cpp",
            "gpu_layers": 20,
        }
        self.assertIsNone(benchmark_compatibility(
            gpu_model, self.suite, self.environment, 1024
        ))
        gpu_environment = benchmark_environment("test-gpu-device")
        compatibility = benchmark_compatibility(
            gpu_model, self.suite, gpu_environment["fingerprint"], 1024,
            hardware_profile="test-gpu-device",
        )
        self.assertIsNotNone(compatibility)

    def test_no_candidates_produces_no_recommendation(self):
        comparison = calibrate_candidates(
            [], self.models, [], self.environment,
        )
        self.assertEqual(comparison["status"], "incomplete_calibration")
        self.assertIsNone(comparison["recommended_model"])

    def test_comparison_key_requires_known_quantization_and_context(self):
        self.assertIsNone(benchmark_compatibility(
            {"backend": "llama.cpp"}, self.suite, self.environment, 1024
        ))
        self.assertIsNone(benchmark_compatibility(
            {**self.models["coder-a"], "quantization": None},
            self.suite, self.environment, 1024
        ))
        self.assertIsNone(benchmark_compatibility(
            self.models["coder-a"], self.suite, self.environment, None
        ))


if __name__ == "__main__":
    unittest.main()
