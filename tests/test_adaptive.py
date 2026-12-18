import unittest

from meiqx.adaptive import model_profile_fingerprint, plan_context_tokens


class AdaptiveContextTests(unittest.TestCase):
    def setUp(self):
        self.spec = {
            "min_context_tokens": 512,
            "default_context_tokens": 4096,
            "max_context_tokens": 8192,
            "model_path": "models/coder-q4.gguf",
            "backend": "llama.cpp",
            "model_weights_mb": 1000,
            "runtime_overhead_mb": 200,
            "kv_cache_mb_per_1k_tokens": 100,
            "memory_reserve_mb": 256,
            "adaptive_context": {
                "enabled": True,
                "adapt_explicit_requests": True,
                "step_tokens": 512,
                "memory_margin_mb": 100,
                "max_downshift_fraction": 0.75,
                "history_limit": 10,
            },
        }

    def test_downshifts_only_as_far_as_needed_for_available_memory(self):
        plan = plan_context_tokens(
            "coder",
            self.spec,
            available_memory_mb=1700,
            fallback_min_free_mb=700,
        )
        self.assertEqual(plan["requested_context_tokens"], 4096)
        self.assertEqual(plan["selected_context_tokens"], 2048)
        self.assertTrue(plan["adapted"])
        self.assertTrue(plan["fits_available_memory"])
        self.assertEqual(plan["reason"], "downshifted_to_fit_available_memory")

    def test_measured_peak_history_makes_planner_more_conservative(self):
        fingerprint = model_profile_fingerprint("coder", self.spec)
        history = [{
            "model_profile_fingerprint": fingerprint,
            "context_tokens": 2048,
            "process_tree_peak_rss_mb": 1800,
        }]
        plan = plan_context_tokens(
            "coder",
            self.spec,
            available_memory_mb=1800,
            fallback_min_free_mb=700,
            history=history,
        )
        self.assertEqual(plan["selected_context_tokens"], 1024)
        self.assertEqual(plan["history_samples_used"], 1)
        self.assertGreater(plan["measured_peak_estimate_mb"], 0)

    def test_explicit_context_is_preserved_unless_policy_allows_downshift(self):
        spec = dict(self.spec)
        spec["adaptive_context"] = {
            **self.spec["adaptive_context"],
            "adapt_explicit_requests": False,
        }
        plan = plan_context_tokens(
            "coder",
            spec,
            requested_context_tokens=4096,
            available_memory_mb=1000,
        )
        self.assertEqual(plan["selected_context_tokens"], 4096)
        self.assertFalse(plan["adapted"])
        self.assertEqual(plan["reason"], "explicit_context_preserved")

    def test_disabled_policy_keeps_existing_context_behavior(self):
        spec = dict(self.spec)
        spec["adaptive_context"] = {"enabled": False}
        plan = plan_context_tokens(
            "coder", spec, available_memory_mb=100, fallback_min_free_mb=700
        )
        self.assertEqual(plan["selected_context_tokens"], 4096)
        self.assertFalse(plan["adapted"])
        self.assertEqual(plan["reason"], "adaptive_context_disabled")

    def test_unknown_memory_does_not_guess_a_smaller_context(self):
        plan = plan_context_tokens(
            "coder", self.spec, available_memory_mb=None
        )
        self.assertEqual(plan["selected_context_tokens"], 4096)
        self.assertEqual(plan["reason"], "available_memory_unknown")

    def test_never_downshifts_below_model_minimum(self):
        spec = dict(self.spec)
        spec["min_context_tokens"] = 2048
        plan = plan_context_tokens(
            "coder", spec, available_memory_mb=100
        )
        self.assertEqual(plan["selected_context_tokens"], 2048)
        self.assertFalse(plan["fits_available_memory"])

    def test_history_from_another_model_profile_is_ignored(self):
        history = [{
            "model_profile_fingerprint": "different-profile",
            "context_tokens": 4096,
            "process_tree_peak_rss_mb": 9000,
        }]
        plan = plan_context_tokens(
            "coder",
            self.spec,
            available_memory_mb=1700,
            history=history,
        )
        self.assertEqual(plan["history_samples_used"], 0)
        self.assertEqual(plan["selected_context_tokens"], 2048)

    def test_model_profile_change_invalidates_old_measurements(self):
        before = model_profile_fingerprint("coder", self.spec)
        changed = dict(self.spec)
        changed["model_path"] = "models/coder-q8.gguf"
        self.assertNotEqual(before, model_profile_fingerprint("coder", changed))


    def test_model_file_change_at_same_path_invalidates_profile_fingerprint(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            model_file = Path(directory) / "model.gguf"
            model_file.write_bytes(b"weights-v1")
            spec = {"model_path": str(model_file), "backend": "llama.cpp"}
            before = model_profile_fingerprint("coder", spec)
            model_file.write_bytes(b"weights-v2-with-new-size")
            after = model_profile_fingerprint("coder", spec)
            self.assertNotEqual(before, after)

    def test_rejects_invalid_adaptive_settings(self):
        spec = dict(self.spec)
        spec["adaptive_context"] = {"enabled": True, "step_tokens": 0}
        with self.assertRaises(ValueError):
            plan_context_tokens("coder", spec, available_memory_mb=1700)


if __name__ == "__main__":
    unittest.main()
