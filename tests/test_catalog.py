import unittest

from meiqx.catalog import model_catalog, recommend_models


class ModelCatalogTests(unittest.TestCase):
    def setUp(self):
        self.models = {
            "coder-large": {
                "backend": "llama.cpp",
                "roles": ["coding", "code-review"],
                "model_path": "models/coder.gguf",
                "architecture": "example-arch",
                "quantization": "Q4_K_M",
                "default_context_tokens": 2048,
                "max_context_tokens": 8192,
                "model_weights_mb": 2400,
                "runtime_overhead_mb": 400,
                "kv_cache_mb_per_1k_tokens": 64,
                "memory_reserve_mb": 512,
            },
            "coder-small": {
                "backend": "llama.cpp",
                "roles": ["coding"],
                "default_context_tokens": 1024,
                "max_context_tokens": 4096,
                "model_weights_mb": 900,
                "runtime_overhead_mb": 250,
                "kv_cache_mb_per_1k_tokens": 32,
                "memory_reserve_mb": 256,
            },
            "researcher": {
                "roles": ["research"],
                "default_context_tokens": 2048,
                "max_context_tokens": 4096,
            },
            "broken": "not-a-profile",
        }

    def test_catalog_lists_profiles_without_loading_models(self):
        result = model_catalog(self.models)
        self.assertEqual([x["id"] for x in result], [
            "broken", "coder-large", "coder-small", "researcher"
        ])
        self.assertFalse(result[0]["valid"])
        self.assertEqual(result[1]["quantization"], "Q4_K_M")
        self.assertEqual(result[2]["default_context_tokens"], 1024)

    def test_recommendation_prioritizes_eligible_role_match_and_lower_ram(self):
        result = recommend_models(
            self.models, "CODING", available_memory_mb=2500
        )
        self.assertEqual(result["models"][0]["model"], "coder-small")
        self.assertTrue(result["models"][0]["eligible"])
        statuses = {x["model"]: x["status"] for x in result["models"]}
        self.assertEqual(statuses["coder-large"], "insufficient_memory")
        self.assertEqual(statuses["researcher"], "role_mismatch")
        self.assertEqual(statuses["broken"], "invalid_profile")

    def test_model_with_missing_memory_estimates_is_never_marked_eligible(self):
        result = recommend_models(
            self.models, "research", available_memory_mb=100_000
        )
        researcher = next(x for x in result["models"] if x["model"] == "researcher")
        self.assertEqual(researcher["status"], "memory_estimate_incomplete")
        self.assertFalse(researcher["eligible"])
        self.assertIsNone(researcher["fits_available_memory"])

    def test_unknown_available_memory_never_claims_eligibility(self):
        result = recommend_models(self.models, "coding")
        self.assertEqual(result["eligible_count"], 0)
        self.assertEqual(result["models"][0]["status"], "memory_unknown")

    def test_context_override_is_checked_against_each_models_limits(self):
        result = recommend_models(
            self.models, "coding", available_memory_mb=100_000,
            context_tokens=6000,
        )
        statuses = {x["model"]: x["status"] for x in result["models"]}
        self.assertEqual(statuses["coder-small"], "invalid_profile")
        self.assertEqual(statuses["coder-large"], "eligible")

    def test_invalid_role_and_resource_arguments_are_rejected(self):
        with self.assertRaises(ValueError):
            recommend_models(self.models, " ")
        with self.assertRaises(ValueError):
            recommend_models(self.models, "coding", available_memory_mb=-1)
        with self.assertRaises(ValueError):
            recommend_models(self.models, "coding", context_tokens=True)
        with self.assertRaises(ValueError):
            recommend_models(self.models, "coding", limit=0)

    def test_eligible_only_filters_non_candidates(self):
        result = recommend_models(
            self.models, "coding", available_memory_mb=2500,
            include_ineligible=False,
        )
        self.assertTrue(result["models"])
        self.assertTrue(all(x["eligible"] for x in result["models"]))
        self.assertEqual(result["eligible_count"], 1)

    def test_limit_is_applied_after_safety_sort(self):
        result = recommend_models(
            self.models, "coding", available_memory_mb=100_000, limit=1
        )
        self.assertEqual(len(result["models"]), 1)
        self.assertEqual(result["models"][0]["model"], "coder-small")

    def test_top_level_models_must_be_an_object(self):
        with self.assertRaises(ValueError):
            model_catalog([])
        with self.assertRaises(ValueError):
            recommend_models([], "coding")


if __name__ == "__main__":
    unittest.main()
