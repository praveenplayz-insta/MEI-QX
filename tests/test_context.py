import unittest
from meiqx.context import resolve_context_tokens, context_memory_requirement

class ContextTests(unittest.TestCase):
    def test_default_and_requested_context(self):
        spec={"default_context_tokens":4096,"max_context_tokens":32768}
        self.assertEqual(resolve_context_tokens(spec),4096)
        self.assertEqual(resolve_context_tokens(spec,16384),16384)
    def test_rejects_context_above_model_limit(self):
        with self.assertRaises(ValueError):
            resolve_context_tokens({"default_context_tokens":2048,"max_context_tokens":8192},16384)
    def test_memory_budget_includes_kv_cache_and_reserve(self):
        spec={"model_weights_mb":3000,"runtime_overhead_mb":500,"kv_cache_mb_per_1k_tokens":64,"memory_reserve_mb":512}
        self.assertEqual(context_memory_requirement(spec,8192),4537)
    def test_fallback_for_unconfigured_model(self):
        self.assertEqual(context_memory_requirement({},2048,900),900)

    def test_rejects_default_context_outside_model_limits(self):
        with self.assertRaises(ValueError):
            resolve_context_tokens({
                "min_context_tokens": 1024,
                "default_context_tokens": 512,
                "max_context_tokens": 4096,
            })

    def test_rejects_non_finite_kv_cache_estimate(self):
        with self.assertRaises(ValueError):
            context_memory_requirement({
                "model_weights_mb": 1000,
                "runtime_overhead_mb": 200,
                "kv_cache_mb_per_1k_tokens": float("nan"),
            }, 2048)

if __name__=="__main__": unittest.main()
