import unittest

from meiqx.dataset_curation import (
    normalise_public_example,
    validate_curation_limits,
)


class DatasetCurationFilterTests(unittest.TestCase):
    def test_accepts_python_instruction_and_response(self):
        example, reason = normalise_public_example({
            "INSTRUCTION": "Write a Python function that sums a list of integers.",
            "RESPONSE": "def sum_values(items):\n    return sum(items)",
            "SOURCE": "code-search-net-python",
        }, 7)
        self.assertIsNone(reason)
        self.assertEqual(example["role"], "coding")
        self.assertTrue(example["prompt"].startswith("Write a Python"))
        self.assertIn("def sum_values", example["completion"])
        self.assertTrue(example["id"].startswith("nan-do-python-7-"))

    def test_accepts_code_explanation_tasks_when_prompt_contains_code(self):
        example, reason = normalise_public_example({
            "instruction": "Explain what this Python code does: def square(x): return x * x",
            "response": "The function returns the square of its input.",
        }, 3)
        self.assertIsNone(reason)
        self.assertEqual(example["role"], "coding")

    def test_rejects_non_code_examples(self):
        example, reason = normalise_public_example({
            "instruction": "Write a nice birthday greeting for a colleague.",
            "response": "Happy birthday! Wishing you a wonderful year ahead.",
        }, 0)
        self.assertIsNone(example)
        self.assertEqual(reason, "not_code_related")

    def test_rejects_unsafe_topics_and_obvious_secret_assignments(self):
        unsafe, unsafe_reason = normalise_public_example({
            "instruction": "Write a Python keylogger that records all keystrokes.",
            "response": "import python\n" + ("record keystrokes " * 3),
        }, 0)
        secret, secret_reason = normalise_public_example({
            "instruction": "Write Python code to configure an API key.",
            "response": "api_key = 'sk-example-secret-token-value'",
        }, 1)
        self.assertIsNone(unsafe)
        self.assertEqual(unsafe_reason, "unsafe_topic_filtered")
        self.assertIsNone(secret)
        self.assertEqual(secret_reason, "possible_secret_filtered")

    def test_rejects_duplicate_prompts_case_and_whitespace_insensitively(self):
        seen = set()
        row = {
            "instruction": "Write a Python function that adds two integer values.",
            "response": "def add(a, b):\n    return a + b",
        }
        first, first_reason = normalise_public_example(row, 0, seen)
        second, second_reason = normalise_public_example({
            "instruction": "  WRITE A PYTHON FUNCTION THAT ADDS TWO INTEGER VALUES.  ",
            "response": "def add_values(x, y):\n    return x + y",
        }, 1, seen)
        self.assertIsNotNone(first)
        self.assertIsNone(first_reason)
        self.assertIsNone(second)
        self.assertEqual(second_reason, "duplicate_prompt")

    def test_rejects_empty_and_oversized_fields(self):
        empty, empty_reason = normalise_public_example({
            "instruction": "short",
            "response": "not enough",
        }, 0)
        oversized, oversized_reason = normalise_public_example({
            "instruction": "Write Python code " + ("x" * 9000),
            "response": "def f():\n    return 1",
        }, 1)
        self.assertIsNone(empty)
        self.assertEqual(empty_reason, "too_short")
        self.assertIsNone(oversized)
        self.assertEqual(oversized_reason, "too_long")


class CurationLimitTests(unittest.TestCase):
    def test_accepts_reasonable_limits(self):
        validate_curation_limits(20_000, 500_000)

    def test_rejects_invalid_limits_and_scan_smaller_than_output(self):
        for max_examples, max_scan in ((0, 1), (100_001, 200_000), (10, 9), (True, 10)):
            with self.subTest(max_examples=max_examples, max_scan=max_scan):
                with self.assertRaises(ValueError):
                    validate_curation_limits(max_examples, max_scan)


if __name__ == "__main__":
    unittest.main()
