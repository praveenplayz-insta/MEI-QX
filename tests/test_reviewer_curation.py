import unittest

from meiqx.reviewer_curation import normalise_reviewer_example


def _row(prompt="Please review this Python code and identify any bugs or improvements.", completion="The function has a bug because it does not check empty input. Add a validation step."):
    return {
        "messages": [
            {"role": "system", "content": "You are a careful code reviewer."},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": completion},
        ]
    }


class ReviewerCurationTests(unittest.TestCase):
    def test_accepts_published_cleaned_huggingface_conversation_shape(self):
        row = {
            "messages": [
                {"role": "system", "content": "You are a careful code reviewer. Explain actionable findings."},
                {"role": "user", "content": "Review this Python code and identify correctness bugs, edge cases, and maintainability problems:\\n\\n```python\\ndef add(a, b): return a + b\\n```"},
                {"role": "assistant", "content": "The function does not validate input types. Consider checking that both arguments are numeric and add tests for unsupported values."},
            ],
            "_meta": {"repo": "example/project", "pr_number": 123},
        }
        example, reason = normalise_reviewer_example(row, 19, set())
        self.assertIsNone(reason)
        self.assertEqual(example["role"], "reviewer")
        self.assertIn("Review this Python code", example["prompt"])
        self.assertIn("does not validate input types", example["completion"])

    def test_normalises_chat_record_to_reviewer_role(self):
        example, reason = normalise_reviewer_example(_row(), 7, set())
        self.assertIsNone(reason)
        self.assertEqual(example["role"], "reviewer")
        self.assertTrue(example["id"].startswith("review-"))
        self.assertIn("System instructions:", example["prompt"])
        self.assertIn("identify any bugs", example["prompt"])

    def test_extracts_text_from_multimodal_style_content_parts(self):
        row = _row()
        row["messages"][1]["content"] = [
            {"type": "text", "text": "Please review this Python code and identify any bugs."},
            {"type": "text", "text": "The code is shown below."},
        ]
        example, reason = normalise_reviewer_example(row, 1, set())
        self.assertIsNone(reason)
        self.assertIn("The code is shown below.", example["prompt"])

    def test_rejects_missing_messages(self):
        example, reason = normalise_reviewer_example({"text": "not chat"}, 0)
        self.assertIsNone(example)
        self.assertEqual(reason, "missing_messages")

    def test_rejects_non_review_prompt(self):
        example, reason = normalise_reviewer_example(
            _row(prompt="Tell me a story about a sunny day in the countryside."), 0
        )
        self.assertIsNone(example)
        self.assertEqual(reason, "not_review_related")

    def test_rejects_obvious_secret_assignment(self):
        row = _row(completion='The code contains api_key = "abcdef1234567890"; remove it.')
        example, reason = normalise_reviewer_example(row, 0)
        self.assertIsNone(example)
        self.assertEqual(reason, "possible_secret_filtered")

    def test_deduplicates_normalised_prompts(self):
        seen = set()
        first, first_reason = normalise_reviewer_example(_row(), 1, seen)
        second, second_reason = normalise_reviewer_example(
            _row(prompt="  Please   review this Python code and identify any bugs or improvements.  "), 2, seen
        )
        self.assertIsNotNone(first)
        self.assertIsNone(first_reason)
        self.assertIsNone(second)
        self.assertEqual(second_reason, "duplicate_prompt")


if __name__ == "__main__":
    unittest.main()
