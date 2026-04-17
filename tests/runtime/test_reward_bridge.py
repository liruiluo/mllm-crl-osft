from __future__ import annotations

import unittest

from continual_reasoning_gym.integration.reward_bridge import (
    compute_content_correctness,
    compute_format_correctness,
    compute_score,
)


class RewardBridgeTest(unittest.TestCase):
    def test_content_correctness_exact_match(self) -> None:
        self.assertEqual(compute_content_correctness('42', '42'), 1.0)

    def test_content_correctness_substring_shape(self) -> None:
        self.assertEqual(compute_content_correctness('abc42xyz', '42'), 0.25)

    def test_format_correctness_accepts_single_pair_with_leading_space(
        self,
    ) -> None:
        text = '  <think>reason</think>\n<answer>42</answer>'
        self.assertEqual(compute_format_correctness(text), 1.0)

    def test_format_correctness_rejects_multiple_answer_blocks(self) -> None:
        text = '<think>reason</think><answer>42</answer><answer>43</answer>'
        self.assertEqual(compute_format_correctness(text), 0.0)

    def test_format_correctness_rejects_nested_tags(self) -> None:
        text = '<think>bad <answer>42</answer></think><answer>42</answer>'
        self.assertEqual(compute_format_correctness(text), 0.0)

    def test_compute_score_preserves_current_vendored_weighting(self) -> None:
        text = '<think>bad <answer>42</answer></think><answer>42</answer>'
        self.assertEqual(compute_format_correctness(text), 0.0)
        self.assertEqual(compute_score('rg', text, '42'), 0.8)


if __name__ == '__main__':
    unittest.main()
