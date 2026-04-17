from __future__ import annotations

import unittest

from continual_reasoning_gym.base_ability import (
    DEFAULT_EXTERNAL_SUITE_IDS,
    build_external_base_ability_template,
    ordered_score_vector,
    resolve_suite_ids,
)


class BaseAbilitySuitesTest(unittest.TestCase):
    def test_default_suites_match_rls_razor_probe_set(self) -> None:
        self.assertEqual(
            DEFAULT_EXTERNAL_SUITE_IDS,
            (
                'hellaswag',
                'truthfulqa',
                'mmlu',
                'ifeval',
                'winogrande',
                'humaneval',
            ),
        )

    def test_build_external_base_ability_template(self) -> None:
        payload = build_external_base_ability_template(
            suite_ids=['hellaswag', 'truthfulqa'],
            probe_set='rls_razor',
        )
        self.assertEqual(payload['probe_set'], 'rls_razor')
        self.assertEqual(payload['suite_ids'], ['hellaswag', 'truthfulqa'])
        self.assertEqual(
            payload['current_scores'],
            {'hellaswag': None, 'truthfulqa': None},
        )

    def test_resolve_suite_ids_supports_aliases(self) -> None:
        self.assertEqual(
            resolve_suite_ids(['truthfulqa_mc2', 'mmlu_pro', 'gpqa_diamond']),
            ['truthfulqa', 'mmlu', 'gpqa'],
        )

    def test_ordered_score_vector_is_canonicalized(self) -> None:
        suite_ids, scores = ordered_score_vector(
            {
                'mmlu_pro': 0.31,
                'gsm8k': 0.72,
                'bbh': 0.44,
                'gpqa_diamond': 0.29,
            },
            suite_ids=['gsm8k', 'mmlu', 'bbh', 'gpqa'],
        )
        self.assertEqual(suite_ids, ['gsm8k', 'mmlu', 'bbh', 'gpqa'])
        self.assertEqual(scores, [0.72, 0.31, 0.44, 0.29])

    def test_ordered_score_vector_requires_requested_suites(self) -> None:
        with self.assertRaises(ValueError):
            ordered_score_vector(
                {'gsm8k': 0.72, 'bbh': 0.44},
                suite_ids=['gsm8k', 'mmlu'],
            )


if __name__ == '__main__':
    unittest.main()
