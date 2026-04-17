from __future__ import annotations

import unittest

from continual_reasoning_gym.base_ability import (
    average_base_ability_score,
    base_ability_retention,
    summarize_base_ability,
)
from continual_reasoning_gym.evaluation import (
    normalize_checkpoint_cl_payload,
)
from continual_reasoning_gym.evaluation import BenchmarkResultBundle


class BaseAbilityTest(unittest.TestCase):
    def test_base_ability_summary(self) -> None:
        summary = summarize_base_ability(
            [0.8, 0.6, 0.4],
            stage0_scores=[1.0, 0.75, 0.5],
            forgetting_value=0.15,
        ).as_dict()
        self.assertAlmostEqual(summary['average_score'], 0.6)
        self.assertAlmostEqual(summary['average_stage0_score'], 0.75)
        self.assertAlmostEqual(summary['forgetting'], 0.15)
        self.assertAlmostEqual(
            summary['retention'],
            average_base_ability_score([0.8, 0.8, 0.8]),
        )

    def test_base_ability_retention_requires_same_length(self) -> None:
        with self.assertRaises(ValueError):
            base_ability_retention([0.8], [1.0, 0.5])

    def test_benchmark_result_summary_includes_base_axis(self) -> None:
        bundle = BenchmarkResultBundle(
            method_id='muon',
            task_names=['task_a', 'task_b'],
            performance_matrix=[[0.4, 0.1], [0.3, 0.6]],
            base_scores=[0.8, 0.6, 0.4],
            base_stage0_scores=[1.0, 0.75, 0.5],
        )
        summary = bundle.summarize()
        self.assertIn('BaseAvg', summary)
        self.assertIn('BaseRetention', summary)
        self.assertIn('F_base', summary)
        self.assertAlmostEqual(summary['BaseAvg'], 0.6)
        self.assertAlmostEqual(summary['BaseStage0Avg'], 0.75)

    def test_normalize_checkpoint_payload_preserves_base_ability(self) -> None:
        normalized = normalize_checkpoint_cl_payload(
            'muon',
            {
                'tasks': ['task_a', 'task_b'],
                'perf': [[0.4, 0.1], [0.3, 0.6]],
                'cl_metrics': {'zero_shot_forward_transfer': 0.2},
                'base_ability': {
                    'task_names': ['gsm8k', 'humaneval'],
                    'scores': [0.65, 0.32],
                    'stage0_scores': [0.7, 0.4],
                    'forgetting': 0.065,
                },
            },
        )
        self.assertIn('base_ability', normalized)
        self.assertEqual(
            normalized['base_ability']['task_names'],
            ['gsm8k', 'humaneval'],
        )
        self.assertAlmostEqual(
            normalized['base_ability']['summary']['average_score'],
            0.485,
        )


if __name__ == '__main__':
    unittest.main()
