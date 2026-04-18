from __future__ import annotations

import json
import tempfile
from pathlib import Path
import unittest

from continual_reasoning_gym.integration.agent_suite_bridge import (
    build_agent_family_result_payload,
    build_agent_stage_end_eval_payload,
    build_agent_suite_stage_stream_payload,
    write_agent_family_result_outputs,
)


class AgentSuiteResultTranslationTest(unittest.TestCase):
    def test_stage_stream_payload_matches_frozen_stage_order(self) -> None:
        payload = build_agent_suite_stage_stream_payload()
        self.assertEqual(
            payload['stage_order'],
            ['web_navigation', 'deep_search', 'scientific_tasks'],
        )

    def test_stage_end_payload_requires_current_stage_score(self) -> None:
        with self.assertRaises(ValueError):
            build_agent_stage_end_eval_payload(
                stage_id='web_navigation',
                seen_task_scores={'deep_search': 0.5},
                trajectory_reward=0.3,
                workflow_quality=0.6,
            )

    def test_family_result_payload_translates_stage_scores_to_perf_matrix(self) -> None:
        stage_payloads = [
            build_agent_stage_end_eval_payload(
                stage_id='web_navigation',
                seen_task_scores={'web_navigation': 0.71},
                trajectory_reward=0.42,
                workflow_quality=0.65,
            ),
            build_agent_stage_end_eval_payload(
                stage_id='deep_search',
                seen_task_scores={
                    'web_navigation': 0.66,
                    'deep_search': 0.74,
                },
                trajectory_reward=0.51,
                workflow_quality=0.68,
            ),
            build_agent_stage_end_eval_payload(
                stage_id='scientific_tasks',
                seen_task_scores={
                    'web_navigation': 0.61,
                    'deep_search': 0.70,
                    'scientific_tasks': 0.78,
                },
                trajectory_reward=0.57,
                workflow_quality=0.73,
            ),
        ]
        payload = build_agent_family_result_payload(stage_payloads)
        self.assertEqual(
            payload['task_names'],
            ['web_navigation', 'deep_search', 'scientific_tasks'],
        )
        self.assertEqual(
            payload['performance_matrix'],
            [
                [0.71, None, None],
                [0.66, 0.74, None],
                [0.61, 0.70, 0.78],
            ],
        )
        self.assertAlmostEqual(
            payload['summary']['CurrentTaskSuccessAvg'],
            (0.71 + 0.74 + 0.78) / 3,
        )
        self.assertAlmostEqual(
            payload['summary']['TrajectoryRewardAvg'],
            (0.42 + 0.51 + 0.57) / 3,
        )
        self.assertAlmostEqual(
            payload['summary']['WorkflowQualityAvg'],
            (0.65 + 0.68 + 0.73) / 3,
        )

    def test_write_agent_family_result_outputs_writes_payload_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            normalized = Path(tmpdir) / 'benchmark_result.json'
            summary = Path(tmpdir) / 'benchmark_summary.json'
            payload = write_agent_family_result_outputs(
                [
                    build_agent_stage_end_eval_payload(
                        stage_id='web_navigation',
                        seen_task_scores={'web_navigation': 0.71},
                        trajectory_reward=0.42,
                        workflow_quality=0.65,
                    ),
                ],
                normalized_output_path=normalized,
                summary_output_path=summary,
            )
            self.assertTrue(normalized.is_file())
            self.assertTrue(summary.is_file())
            self.assertEqual(
                json.loads(normalized.read_text(encoding='utf-8'))['summary'],
                payload['summary'],
            )
            self.assertEqual(
                json.loads(summary.read_text(encoding='utf-8')),
                payload['summary'],
            )
