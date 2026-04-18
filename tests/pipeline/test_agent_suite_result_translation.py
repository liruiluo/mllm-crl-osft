from __future__ import annotations

import json
import tempfile
from pathlib import Path
import unittest

from continual_reasoning_gym.integration.agent_suite_bridge import (
    build_agent_family_result_payload,
    build_agent_stage_end_eval_payload,
    build_agent_stage_end_eval_payload_from_artifacts,
    build_agent_stage_end_eval_payload_from_rollout_logs,
    build_agent_suite_stage_stream_payload,
    load_agent_rollout_records,
    parse_agent_generation_eval_log,
    resolve_agent_rollout_step_dirs,
    summarize_agent_rollout_records,
    write_agent_family_result_outputs,
)
from continual_reasoning_gym.integration.agent_suite_extractors import (
    extract_agent_stage_metrics,
    resolve_agent_stage_extractor_spec,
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


    def test_rollout_log_helpers_load_latest_step_and_translate_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / 'step2').mkdir()
            (root / 'step10').mkdir()
            (root / 'step2' / '0.json').write_text(
                json.dumps([
                    {
                        'item_id': 'old',
                        'conversations': [{'role': 'user', 'content': 'x'}],
                        'reward': 0.1,
                    }
                ]),
                encoding='utf-8',
            )
            (root / 'step10' / '0.json').write_text(
                json.dumps([
                    {
                        'item_id': 'a',
                        'conversations': [
                            {'role': 'user', 'content': 'u'},
                            {'role': 'assistant', 'content': 'v'},
                        ],
                        'reward': 0.8,
                    },
                    {
                        'item_id': 'b',
                        'conversations': [
                            {'role': 'user', 'content': 'u'},
                            {'role': 'assistant', 'content': 'v'},
                            {'role': 'tool', 'content': 'w'},
                        ],
                        'reward': 0.6,
                    },
                ]),
                encoding='utf-8',
            )
            self.assertEqual(
                [path.name for path in resolve_agent_rollout_step_dirs(root)],
                ['step2', 'step10'],
            )
            records = load_agent_rollout_records(root)
            self.assertEqual([record.item_id for record in records], ['a', 'b'])
            summary = summarize_agent_rollout_records(records)
            self.assertAlmostEqual(summary['mean_reward'], 0.7)
            self.assertAlmostEqual(summary['mean_conversation_turns'], 2.5)
            payload = build_agent_stage_end_eval_payload_from_rollout_logs(
                stage_id='web_navigation',
                seen_task_scores={'web_navigation': 0.75},
                rollout_log_dir=root,
                workflow_quality=0.62,
            )
            self.assertAlmostEqual(payload['trajectory_reward'], 0.7)
            self.assertAlmostEqual(payload['workflow_quality'], 0.62)
            self.assertEqual(payload['rollout_summary'], summary)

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


    def test_parse_eval_log_and_build_stage_payload_from_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            eval_log = root / 'generation.log'
            eval_log.write_text(
                '\n'.join([
                    '============Total Task Evaluation============',
                    'Avg@1: 0.55',
                    'Pass@1: 0.80',
                    '============Sub Task Evaluation============',
                    'Category: easy',
                    'Avg@1: 0.60',
                    'Pass@1: 1.00',
                    'Category: hard',
                    'Avg@1: 0.50',
                    'Pass@1: 0.60',
                ]),
                encoding='utf-8',
            )
            summary = parse_agent_generation_eval_log(eval_log)
            self.assertEqual(summary.sample_count, 1)
            self.assertAlmostEqual(summary.overall['avg_at_n'], 0.55)
            self.assertAlmostEqual(summary.overall['pass_at_n'], 0.80)
            self.assertAlmostEqual(summary.by_category['easy']['pass_at_n'], 1.00)

            rollout_root = root / 'executer_logs'
            (rollout_root / 'step3').mkdir(parents=True)
            (rollout_root / 'step3' / '0.json').write_text(
                json.dumps([
                    {
                        'item_id': 'x',
                        'conversations': [{'role': 'user', 'content': 'u'}],
                        'reward': 0.4,
                    },
                    {
                        'item_id': 'y',
                        'conversations': [
                            {'role': 'user', 'content': 'u'},
                            {'role': 'assistant', 'content': 'v'},
                        ],
                        'reward': 0.8,
                    },
                ]),
                encoding='utf-8',
            )
            payload = build_agent_stage_end_eval_payload_from_artifacts(
                stage_id='web_navigation',
                rollout_log_dir=rollout_root,
                eval_log_path=eval_log,
            )
            self.assertAlmostEqual(payload['current_task_success'], 0.80)
            self.assertAlmostEqual(payload['workflow_quality'], 0.55)
            self.assertAlmostEqual(payload['trajectory_reward'], 0.6)
            self.assertEqual(payload['seen_task_scores'], {'web_navigation': 0.8})
            self.assertEqual(payload['eval_summary']['sample_count'], 1)
            self.assertEqual(
                payload['extractor_id'],
                'webarena_stage_metrics_v1',
            )
            self.assertEqual(
                payload['task_specific_metrics']['category_axis'],
                'navigation_subtasks',
            )
            self.assertAlmostEqual(
                payload['task_specific_metrics']['workflow_signals'][
                    'mean_navigation_turns'
                ],
                1.5,
            )

    def test_stage_specific_metric_extractors_are_frozen_per_stage(self) -> None:
        eval_summary = parse_agent_generation_eval_log(
            _write_temp_eval_log(
                '\n'.join([
                    'Avg@1: 0.44',
                    'Pass@1: 0.72',
                    'Category: alpha',
                    'Avg@1: 0.40',
                    'Pass@1: 0.60',
                ])
            )
        )
        rollout_summary = {
            'num_records': 2.0,
            'mean_reward': 0.33,
            'max_reward': 0.5,
            'min_reward': 0.16,
            'mean_conversation_turns': 7.0,
        }
        web_metrics = extract_agent_stage_metrics(
            stage_id='web_navigation',
            eval_summary=eval_summary,
            rollout_summary=rollout_summary,
        )
        search_metrics = extract_agent_stage_metrics(
            stage_id='deep_search',
            eval_summary=eval_summary,
            rollout_summary=rollout_summary,
        )
        science_metrics = extract_agent_stage_metrics(
            stage_id='scientific_tasks',
            eval_summary=eval_summary,
            rollout_summary=rollout_summary,
        )
        self.assertEqual(
            resolve_agent_stage_extractor_spec('web_navigation').extractor_id,
            'webarena_stage_metrics_v1',
        )
        self.assertEqual(
            web_metrics['task_specific_metrics']['category_axis'],
            'navigation_subtasks',
        )
        self.assertEqual(
            search_metrics['task_specific_metrics']['workflow_signals'][
                'mean_search_turns'
            ],
            7.0,
        )
        self.assertEqual(
            science_metrics['task_specific_metrics']['category_axis'],
            'science_subtasks',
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


def _write_temp_eval_log(content: str) -> Path:
    tempdir = tempfile.TemporaryDirectory()
    path = Path(tempdir.name) / 'generation.log'
    path.write_text(content, encoding='utf-8')
    _TEMP_DIRS.append(tempdir)
    return path


_TEMP_DIRS: list[tempfile.TemporaryDirectory[str]] = []
