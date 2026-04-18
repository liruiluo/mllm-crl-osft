from __future__ import annotations

import json
import tempfile
from pathlib import Path
import unittest

from continual_reasoning_gym.integration.agent_suite_lane import (
    build_agent_suite_lane_manifest,
    materialize_agent_suite_lane,
    run_agent_suite_external_eval_lane,
    run_agent_suite_external_eval_stage,
    validate_agent_suite_lane_manifest,
)


class AgentSuiteLaneTest(unittest.TestCase):
    def test_prepare_lane_manifest_uses_frozen_stage_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            agent_root = root / 'AgentGym-RL'
            _install_fake_agent_root(agent_root)
            output_root = root / 'agent_lane'
            manifest = build_agent_suite_lane_manifest(
                agent_root=agent_root,
                output_root=output_root,
            )
            self.assertEqual(
                manifest['stage_order'],
                ['web_navigation', 'deep_search', 'scientific_tasks'],
            )
            first_stage = manifest['stages'][0]
            self.assertTrue(first_stage['train_script_path'].endswith('webarena_train.sh'))
            self.assertTrue(first_stage['eval_script_path'].endswith('webarena_eval.sh'))
            self.assertTrue(
                first_stage['stage_payload_path'].endswith(
                    'stage_payloads/web_navigation.json'
                )
            )

    def test_materialize_lane_chains_seen_task_scores(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            agent_root = root / 'AgentGym-RL'
            _install_fake_agent_root(agent_root)
            output_root = root / 'agent_lane'
            manifest = build_agent_suite_lane_manifest(
                agent_root=agent_root,
                output_root=output_root,
            )
            _populate_stage_artifacts(
                output_root / 'web_navigation',
                avg=0.41,
                passed=0.70,
                reward_values=(0.2, 0.8),
            )
            _populate_stage_artifacts(
                output_root / 'deep_search',
                avg=0.48,
                passed=0.66,
                reward_values=(0.4, 0.6),
            )
            _populate_stage_artifacts(
                output_root / 'scientific_tasks',
                avg=0.53,
                passed=0.74,
                reward_values=(0.5, 0.9),
            )
            result = materialize_agent_suite_lane(manifest)
            stage_payloads = result['stage_payloads']
            self.assertEqual(
                stage_payloads[1]['seen_task_scores'],
                {
                    'web_navigation': 0.7,
                    'deep_search': 0.66,
                },
            )
            self.assertEqual(
                stage_payloads[2]['seen_task_scores'],
                {
                    'web_navigation': 0.7,
                    'deep_search': 0.66,
                    'scientific_tasks': 0.74,
                },
            )
            self.assertTrue(
                Path(str(manifest['family_result_path'])).is_file()
            )
            self.assertTrue(
                Path(str(manifest['family_summary_path'])).is_file()
            )
            self.assertEqual(
                result['family_result']['performance_matrix'],
                [
                    [0.7, None, None],
                    [0.7, 0.66, None],
                    [0.7, 0.66, 0.74],
                ],
            )

    def test_run_external_eval_stage_captures_stdout_and_syncs_rollout_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            agent_root = root / 'AgentGym-RL'
            _install_fake_agent_root(
                agent_root,
                eval_script_mode='emit_realistic_artifacts',
            )
            output_root = root / 'agent_lane'
            manifest = build_agent_suite_lane_manifest(
                agent_root=agent_root,
                output_root=output_root,
            )
            result = run_agent_suite_external_eval_stage(
                manifest,
                stage_id='web_navigation',
            )
            eval_log_path = Path(result['eval_log_path'])
            self.assertTrue(eval_log_path.is_file())
            self.assertIn('Pass@1: 0.75', eval_log_path.read_text(encoding='utf-8'))
            rollout_log_dir = Path(result['rollout_log_dir'])
            self.assertTrue((rollout_log_dir / 'step1' / '0.json').is_file())
            self.assertFalse(
                (
                    agent_root / 'AgentGym-RL' / 'scripts' / 'executer_logs'
                ).exists()
            )

    def test_validate_lane_manifest_reports_clean_runnable_slots(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            agent_root = root / 'AgentGym-RL'
            _install_fake_agent_root(agent_root)
            output_root = root / 'agent_lane'
            manifest = build_agent_suite_lane_manifest(
                agent_root=agent_root,
                output_root=output_root,
            )
            summary = validate_agent_suite_lane_manifest(manifest)
            self.assertTrue(summary['runnable'])
            self.assertEqual(
                [stage['stage_id'] for stage in summary['stages']],
                ['web_navigation', 'deep_search', 'scientific_tasks'],
            )
            self.assertTrue(
                all(bool(stage['runnable']) for stage in summary['stages'])
            )

    def test_run_external_eval_lane_runs_all_stages_and_materializes_family_result(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            agent_root = root / 'AgentGym-RL'
            _install_fake_agent_root(
                agent_root,
                eval_script_mode='emit_realistic_artifacts',
            )
            output_root = root / 'agent_lane'
            manifest = build_agent_suite_lane_manifest(
                agent_root=agent_root,
                output_root=output_root,
            )
            result = run_agent_suite_external_eval_lane(manifest)
            self.assertTrue(result['materialized'])
            self.assertEqual(
                [stage['stage_id'] for stage in result['executed_stages']],
                ['web_navigation', 'deep_search', 'scientific_tasks'],
            )
            self.assertTrue(
                Path(str(manifest['family_result_path'])).is_file()
            )
            family_result = json.loads(
                Path(str(manifest['family_result_path'])).read_text(
                    encoding='utf-8'
                )
            )
            self.assertEqual(
                family_result['performance_matrix'],
                [
                    [0.75, None, None],
                    [0.75, 0.75, None],
                    [0.75, 0.75, 0.75],
                ],
            )


def _install_fake_agent_root(
    agent_root: Path,
    *,
    eval_script_mode: str = 'placeholder',
) -> None:
    for task_name in ('webarena', 'searchqa', 'sciworld'):
        train_script = (
            agent_root / 'examples' / 'train' / 'AgentGym-RL' / f'{task_name}_train.sh'
        )
        eval_script = agent_root / 'examples' / 'eval' / f'{task_name}_eval.sh'
        nested_scripts_root = agent_root / 'AgentGym-RL' / 'scripts'
        train_script.parent.mkdir(parents=True, exist_ok=True)
        eval_script.parent.mkdir(parents=True, exist_ok=True)
        nested_scripts_root.mkdir(parents=True, exist_ok=True)
        train_script.write_text('#!/usr/bin/env bash\n', encoding='utf-8')
        if eval_script_mode == 'emit_realistic_artifacts':
            eval_script.write_text(
                '\n'.join([
                    '#!/usr/bin/env bash',
                    'set -euo pipefail',
                    'mkdir -p AgentGym-RL/scripts/executer_logs/step1',
                    'cat > AgentGym-RL/scripts/executer_logs/step1/0.json <<\'EOF\'',
                    '[{"item_id":"x","conversations":[{"role":"user","content":"u"}],"reward":0.25},{"item_id":"y","conversations":[{"role":"user","content":"u"},{"role":"assistant","content":"v"}],"reward":0.75}]',
                    'EOF',
                    'echo "Avg@1: 0.50"',
                    'echo "Pass@1: 0.75"',
                    'echo "Category: focus"',
                    'echo "Avg@1: 0.50"',
                    'echo "Pass@1: 0.75"',
                ]) + '\n',
                encoding='utf-8',
            )
        else:
            eval_script.write_text('#!/usr/bin/env bash\n', encoding='utf-8')


def _populate_stage_artifacts(
    artifact_root: Path,
    *,
    avg: float,
    passed: float,
    reward_values: tuple[float, float],
) -> None:
    artifact_root.mkdir(parents=True, exist_ok=True)
    (artifact_root / 'generation.log').write_text(
        '\n'.join([
            f'Avg@1: {avg}',
            f'Pass@1: {passed}',
            'Category: focus',
            f'Avg@1: {avg}',
            f'Pass@1: {passed}',
        ]),
        encoding='utf-8',
    )
    rollout_dir = artifact_root / 'executer_logs' / 'step1'
    rollout_dir.mkdir(parents=True, exist_ok=True)
    rollout_dir.joinpath('0.json').write_text(
        json.dumps([
            {
                'item_id': 'a',
                'conversations': [{'role': 'user', 'content': 'u'}],
                'reward': reward_values[0],
            },
            {
                'item_id': 'b',
                'conversations': [
                    {'role': 'user', 'content': 'u'},
                    {'role': 'assistant', 'content': 'v'},
                ],
                'reward': reward_values[1],
            },
        ]),
        encoding='utf-8',
    )
