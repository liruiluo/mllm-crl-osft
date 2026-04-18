from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]


class AgentSuiteMaterializeCliTest(unittest.TestCase):
    def test_materialize_stage_and_family_result_clis(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            eval_log = root / 'generation.log'
            eval_log.write_text(
                '\n'.join([
                    '============Total Task Evaluation============',
                    'Avg@1: 0.50',
                    'Pass@1: 0.75',
                ]),
                encoding='utf-8',
            )
            rollout_root = root / 'executer_logs'
            (rollout_root / 'step4').mkdir(parents=True)
            (rollout_root / 'step4' / '0.json').write_text(
                json.dumps([
                    {
                        'item_id': 'x',
                        'conversations': [{'role': 'user', 'content': 'u'}],
                        'reward': 0.25,
                    },
                    {
                        'item_id': 'y',
                        'conversations': [
                            {'role': 'user', 'content': 'u'},
                            {'role': 'assistant', 'content': 'v'},
                        ],
                        'reward': 0.75,
                    },
                ]),
                encoding='utf-8',
            )

            stage_payload = root / 'web_navigation_stage.json'
            result = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / 'tools/metrics/materialize_agent_stage_payload.py'),
                    '--stage-id', 'web_navigation',
                    '--rollout-log-dir', str(rollout_root),
                    '--eval-log', str(eval_log),
                    '--out', str(stage_payload),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            stage_data = json.loads(stage_payload.read_text(encoding='utf-8'))
            self.assertAlmostEqual(stage_data['current_task_success'], 0.75)
            self.assertAlmostEqual(stage_data['trajectory_reward'], 0.5)
            self.assertAlmostEqual(stage_data['workflow_quality'], 0.5)

            family_out = root / 'benchmark_result.json'
            summary_out = root / 'benchmark_summary.json'
            result = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / 'tools/metrics/materialize_agent_family_result.py'),
                    '--stage-payload', str(stage_payload),
                    '--out', str(family_out),
                    '--summary-out', str(summary_out),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            family_data = json.loads(family_out.read_text(encoding='utf-8'))
            self.assertEqual(family_data['task_names'], ['web_navigation'])
            self.assertEqual(family_data['performance_matrix'], [[0.75]])
            summary_data = json.loads(summary_out.read_text(encoding='utf-8'))
            self.assertAlmostEqual(summary_data['CurrentTaskSuccessAvg'], 0.75)

    def test_prepare_and_materialize_agent_suite_lane_clis(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            agent_root = root / 'AgentGym-RL'
            _install_fake_agent_root(agent_root)
            lane_root = root / 'lane_outputs'
            manifest_path = root / 'agent_suite_lane.json'

            result = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / 'tools/prepare/prepare_agent_suite_lane.py'),
                    '--agent-root', str(agent_root),
                    '--output-root', str(lane_root),
                    '--manifest-out', str(manifest_path),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
            self.assertEqual(
                manifest['stage_order'],
                ['web_navigation', 'deep_search', 'scientific_tasks'],
            )
            for stage in manifest['stages']:
                artifact_root = Path(stage['artifact_root'])
                artifact_root.mkdir(parents=True, exist_ok=True)
                Path(stage['eval_log_path']).write_text(
                    '\n'.join([
                        'Avg@1: 0.52',
                        'Pass@1: 0.78',
                        'Category: focus',
                        'Avg@1: 0.52',
                        'Pass@1: 0.78',
                    ]),
                    encoding='utf-8',
                )
                rollout_dir = Path(stage['rollout_log_dir']) / 'step2'
                rollout_dir.mkdir(parents=True, exist_ok=True)
                rollout_dir.joinpath('0.json').write_text(
                    json.dumps([
                        {
                            'item_id': 'x',
                            'conversations': [{'role': 'user', 'content': 'u'}],
                            'reward': 0.3,
                        },
                        {
                            'item_id': 'y',
                            'conversations': [
                                {'role': 'user', 'content': 'u'},
                                {'role': 'assistant', 'content': 'v'},
                            ],
                            'reward': 0.7,
                        },
                    ]),
                    encoding='utf-8',
                )

            result = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / 'tools/run/materialize_agent_suite_lane.py'),
                    '--manifest', str(manifest_path),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            family_result = json.loads(
                Path(manifest['family_result_path']).read_text(encoding='utf-8')
            )
            self.assertEqual(
                family_result['performance_matrix'],
                [
                    [0.78, None, None],
                    [0.78, 0.78, None],
                    [0.78, 0.78, 0.78],
                ],
            )

    def test_run_external_eval_stage_cli_syncs_upstream_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            agent_root = root / 'AgentGym-RL'
            _install_fake_agent_root(
                agent_root,
                eval_script_mode='emit_realistic_artifacts',
            )
            lane_root = root / 'lane_outputs'
            manifest_path = root / 'agent_suite_lane.json'
            result = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / 'tools/prepare/prepare_agent_suite_lane.py'),
                    '--agent-root', str(agent_root),
                    '--output-root', str(lane_root),
                    '--manifest-out', str(manifest_path),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            result = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / 'tools/run/run_agent_suite_external_eval_stage.py'),
                    '--manifest', str(manifest_path),
                    '--stage-id', 'web_navigation',
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
            stage = manifest['stages'][0]
            self.assertTrue(Path(stage['eval_log_path']).is_file())
            self.assertTrue(
                (Path(stage['rollout_log_dir']) / 'step1' / '0.json').is_file()
            )
            self.assertFalse(
                Path(stage['upstream_rollout_log_dir']).exists()
            )

    def test_audit_and_run_external_eval_lane_clis(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            agent_root = root / 'AgentGym-RL'
            _install_fake_agent_root(
                agent_root,
                eval_script_mode='emit_realistic_artifacts',
            )
            lane_root = root / 'lane_outputs'
            manifest_path = root / 'agent_suite_lane.json'
            result = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / 'tools/prepare/prepare_agent_suite_lane.py'),
                    '--agent-root', str(agent_root),
                    '--output-root', str(lane_root),
                    '--manifest-out', str(manifest_path),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)

            result = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / 'tools/audit/audit_agent_suite_lane.py'),
                    '--manifest', str(manifest_path),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            audit_data = json.loads(result.stdout)
            self.assertTrue(audit_data['runnable'])

            result = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / 'tools/run/run_agent_suite_external_eval_lane.py'),
                    '--manifest', str(manifest_path),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            run_data = json.loads(result.stdout)
            self.assertTrue(run_data['materialized'])
            self.assertEqual(
                [stage['stage_id'] for stage in run_data['executed_stages']],
                ['web_navigation', 'deep_search', 'scientific_tasks'],
            )
            manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
            self.assertTrue(Path(manifest['family_result_path']).is_file())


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
                    '[{"item_id":"x","conversations":[{"role":"user","content":"u"}],"reward":0.2},{"item_id":"y","conversations":[{"role":"user","content":"u"},{"role":"assistant","content":"v"}],"reward":0.8}]',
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


if __name__ == '__main__':
    unittest.main()
