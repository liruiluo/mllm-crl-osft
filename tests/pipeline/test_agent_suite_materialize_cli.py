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


if __name__ == '__main__':
    unittest.main()
