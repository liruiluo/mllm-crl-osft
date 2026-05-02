from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / 'tools' / 'run' / 'run_lm_eval_harness_external_eval.py'


class RunLMEvalHarnessExternalEvalCLITest(unittest.TestCase):
    def test_cli_dry_run_rewrites_lm_eval_for_site_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            plan_path = tmp_root / 'lm_eval_harness_plan.json'
            plan_path.write_text(
                json.dumps(
                    {
                        'backend': 'lm_eval_harness',
                        'checkpoint_plans': [
                            {
                                'checkpoint_label': 'baseline',
                                'runnable': True,
                                'command': [
                                    'lm_eval',
                                    '--model',
                                    'hf',
                                    '--tasks',
                                    'hellaswag',
                                ],
                            }
                        ],
                    }
                ),
                encoding='utf-8',
            )
            completed = subprocess.run(
                [
                    'python3',
                    str(SCRIPT_PATH),
                    '--plan',
                    str(plan_path),
                    '--site-dir',
                    str(tmp_root / '.lm_eval_site'),
                    '--dry-run',
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            payload = json.loads(completed.stdout)
            command = payload['checkpoint_statuses'][0]['command']
            self.assertTrue(Path(command[0]).name.startswith('python'))
            self.assertEqual(command[1:3], ['-m', 'lm_eval'])

    def test_cli_dry_run_rewrites_lm_eval_without_site_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            plan_path = tmp_root / 'lm_eval_harness_plan.json'
            plan_path.write_text(
                json.dumps(
                    {
                        'backend': 'lm_eval_harness',
                        'checkpoint_plans': [
                            {
                                'checkpoint_label': 'baseline',
                                'runnable': True,
                                'command': [
                                    'lm_eval',
                                    '--model',
                                    'hf',
                                    '--tasks',
                                    'hellaswag',
                                ],
                            }
                        ],
                    }
                ),
                encoding='utf-8',
            )
            completed = subprocess.run(
                [
                    'python3',
                    str(SCRIPT_PATH),
                    '--plan',
                    str(plan_path),
                    '--dry-run',
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            payload = json.loads(completed.stdout)
            command = payload['checkpoint_statuses'][0]['command']
            self.assertTrue(Path(command[0]).name.startswith('python'))
            self.assertEqual(command[1:3], ['-m', 'lm_eval'])

    def test_cli_dry_run_preserves_confirm_run_unsafe_code(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            plan_path = tmp_root / 'lm_eval_harness_plan.json'
            plan_path.write_text(
                json.dumps(
                    {
                        'backend': 'lm_eval_harness',
                        'checkpoint_plans': [
                            {
                                'checkpoint_label': 'baseline',
                                'runnable': True,
                                'command': [
                                    'lm_eval',
                                    '--model',
                                    'hf',
                                    '--tasks',
                                    'hellaswag,humaneval',
                                    '--output_path',
                                    str(tmp_root / 'baseline'),
                                    '--confirm_run_unsafe_code',
                                ],
                            }
                        ],
                    }
                ),
                encoding='utf-8',
            )
            completed = subprocess.run(
                [
                    'python3',
                    str(SCRIPT_PATH),
                    '--plan',
                    str(plan_path),
                    '--dry-run',
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            payload = json.loads(completed.stdout)
            command = payload['checkpoint_statuses'][0]['command']
            self.assertIn('--confirm_run_unsafe_code', command)
            task_commands = payload['checkpoint_statuses'][0]['task_commands']
            self.assertEqual(
                [item['task'] for item in task_commands],
                ['hellaswag', 'humaneval'],
            )
            self.assertTrue(
                task_commands[0]['output_path'].endswith('/hellaswag')
            )
            self.assertTrue(
                task_commands[1]['output_path'].endswith('/humaneval')
            )

    def test_cli_dry_run_orders_fast_tasks_before_generation_tasks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            plan_path = tmp_root / 'lm_eval_harness_plan.json'
            plan_path.write_text(
                json.dumps(
                    {
                        'backend': 'lm_eval_harness',
                        'checkpoint_plans': [
                            {
                                'checkpoint_label': 'baseline',
                                'runnable': True,
                                'command': [
                                    'lm_eval',
                                    '--model',
                                    'hf',
                                    '--tasks',
                                    'humaneval,ifeval,mmlu,truthfulqa_mc2,winogrande,hellaswag',
                                    '--output_path',
                                    str(tmp_root / 'baseline'),
                                ],
                            }
                        ],
                    }
                ),
                encoding='utf-8',
            )
            completed = subprocess.run(
                [
                    'python3',
                    str(SCRIPT_PATH),
                    '--plan',
                    str(plan_path),
                    '--dry-run',
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            payload = json.loads(completed.stdout)
            task_commands = payload['checkpoint_statuses'][0]['task_commands']
            self.assertEqual(
                [item['task'] for item in task_commands],
                [
                    'hellaswag',
                    'winogrande',
                    'truthfulqa_mc2',
                    'mmlu',
                    'ifeval',
                    'humaneval',
                ],
            )

    def test_cli_marks_blocked_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            plan_path = tmp_root / 'lm_eval_harness_plan.json'
            plan_path.write_text(
                json.dumps(
                    {
                        'backend': 'lm_eval_harness',
                        'checkpoint_plans': [
                            {
                                'checkpoint_label': 'global_step_1',
                                'runnable': False,
                                'blocked_reason': 'export_required',
                                'export_required': True,
                                'export_command': [
                                    'python',
                                    '-m',
                                    'verl.model_merger',
                                ],
                            }
                        ],
                    }
                ),
                encoding='utf-8',
            )
            completed = subprocess.run(
                [
                    'python3',
                    str(SCRIPT_PATH),
                    '--plan',
                    str(plan_path),
                    '--dry-run',
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            payload = json.loads(completed.stdout)
            self.assertEqual(
                payload['checkpoint_statuses'][0]['status'],
                'blocked',
            )
            self.assertTrue(
                payload['checkpoint_statuses'][0]['export_required']
            )

    def test_cli_fails_for_unknown_checkpoint_label(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            plan_path = tmp_root / 'lm_eval_harness_plan.json'
            plan_path.write_text(
                json.dumps(
                    {
                        'backend': 'lm_eval_harness',
                        'checkpoint_plans': [
                            {
                                'checkpoint_label': 'baseline',
                                'runnable': True,
                                'command': [
                                    'lm_eval',
                                    '--model',
                                    'hf',
                                    '--tasks',
                                    'hellaswag',
                                ],
                            }
                        ],
                    }
                ),
                encoding='utf-8',
            )
            completed = subprocess.run(
                [
                    'python3',
                    str(SCRIPT_PATH),
                    '--plan',
                    str(plan_path),
                    '--checkpoint-label',
                    'global_step_999',
                    '--dry-run',
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(completed.returncode, 0)
            self.assertIn(
                'unknown checkpoint labels requested',
                completed.stderr,
            )


if __name__ == '__main__':
    unittest.main()
