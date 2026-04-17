from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / 'tools' / 'run' / 'run_external_checkpoint_exports.py'


class RunExternalCheckpointExportsCLITest(unittest.TestCase):
    def test_cli_dry_run(self) -> None:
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
                                'export_required': True,
                                'export_output_dir': str(
                                    tmp_root / 'exports' / 'global_step_1'
                                ),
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
                'dry_run',
            )

    def test_cli_marks_already_exported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            export_dir = tmp_root / 'exports' / 'global_step_1'
            export_dir.mkdir(parents=True)
            (export_dir / 'config.json').write_text('{}', encoding='utf-8')
            plan_path = tmp_root / 'lm_eval_harness_plan.json'
            plan_path.write_text(
                json.dumps(
                    {
                        'backend': 'lm_eval_harness',
                        'checkpoint_plans': [
                            {
                                'checkpoint_label': 'global_step_1',
                                'export_required': True,
                                'export_output_dir': str(export_dir),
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
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            payload = json.loads(completed.stdout)
            self.assertEqual(
                payload['checkpoint_statuses'][0]['status'],
                'already_exported',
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
                                'checkpoint_label': 'global_step_1',
                                'export_required': True,
                                'export_output_dir': str(
                                    tmp_root / 'exports' / 'global_step_1'
                                ),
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
