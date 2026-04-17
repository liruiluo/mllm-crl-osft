from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = (
    REPO_ROOT
    / 'tools'
    / 'eval'
    / 'refresh_external_base_ability_sidecars.py'
)


class RefreshExternalBaseAbilitySidecarsCLITest(unittest.TestCase):
    def test_cli_refreshes_run_spec_and_plan_from_checkpoints_fallback(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_root = Path(tmp_dir) / 'runs' / 'ewc' / 'unit'
            (run_root / 'manifests').mkdir(parents=True)
            (
                run_root
                / 'checkpoints'
                / 'global_step_50'
                / 'actor'
                / 'huggingface'
            ).mkdir(parents=True)
            (
                run_root
                / 'checkpoints'
                / 'global_step_100'
                / 'actor'
                / 'huggingface'
            ).mkdir(parents=True)

            launch_manifest = {
                'method_id': 'ewc',
                'experiment_name': 'unit',
                'repo_root': str(REPO_ROOT),
                'run_root': str(run_root),
                'hydra_overrides': [
                    'actor_rollout_ref.model.path=Qwen/Qwen3-4B'
                ],
            }
            eval_manifest = {
                'method_id': 'ewc',
                'experiment_name': 'unit',
                'repo_root': str(REPO_ROOT),
                'run_root': str(run_root),
                'exp_dir': str(run_root / 'eval' / 'upstream_exp'),
            }
            (run_root / 'manifests' / 'launch.json').write_text(
                json.dumps(launch_manifest),
                encoding='utf-8',
            )
            (run_root / 'manifests' / 'eval.json').write_text(
                json.dumps(eval_manifest),
                encoding='utf-8',
            )

            completed = subprocess.run(
                [
                    'python3',
                    str(SCRIPT_PATH),
                    '--run-root',
                    str(run_root),
                    '--probe-set',
                    'canonical500',
                    '--source-family',
                    'external_generic',
                    '--suite-id',
                    'hellaswag',
                    '--suite-id',
                    'truthfulqa',
                    '--suite-id',
                    'mmlu',
                    '--suite-id',
                    'ifeval',
                    '--suite-id',
                    'winogrande',
                    '--suite-id',
                    'humaneval',
                    '--device',
                    'npu',
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            payload = json.loads(completed.stdout)
            self.assertEqual(
                payload['checkpoint_labels'],
                ['baseline', 'global_step_50', 'global_step_100'],
            )
            self.assertEqual(
                payload['runnable_checkpoint_labels'],
                ['baseline'],
            )

            run_spec = json.loads(
                (
                    run_root / 'eval' / 'external_base_ability_run_spec.json'
                ).read_text(encoding='utf-8')
            )
            self.assertEqual(
                run_spec['exp_dir'],
                str((run_root / 'checkpoints').resolve()),
            )
            self.assertEqual(
                [item['label'] for item in run_spec['checkpoints']],
                ['baseline', 'global_step_50', 'global_step_100'],
            )

            plan = json.loads(
                (
                    run_root / 'eval' / 'lm_eval_harness_plan.json'
                ).read_text(encoding='utf-8')
            )
            self.assertEqual(
                [
                    item['checkpoint_label']
                    for item in plan['checkpoint_plans']
                    if bool(item['runnable'])
                ],
                ['baseline'],
            )

    def test_cli_can_force_enable_manifest_base_ability(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_root = Path(tmp_dir) / 'runs' / 'splitlora' / 'unit'
            (run_root / 'manifests').mkdir(parents=True)
            (
                run_root
                / 'checkpoints'
                / 'global_step_50'
                / 'actor'
                / 'huggingface'
            ).mkdir(parents=True)

            launch_manifest = {
                'method_id': 'splitlora',
                'experiment_name': 'unit',
                'repo_root': str(REPO_ROOT),
                'run_root': str(run_root),
                'hydra_overrides': [
                    'actor_rollout_ref.model.path=Qwen/Qwen3-4B'
                ],
            }
            eval_manifest = {
                'method_id': 'splitlora',
                'experiment_name': 'unit',
                'repo_root': str(REPO_ROOT),
                'run_root': str(run_root),
                'exp_dir': str(run_root / 'eval' / 'upstream_exp'),
                'base_ability': {
                    'enabled': False,
                    'probe_set': 'rls_razor',
                    'source_family': 'external_generic',
                    'suite_ids': [
                        'hellaswag',
                        'truthfulqa',
                        'mmlu',
                        'ifeval',
                        'winogrande',
                        'humaneval',
                    ],
                },
            }
            (run_root / 'manifests' / 'launch.json').write_text(
                json.dumps(launch_manifest),
                encoding='utf-8',
            )
            (run_root / 'manifests' / 'eval.json').write_text(
                json.dumps(eval_manifest),
                encoding='utf-8',
            )

            completed = subprocess.run(
                [
                    'python3',
                    str(SCRIPT_PATH),
                    '--run-root',
                    str(run_root),
                    '--enable-manifest-base-ability',
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            payload = json.loads(completed.stdout)
            self.assertEqual(
                payload['checkpoint_labels'],
                ['baseline', 'global_step_50'],
            )
            run_spec = json.loads(
                (
                    run_root / 'eval' / 'external_base_ability_run_spec.json'
                ).read_text(encoding='utf-8')
            )
            self.assertEqual(run_spec['probe_set'], 'rls_razor')
            self.assertEqual(
                run_spec['suite_ids'],
                [
                    'hellaswag',
                    'truthfulqa',
                    'mmlu',
                    'ifeval',
                    'winogrande',
                    'humaneval',
                ],
            )


if __name__ == '__main__':
    unittest.main()
