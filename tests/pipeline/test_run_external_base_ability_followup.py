from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from tools.run.run_external_base_ability_followup import (
    acquire_followup_lock,
    build_checkpoint_eval_command,
    build_refresh_plan_command,
    determine_missing_lm_eval_labels,
    lock_path_for,
    release_followup_lock,
    run_followup,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )


class RunExternalBaseAbilityFollowupTest(unittest.TestCase):
    def build_run_root(self, tmp_dir: str) -> Path:
        run_root = Path(tmp_dir) / 'results' / 'osft' / 'unit'
        (run_root / 'manifests').mkdir(parents=True)
        (run_root / 'eval').mkdir(parents=True)
        (run_root / 'metrics').mkdir(parents=True)
        eval_manifest = {
            'method_id': 'osft',
            'experiment_name': 'unit',
            'repo_root': str(REPO_ROOT),
            'run_root': str(run_root),
            'exp_dir': str(run_root / 'checkpoints'),
            'raw_output_path': str(
                run_root / 'eval' / 'osft_raw_cl_eval.json'
            ),
            'normalized_output_path': str(
                run_root / 'metrics' / 'benchmark_result.json'
            ),
            'summary_output_path': str(
                run_root / 'metrics' / 'benchmark_summary.json'
            ),
            'eval_kind': 'checkpoint_cl',
            'source': 'unit',
            'command': [
                'python3',
                str(REPO_ROOT / 'tools' / 'eval' / 'evaluate_checkpoint_cl.py'),
                '--method',
                'osft',
                '--repo-root',
                str(REPO_ROOT),
                '--exp-dir',
                str(run_root / 'checkpoints'),
                '--out',
                str(run_root / 'eval' / 'osft_raw_cl_eval.json'),
                '--rollout-gpu-memory-utilization',
                '0.42',
            ],
            'shell_command': 'python3 tools/eval/evaluate_checkpoint_cl.py ...',
        }
        write_json(run_root / 'manifests' / 'eval.json', eval_manifest)
        write_json(
            run_root / 'manifests' / 'eval-status.json',
            {'status': 'succeeded'},
        )
        write_json(
            run_root / 'eval' / 'external_base_ability_run_spec.json',
            {
                'method_id': 'osft',
                'experiment_name': 'unit',
                'probe_set': 'canonical500',
                'source_family': 'external_generic',
                'suite_ids': ['hellaswag'],
                'repo_root': str(REPO_ROOT),
                'run_root': str(run_root),
                'exp_dir': str(run_root / 'checkpoints'),
                'model_path': 'Qwen/Qwen3-4B',
                'template_input_path': str(
                    run_root / 'eval' / 'external_base_ability.template.json'
                ),
                'merged_input_path': str(
                    run_root / 'eval' / 'external_base_ability.json'
                ),
                'checkpoints': [
                    {
                        'label': 'baseline',
                        'checkpoint_dir': None,
                        'global_step': None,
                        'checkpoint_format': 'hf',
                        'export_required': False,
                        'model_path_hint': 'Qwen/Qwen3-4B',
                        'export_output_dir': None,
                    },
                    {
                        'label': 'global_step_50',
                        'checkpoint_dir': str(
                            run_root / 'checkpoints' / 'global_step_50'
                        ),
                        'global_step': 50,
                        'checkpoint_format': 'hf',
                        'export_required': False,
                        'model_path_hint': str(
                            run_root / 'checkpoints' / 'global_step_50'
                        ),
                        'export_output_dir': None,
                    },
                ],
            },
        )
        write_json(
            run_root / 'eval' / 'lm_eval_harness_plan.json',
            {
                'backend': 'lm_eval_harness',
                'checkpoint_plans': [
                    {
                        'checkpoint_label': 'baseline',
                        'runnable': True,
                        'results_dir': str(
                            run_root
                            / 'eval'
                            / 'external_runs'
                            / 'lm_eval_harness'
                            / 'baseline'
                        ),
                        'command': ['lm_eval', '--output_path', 'baseline'],
                    },
                    {
                        'checkpoint_label': 'global_step_50',
                        'runnable': True,
                        'results_dir': str(
                            run_root
                            / 'eval'
                            / 'external_runs'
                            / 'lm_eval_harness'
                            / 'global_step_50'
                        ),
                        'command': [
                            'lm_eval',
                            '--output_path',
                            'global_step_50',
                        ],
                    },
                ],
            },
        )
        return run_root

    def test_build_checkpoint_eval_command_adds_base_ability(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_root = self.build_run_root(tmp_dir)
            eval_manifest = json.loads(
                (run_root / 'manifests' / 'eval.json').read_text(
                    encoding='utf-8'
                )
            )
            command = build_checkpoint_eval_command(
                eval_manifest,
                run_root=run_root,
            )
            self.assertIn('--base-ability-input', command)
            self.assertIn(
                str(run_root / 'eval' / 'external_base_ability.json'),
                command,
            )
            self.assertIn('--rollout-gpu-memory-utilization', command)
            self.assertIn('0.42', command)

    def test_determine_missing_lm_eval_labels_only_reports_missing(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_root = self.build_run_root(tmp_dir)
            baseline_results = (
                run_root
                / 'eval'
                / 'external_runs'
                / 'lm_eval_harness'
                / 'baseline'
            )
            baseline_results.mkdir(parents=True)
            write_json(
                baseline_results / 'results.json',
                {'results': {'hellaswag': {'acc_norm,none': 0.7}}},
            )
            plan = json.loads(
                (
                    run_root / 'eval' / 'lm_eval_harness_plan.json'
                ).read_text(encoding='utf-8')
            )
            self.assertEqual(
                determine_missing_lm_eval_labels(plan),
                ['global_step_50'],
            )

    def test_build_refresh_plan_command_accepts_device_and_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_root = self.build_run_root(tmp_dir)
            prereqs = type(
                'Prereqs',
                (),
                {
                    'run_spec_path': (
                        run_root / 'eval' / 'external_base_ability_run_spec.json'
                    )
                },
            )()
            command = build_refresh_plan_command(
                prereqs,
                lm_eval_device='npu',
                lm_eval_env_items=(
                    'HF_HOME=/root/.cache/huggingface',
                    'HF_HUB_OFFLINE=1',
                ),
            )
            self.assertIn('--device', command)
            self.assertIn('npu', command)
            self.assertEqual(command.count('--env'), 2)
            self.assertIn('HF_HUB_OFFLINE=1', command)

    def test_run_followup_waits_for_group_completion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_root = self.build_run_root(tmp_dir)
            waiting_root = Path(tmp_dir) / 'results' / 'splitlora' / 'unit'
            waiting_root.mkdir(parents=True)
            output_path = run_root / 'eval' / 'followup-status.json'
            status = run_followup(
                run_root=run_root,
                wait_run_roots=(waiting_root,),
                site_dir=None,
                lm_eval_device=None,
                lm_eval_env_items=(),
                dry_run=False,
                output_path=output_path,
            )
            self.assertEqual(status['status'], 'waiting_group')
            self.assertIn(str(waiting_root), status['waiting_for_run_roots'])

    def test_run_followup_dry_run_records_expected_steps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_root = self.build_run_root(tmp_dir)
            output_path = run_root / 'eval' / 'followup-status.json'
            status = run_followup(
                run_root=run_root,
                wait_run_roots=(run_root,),
                site_dir=None,
                lm_eval_device='npu',
                lm_eval_env_items=('HF_HUB_OFFLINE=1',),
                dry_run=True,
                output_path=output_path,
            )
            self.assertEqual(status['status'], 'succeeded')
            step_names = [step['name'] for step in status['steps']]
            self.assertEqual(
                step_names,
                [
                    'exports',
                    'refresh_plan',
                    'lm_eval',
                    'materialize',
                    'checkpoint_eval_with_base_ability',
                    'finalize_eval_outputs',
                ],
            )
            refresh_step = next(
                step for step in status['steps'] if step['name'] == 'refresh_plan'
            )
            self.assertIn('--device', refresh_step['command'])
            self.assertIn('npu', refresh_step['command'])
            self.assertIn('HF_HUB_OFFLINE=1', refresh_step['command'])
            self.assertTrue(output_path.is_file())

    def test_run_followup_short_circuits_when_already_done(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_root = self.build_run_root(tmp_dir)
            write_json(
                run_root / 'eval' / 'external_base_ability.json',
                {'scores': {'hellaswag': 0.7}},
            )
            write_json(
                run_root / 'metrics' / 'benchmark_result.json',
                {'base_ability': {'summary': {'current_mean': 0.7}}},
            )
            output_path = run_root / 'eval' / 'followup-status.json'
            status = run_followup(
                run_root=run_root,
                wait_run_roots=(run_root,),
                site_dir=None,
                lm_eval_device=None,
                lm_eval_env_items=(),
                dry_run=False,
                output_path=output_path,
            )
            self.assertEqual(status['status'], 'already_done')

    def test_run_followup_returns_already_running_when_lock_held(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_root = self.build_run_root(tmp_dir)
            lock_metadata, existing_lock, lock_path = acquire_followup_lock(
                run_root=run_root,
            )
            self.assertIsNotNone(lock_metadata)
            self.assertIsNone(existing_lock)
            try:
                status = run_followup(
                    run_root=run_root,
                    wait_run_roots=(run_root,),
                    site_dir=None,
                    lm_eval_device=None,
                    lm_eval_env_items=(),
                    dry_run=False,
                    output_path=run_root / 'eval' / 'followup-status.json',
                )
                self.assertEqual(status['status'], 'already_running')
                self.assertEqual(status['lock_path'], str(lock_path_for(run_root)))
                self.assertEqual(
                    status['existing_lock']['pid'],
                    os.getpid(),
                )
            finally:
                release_followup_lock(
                    lock_path=lock_path,
                    metadata=lock_metadata,
                )


if __name__ == '__main__':
    unittest.main()
