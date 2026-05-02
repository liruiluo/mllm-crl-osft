from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from continual_reasoning_gym.external_backends.lm_eval_harness import (
    build_lm_eval_harness_command,
    build_lm_eval_harness_plan,
    load_lm_eval_suite_scores,
    normalize_lm_eval_device,
    resolve_lm_eval_tasks,
)
from continual_reasoning_gym.base_ability import (
    ExternalBaseAbilityRunSpec,
    ExternalCheckpointSpec,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = (
    REPO_ROOT / 'tools' / 'prepare' / 'prepare_lm_eval_harness_external_eval.py'
)


class LMEvalHarnessAdapterTest(unittest.TestCase):
    def test_resolve_lm_eval_tasks_for_rls_razor(self) -> None:
        self.assertEqual(
            resolve_lm_eval_tasks(
                [
                    'hellaswag',
                    'truthfulqa',
                    'mmlu',
                    'ifeval',
                    'winogrande',
                    'humaneval',
                ]
            ),
            [
                'hellaswag',
                'truthfulqa_mc2',
                'mmlu',
                'ifeval',
                'winogrande',
                'humaneval',
            ],
        )

    def test_build_lm_eval_harness_command_confirms_unsafe_code(
        self,
    ) -> None:
        command = build_lm_eval_harness_command(
            model_ref='Qwen/Qwen3-4B',
            tasks=['hellaswag', 'humaneval'],
            output_path=Path('/tmp/out'),
        )
        self.assertIn('--confirm_run_unsafe_code', command)

    def test_build_lm_eval_harness_command_normalizes_npu_device(self) -> None:
        command = build_lm_eval_harness_command(
            model_ref='Qwen/Qwen3-4B',
            tasks=['hellaswag'],
            output_path=Path('/tmp/out'),
            device='npu',
            batch_size='1',
        )
        self.assertEqual(command[command.index('--device') + 1], 'npu:0')

    def test_normalize_lm_eval_device_preserves_indexed_devices(self) -> None:
        self.assertEqual(normalize_lm_eval_device('npu'), 'npu:0')
        self.assertEqual(normalize_lm_eval_device('NPU:3'), 'NPU:3')
        self.assertEqual(normalize_lm_eval_device('cuda:2'), 'cuda:2')

    def test_build_lm_eval_harness_plan_marks_export_required_checkpoints(
        self,
    ) -> None:
        spec = ExternalBaseAbilityRunSpec(
            method_id='muon',
            experiment_name='unit',
            probe_set='rls_razor',
            source_family='external_generic',
            suite_ids=['hellaswag', 'truthfulqa'],
            repo_root=REPO_ROOT,
            run_root=REPO_ROOT / 'tmp_runs' / 'muon' / 'unit',
            exp_dir=(
                REPO_ROOT
                / 'tmp_runs'
                / 'muon'
                / 'unit'
                / 'eval'
                / 'upstream_exp'
            ),
            model_path='Qwen/Qwen3-4B',
            checkpoints=[
                ExternalCheckpointSpec(
                    label='baseline',
                    checkpoint_dir=None,
                    global_step=None,
                    checkpoint_format='base_model_reference',
                    export_required=False,
                    model_path_hint='Qwen/Qwen3-4B',
                    export_output_dir=None,
                ),
                ExternalCheckpointSpec(
                    label='global_step_1',
                    checkpoint_dir='/tmp/global_step_1/actor',
                    global_step=1,
                    checkpoint_format='fsdp_sharded_actor',
                    export_required=True,
                    model_path_hint=None,
                    export_output_dir='/tmp/export/global_step_1',
                ),
            ],
            template_input_path=(
                REPO_ROOT
                / 'tmp_runs'
                / 'muon'
                / 'unit'
                / 'eval'
                / 'external_base_ability.template.json'
            ),
            merged_input_path=(
                REPO_ROOT
                / 'tmp_runs'
                / 'muon'
                / 'unit'
                / 'eval'
                / 'external_base_ability.json'
            ),
        )
        plan = build_lm_eval_harness_plan(
            spec,
            environment={'HF_ENDPOINT': 'https://hf-mirror.com'},
        )
        self.assertEqual(plan['backend'], 'lm_eval_harness')
        self.assertEqual(
            plan['lm_eval_tasks'],
            ['hellaswag', 'truthfulqa_mc2'],
        )
        self.assertEqual(
            plan['environment'],
            {'HF_ENDPOINT': 'https://hf-mirror.com'},
        )
        self.assertTrue(plan['checkpoint_plans'][0]['runnable'])
        self.assertFalse(plan['checkpoint_plans'][1]['runnable'])
        self.assertEqual(
            plan['checkpoint_plans'][1]['blocked_reason'],
            'export_required',
        )
        self.assertEqual(
            plan['checkpoint_plans'][1]['export_command'],
            [
                'python',
                '-m',
                'verl.model_merger',
                'merge',
                '--backend',
                'fsdp',
                '--local_dir',
                '/tmp/global_step_1/actor',
                '--target_dir',
                '/tmp/export/global_step_1',
            ],
        )

    def test_build_lm_eval_harness_plan_prefers_completed_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            export_dir = tmp_root / 'export' / 'global_step_1'
            export_dir.mkdir(parents=True)
            (export_dir / 'config.json').write_text('{}', encoding='utf-8')
            spec = ExternalBaseAbilityRunSpec(
                method_id='muon',
                experiment_name='unit',
                probe_set='rls_razor',
                source_family='external_generic',
                suite_ids=['hellaswag', 'truthfulqa'],
                repo_root=REPO_ROOT,
                run_root=tmp_root / 'runs' / 'muon' / 'unit',
                exp_dir=(
                    tmp_root
                    / 'runs'
                    / 'muon'
                    / 'unit'
                    / 'eval'
                    / 'upstream_exp'
                ),
                model_path='Qwen/Qwen3-4B',
                checkpoints=[
                    ExternalCheckpointSpec(
                        label='global_step_1',
                        checkpoint_dir=str(tmp_root / 'actor'),
                        global_step=1,
                        checkpoint_format='fsdp_sharded_actor',
                        export_required=True,
                        model_path_hint=None,
                        export_output_dir=str(export_dir),
                    ),
                ],
                template_input_path=tmp_root / 'template.json',
                merged_input_path=tmp_root / 'merged.json',
            )
            plan = build_lm_eval_harness_plan(spec)
            checkpoint_plan = plan['checkpoint_plans'][0]
            self.assertTrue(checkpoint_plan['runnable'])
            self.assertEqual(checkpoint_plan['model_ref'], str(export_dir))

    def test_build_lm_eval_harness_plan_sets_code_eval_env_for_humaneval(
        self,
    ) -> None:
        spec = ExternalBaseAbilityRunSpec(
            method_id='vanilla',
            experiment_name='unit',
            probe_set='rls_razor',
            source_family='external_generic',
            suite_ids=['hellaswag', 'humaneval'],
            repo_root=REPO_ROOT,
            run_root=REPO_ROOT / 'tmp_runs' / 'vanilla' / 'unit',
            exp_dir=(
                REPO_ROOT
                / 'tmp_runs'
                / 'vanilla'
                / 'unit'
                / 'eval'
                / 'upstream_exp'
            ),
            model_path='Qwen/Qwen3-4B',
            checkpoints=[
                ExternalCheckpointSpec(
                    label='baseline',
                    checkpoint_dir=None,
                    global_step=None,
                    checkpoint_format='base_model_reference',
                    export_required=False,
                    model_path_hint='Qwen/Qwen3-4B',
                    export_output_dir=None,
                ),
            ],
            template_input_path=(
                REPO_ROOT
                / 'tmp_runs'
                / 'vanilla'
                / 'unit'
                / 'eval'
                / 'external_base_ability.template.json'
            ),
            merged_input_path=(
                REPO_ROOT
                / 'tmp_runs'
                / 'vanilla'
                / 'unit'
                / 'eval'
                / 'external_base_ability.json'
            ),
        )
        plan = build_lm_eval_harness_plan(spec)
        self.assertEqual(
            plan['environment'],
            {'HF_ALLOW_CODE_EVAL': '1'},
        )
        baseline_command = plan['checkpoint_plans'][0]['command']
        self.assertIn('--confirm_run_unsafe_code', baseline_command)

    def test_prepare_lm_eval_harness_external_eval_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            run_spec_path = tmp_root / 'external_base_ability_run_spec.json'
            run_spec_path.write_text(
                json.dumps(
                    {
                        'method_id': 'muon',
                        'experiment_name': 'unit',
                        'probe_set': 'rls_razor',
                        'source_family': 'external_generic',
                        'suite_ids': ['hellaswag', 'truthfulqa'],
                        'repo_root': str(REPO_ROOT),
                        'run_root': str(tmp_root / 'runs' / 'muon' / 'unit'),
                        'exp_dir': str(
                            tmp_root
                            / 'runs'
                            / 'muon'
                            / 'unit'
                            / 'eval'
                            / 'upstream_exp'
                        ),
                        'model_path': 'Qwen/Qwen3-4B',
                        'checkpoints': [
                            {
                                'label': 'baseline',
                                'checkpoint_dir': None,
                                'global_step': None,
                                'checkpoint_format': 'base_model_reference',
                                'export_required': False,
                                'model_path_hint': 'Qwen/Qwen3-4B',
                                'export_output_dir': None,
                            }
                        ],
                        'template_input_path': str(
                            tmp_root
                            / 'runs'
                            / 'muon'
                            / 'unit'
                            / 'eval'
                            / 'external_base_ability.template.json'
                        ),
                        'merged_input_path': str(
                            tmp_root
                            / 'runs'
                            / 'muon'
                            / 'unit'
                            / 'eval'
                            / 'external_base_ability.json'
                        ),
                    }
                ),
                encoding='utf-8',
            )
            completed = subprocess.run(
                [
                    'python3',
                    str(SCRIPT_PATH),
                    '--run-spec',
                    str(run_spec_path),
                    '--env',
                    'HF_ENDPOINT=https://hf-mirror.com',
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            payload = json.loads(completed.stdout)
            self.assertEqual(payload['backend'], 'lm_eval_harness')
            self.assertEqual(
                payload['environment'],
                {'HF_ENDPOINT': 'https://hf-mirror.com'},
            )
            self.assertEqual(
                payload['checkpoint_plans'][0]['tasks'],
                ['hellaswag', 'truthfulqa_mc2'],
            )

    def test_prepare_lm_eval_harness_external_eval_cli_normalizes_npu(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            run_spec_path = tmp_root / 'external_base_ability_run_spec.json'
            run_spec_path.write_text(
                json.dumps(
                    {
                        'method_id': 'osft',
                        'experiment_name': 'unit',
                        'probe_set': 'canonical500',
                        'source_family': 'external_generic',
                        'suite_ids': ['hellaswag'],
                        'repo_root': str(REPO_ROOT),
                        'run_root': str(tmp_root / 'runs' / 'osft' / 'unit'),
                        'exp_dir': str(tmp_root / 'runs' / 'osft' / 'unit' / 'eval'),
                        'model_path': 'Qwen/Qwen3-4B',
                        'template_input_path': str(tmp_root / 'template.json'),
                        'merged_input_path': str(tmp_root / 'merged.json'),
                        'checkpoints': [
                            {
                                'label': 'baseline',
                                'checkpoint_dir': None,
                                'global_step': None,
                                'checkpoint_format': 'base_model_reference',
                                'export_required': False,
                                'model_path_hint': 'Qwen/Qwen3-4B',
                                'export_output_dir': None,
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
                    '--run-spec',
                    str(run_spec_path),
                    '--device',
                    'npu',
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            payload = json.loads(completed.stdout)
            command = payload['checkpoint_plans'][0]['command']
            self.assertEqual(command[command.index('--device') + 1], 'npu:0')
            self.assertEqual(command[command.index('--batch_size') + 1], '1')

    def test_load_lm_eval_suite_scores_uses_canonical_metric_keys(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            results_dir = Path(tmp_dir)
            (results_dir / 'results.json').write_text(
                json.dumps(
                    {
                        'results': {
                            'hellaswag': {
                                'acc,none': 0.61,
                                'acc_norm,none': 0.73,
                            },
                            'truthfulqa_mc2': {
                                'acc,none': 0.34,
                                'acc_norm,none': 0.41,
                            },
                            'mmlu': {
                                'acc,none': 0.52,
                            },
                            'ifeval': {
                                'inst_level_strict_acc,none': 0.62,
                                'prompt_level_strict_acc,none': 0.69,
                            },
                            'winogrande': {
                                'acc,none': 0.77,
                            },
                            'humaneval': {
                                'pass@1,none': 0.11,
                                'pass@1,create_test': 0.29,
                            },
                        }
                    }
                ),
                encoding='utf-8',
            )
            score_map = load_lm_eval_suite_scores(
                results_dir,
                suite_ids=[
                    'hellaswag',
                    'truthfulqa',
                    'mmlu',
                    'ifeval',
                    'winogrande',
                    'humaneval',
                ],
            )
            self.assertEqual(
                score_map,
                {
                    'hellaswag': 0.73,
                    'truthfulqa': 0.41,
                    'mmlu': 0.52,
                    'ifeval': 0.69,
                    'winogrande': 0.77,
                    'humaneval': 0.29,
                },
            )


if __name__ == '__main__':
    unittest.main()
