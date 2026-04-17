from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from continual_reasoning_gym.base_ability import (
    ExternalBaseAbilityRunSpec,
    ExternalCheckpointSpec,
    build_external_base_ability_payload,
    build_external_base_ability_run_spec,
    collect_lm_eval_harness_checkpoint_scores,
    materialize_external_base_ability_from_lm_eval_harness,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PREPARE_SCRIPT = REPO_ROOT / 'tools' / 'prepare' / 'prepare_external_base_ability_run.py'
BUILD_SCRIPT = REPO_ROOT / 'tools' / 'metrics' / 'build_external_base_ability_payload.py'
MATERIALIZE_SCRIPT = (
    REPO_ROOT
    / 'tools'
    / 'metrics'
    / 'materialize_lm_eval_harness_external_base_ability.py'
)


class ExternalBaseAbilityEvalTest(unittest.TestCase):
    @staticmethod
    def write_loadable_hf_model_dir(model_dir: Path) -> None:
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / 'config.json').write_text('{}\n', encoding='utf-8')
        (model_dir / 'model.safetensors.index.json').write_text(
            '{}\n',
            encoding='utf-8',
        )

    @staticmethod
    def write_lm_eval_results(
        results_dir: Path,
        *,
        hellaswag: float,
        truthfulqa: float,
        mmlu: float,
        ifeval: float,
        winogrande: float,
        humaneval: float,
    ) -> None:
        results_dir.mkdir(parents=True, exist_ok=True)
        (results_dir / 'results.json').write_text(
            json.dumps(
                {
                    'results': {
                        'hellaswag': {
                            'acc,none': round(hellaswag - 0.1, 6),
                            'acc_norm,none': hellaswag,
                        },
                        'truthfulqa_mc2': {
                            'acc,none': round(truthfulqa - 0.1, 6),
                            'acc_norm,none': truthfulqa,
                        },
                        'mmlu': {
                            'acc,none': mmlu,
                        },
                        'ifeval': {
                            'inst_level_strict_acc,none': round(
                                ifeval - 0.1,
                                6,
                            ),
                            'prompt_level_strict_acc,none': ifeval,
                        },
                        'winogrande': {
                            'acc,none': winogrande,
                        },
                        'humaneval': {
                            'pass@1,none': round(humaneval - 0.1, 6),
                            'pass@1,create_test': humaneval,
                        },
                    }
                }
            )
            + '\n',
            encoding='utf-8',
        )

    def test_build_external_base_ability_run_spec(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_root = Path(tmp_dir) / 'runs' / 'muon' / 'unit'
            exp_dir = run_root / 'eval' / 'upstream_exp'
            (exp_dir / 'global_step_1' / 'actor').mkdir(parents=True)
            (exp_dir / 'global_step_2' / 'actor').mkdir(parents=True)
            launch_manifest = {
                'method_id': 'muon',
                'experiment_name': 'unit',
                'repo_root': str(REPO_ROOT),
                'run_root': str(run_root),
                'hydra_overrides': [
                    'actor_rollout_ref.model.path=Qwen/Qwen3-4B'
                ],
            }
            eval_manifest = {
                'method_id': 'muon',
                'experiment_name': 'unit',
                'repo_root': str(REPO_ROOT),
                'run_root': str(run_root),
                'exp_dir': str(exp_dir),
                'base_ability': {
                    'enabled': True,
                    'source_family': 'external_generic',
                    'probe_set': 'rls_razor',
                    'suite_ids': [
                        'hellaswag',
                        'truthfulqa',
                        'mmlu',
                        'ifeval',
                        'winogrande',
                        'humaneval',
                    ],
                },
                'base_ability_template_path': str(
                    run_root / 'eval' / 'external_base_ability.template.json'
                ),
                'base_ability_input_path': str(
                    run_root / 'eval' / 'external_base_ability.json'
                ),
            }
            spec = build_external_base_ability_run_spec(
                launch_manifest=launch_manifest,
                eval_manifest=eval_manifest,
            )
            self.assertEqual(spec.model_path, 'Qwen/Qwen3-4B')
            self.assertEqual(
                [entry.label for entry in spec.checkpoints],
                ['baseline', 'global_step_1', 'global_step_2'],
            )
            self.assertEqual(
                spec.checkpoints[0].checkpoint_format,
                'base_model_reference',
            )
            self.assertFalse(spec.checkpoints[0].export_required)
            self.assertEqual(
                spec.checkpoints[0].model_path_hint,
                'Qwen/Qwen3-4B',
            )
            self.assertEqual(
                spec.checkpoints[1].checkpoint_format,
                'fsdp_sharded_actor',
            )
            self.assertTrue(spec.checkpoints[1].export_required)
            self.assertTrue(
                str(spec.checkpoints[1].export_output_dir).endswith(
                    'eval/external_models/global_step_1'
                )
            )
            self.assertEqual(
                spec.checkpoints[1].checkpoint_dir,
                str(exp_dir / 'global_step_1' / 'actor'),
            )
            self.assertEqual(
                spec.checkpoints[-1].checkpoint_dir,
                str(exp_dir / 'global_step_2' / 'actor'),
            )
            self.assertEqual(
                spec.checkpoints[-1].export_output_dir,
                str(run_root / 'eval' / 'external_models' / 'global_step_2'),
            )

    def test_build_external_base_ability_run_spec_prefers_hf_merged(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_root = Path(tmp_dir) / 'runs' / 'osft' / 'unit'
            exp_dir = run_root / 'eval' / 'upstream_exp'
            self.write_loadable_hf_model_dir(
                exp_dir / 'global_step_1' / 'huggingface_osft_merged'
            )
            launch_manifest = {
                'method_id': 'osft',
                'experiment_name': 'unit',
                'repo_root': str(REPO_ROOT),
                'run_root': str(run_root),
                'hydra_overrides': [
                    'actor_rollout_ref.model.path=Qwen/Qwen3-4B'
                ],
            }
            eval_manifest = {
                'method_id': 'osft',
                'experiment_name': 'unit',
                'repo_root': str(REPO_ROOT),
                'run_root': str(run_root),
                'exp_dir': str(exp_dir),
                'base_ability': {
                    'enabled': True,
                    'source_family': 'external_generic',
                    'probe_set': 'rls_razor',
                    'suite_ids': ['hellaswag', 'truthfulqa'],
                },
                'base_ability_template_path': str(
                    run_root / 'eval' / 'external_base_ability.template.json'
                ),
                'base_ability_input_path': str(
                    run_root / 'eval' / 'external_base_ability.json'
                ),
            }
            spec = build_external_base_ability_run_spec(
                launch_manifest=launch_manifest,
                eval_manifest=eval_manifest,
            )
            self.assertEqual(
                spec.checkpoints[-1].checkpoint_format,
                'hf_merged',
            )
            self.assertFalse(spec.checkpoints[-1].export_required)
            self.assertEqual(
                spec.checkpoints[-1].model_path_hint,
                str(exp_dir / 'global_step_1' / 'huggingface_osft_merged'),
            )

    def test_build_external_base_ability_run_spec_accepts_actor_huggingface(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_root = Path(tmp_dir) / 'runs' / 'ewc' / 'unit'
            exp_dir = run_root / 'eval' / 'upstream_exp'
            self.write_loadable_hf_model_dir(
                exp_dir
                / 'global_step_50'
                / 'actor'
                / 'huggingface'
            )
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
                'exp_dir': str(exp_dir),
                'base_ability': {
                    'enabled': True,
                    'source_family': 'external_generic',
                    'probe_set': 'rls_razor',
                    'suite_ids': ['hellaswag', 'truthfulqa'],
                },
            }
            spec = build_external_base_ability_run_spec(
                launch_manifest=launch_manifest,
                eval_manifest=eval_manifest,
            )
            self.assertEqual(
                spec.checkpoints[-1].checkpoint_format,
                'actor_huggingface',
            )
            self.assertFalse(spec.checkpoints[-1].export_required)
            self.assertEqual(
                spec.checkpoints[-1].model_path_hint,
                str(exp_dir / 'global_step_50' / 'actor' / 'huggingface'),
            )

    def test_build_external_base_ability_run_spec_prefers_actor_hf_merged(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_root = Path(tmp_dir) / 'runs' / 'osft' / 'unit'
            exp_dir = run_root / 'eval' / 'upstream_exp'
            self.write_loadable_hf_model_dir(
                exp_dir
                / 'global_step_50'
                / 'actor'
                / 'huggingface_osft_merged'
            )
            launch_manifest = {
                'method_id': 'osft',
                'experiment_name': 'unit',
                'repo_root': str(REPO_ROOT),
                'run_root': str(run_root),
                'hydra_overrides': [
                    'actor_rollout_ref.model.path=Qwen/Qwen3-4B'
                ],
            }
            eval_manifest = {
                'method_id': 'osft',
                'experiment_name': 'unit',
                'repo_root': str(REPO_ROOT),
                'run_root': str(run_root),
                'exp_dir': str(exp_dir),
                'base_ability': {
                    'enabled': True,
                    'source_family': 'external_generic',
                    'probe_set': 'rls_razor',
                    'suite_ids': ['hellaswag', 'truthfulqa'],
                },
            }
            spec = build_external_base_ability_run_spec(
                launch_manifest=launch_manifest,
                eval_manifest=eval_manifest,
            )
            self.assertEqual(
                spec.checkpoints[-1].checkpoint_format,
                'hf_merged',
            )
            self.assertFalse(spec.checkpoints[-1].export_required)
            self.assertEqual(
                spec.checkpoints[-1].model_path_hint,
                str(
                    exp_dir
                    / 'global_step_50'
                    / 'actor'
                    / 'huggingface_osft_merged'
                ),
            )

    def test_build_external_base_ability_run_spec_rejects_tokenizer_actor_hf(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_root = Path(tmp_dir) / 'runs' / 'osft' / 'unit'
            exp_dir = run_root / 'eval' / 'upstream_exp'
            actor_hf_dir = (
                exp_dir
                / 'global_step_50'
                / 'actor'
                / 'huggingface'
            )
            actor_hf_dir.mkdir(parents=True)
            (actor_hf_dir / 'config.json').write_text(
                '{}\n',
                encoding='utf-8',
            )
            launch_manifest = {
                'method_id': 'osft',
                'experiment_name': 'unit',
                'repo_root': str(REPO_ROOT),
                'run_root': str(run_root),
                'hydra_overrides': [
                    'actor_rollout_ref.model.path=Qwen/Qwen3-4B'
                ],
            }
            eval_manifest = {
                'method_id': 'osft',
                'experiment_name': 'unit',
                'repo_root': str(REPO_ROOT),
                'run_root': str(run_root),
                'exp_dir': str(exp_dir),
                'base_ability': {
                    'enabled': True,
                    'source_family': 'external_generic',
                    'probe_set': 'rls_razor',
                    'suite_ids': ['hellaswag', 'truthfulqa'],
                },
            }
            spec = build_external_base_ability_run_spec(
                launch_manifest=launch_manifest,
                eval_manifest=eval_manifest,
            )
            self.assertEqual(
                spec.checkpoints[-1].checkpoint_format,
                'fsdp_sharded_actor',
            )
            self.assertTrue(spec.checkpoints[-1].export_required)
            self.assertEqual(
                spec.checkpoints[-1].checkpoint_dir,
                str(exp_dir / 'global_step_50' / 'actor'),
            )

    def test_build_external_base_ability_run_spec_falls_back_to_checkpoints(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_root = Path(tmp_dir) / 'runs' / 'ewc' / 'unit'
            exp_dir = run_root / 'eval' / 'upstream_exp'
            checkpoints_dir = run_root / 'checkpoints'
            self.write_loadable_hf_model_dir(
                checkpoints_dir
                / 'global_step_50'
                / 'actor'
                / 'huggingface'
            )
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
                'exp_dir': str(exp_dir),
                'base_ability': {
                    'enabled': True,
                    'source_family': 'external_generic',
                    'probe_set': 'rls_razor',
                    'suite_ids': ['hellaswag', 'truthfulqa'],
                },
            }
            spec = build_external_base_ability_run_spec(
                launch_manifest=launch_manifest,
                eval_manifest=eval_manifest,
            )
            self.assertEqual(spec.exp_dir, checkpoints_dir.resolve())
            self.assertEqual(
                [entry.label for entry in spec.checkpoints],
                ['baseline', 'global_step_50'],
            )
            self.assertEqual(
                spec.checkpoints[-1].checkpoint_format,
                'actor_huggingface',
            )
            self.assertEqual(
                spec.checkpoints[-1].model_path_hint,
                str(
                    checkpoints_dir
                    / 'global_step_50'
                    / 'actor'
                    / 'huggingface'
                ),
            )

    def test_build_external_base_ability_run_spec_accepts_override(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_root = Path(tmp_dir) / 'runs' / 'muon' / 'unit'
            exp_dir = run_root / 'eval' / 'upstream_exp'
            (exp_dir / 'global_step_1' / 'actor').mkdir(parents=True)
            launch_manifest = {
                'method_id': 'muon',
                'experiment_name': 'unit',
                'repo_root': str(REPO_ROOT),
                'run_root': str(run_root),
                'hydra_overrides': [
                    'actor_rollout_ref.model.path=Qwen/Qwen3-4B'
                ],
            }
            eval_manifest = {
                'method_id': 'muon',
                'experiment_name': 'unit',
                'repo_root': str(REPO_ROOT),
                'run_root': str(run_root),
                'exp_dir': str(exp_dir),
            }
            spec = build_external_base_ability_run_spec(
                launch_manifest=launch_manifest,
                eval_manifest=eval_manifest,
                base_ability_override={
                    'enabled': True,
                    'source_family': 'external_generic',
                    'probe_set': 'rls_razor',
                    'suite_ids': ['hellaswag', 'truthfulqa'],
                },
            )
            self.assertEqual(spec.probe_set, 'rls_razor')
            self.assertEqual(spec.suite_ids, ['hellaswag', 'truthfulqa'])
            self.assertEqual(
                spec.template_input_path,
                (
                    run_root
                    / 'eval'
                    / 'external_base_ability.template.json'
                ).resolve(),
            )
            self.assertEqual(
                spec.merged_input_path,
                (run_root / 'eval' / 'external_base_ability.json').resolve(),
            )
            self.assertEqual(
                spec.checkpoints[1].export_output_dir,
                str(run_root / 'eval' / 'external_models' / 'global_step_1'),
            )

    def test_build_external_base_ability_run_spec_uses_defaults_for_none_paths(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_root = Path(tmp_dir) / 'runs' / 'muon' / 'unit'
            exp_dir = run_root / 'eval' / 'upstream_exp'
            (exp_dir / 'global_step_1' / 'actor').mkdir(parents=True)
            launch_manifest = {
                'method_id': 'muon',
                'experiment_name': 'unit',
                'repo_root': str(REPO_ROOT),
                'run_root': str(run_root),
                'hydra_overrides': [
                    'actor_rollout_ref.model.path=Qwen/Qwen3-4B'
                ],
            }
            eval_manifest = {
                'method_id': 'muon',
                'experiment_name': 'unit',
                'repo_root': str(REPO_ROOT),
                'run_root': str(run_root),
                'exp_dir': str(exp_dir),
                'base_ability': {
                    'enabled': True,
                    'source_family': 'external_generic',
                    'probe_set': 'rls_razor',
                    'suite_ids': ['hellaswag'],
                },
                'base_ability_template_path': None,
                'base_ability_input_path': None,
            }
            spec = build_external_base_ability_run_spec(
                launch_manifest=launch_manifest,
                eval_manifest=eval_manifest,
            )
            self.assertEqual(
                spec.template_input_path,
                (
                    run_root
                    / 'eval'
                    / 'external_base_ability.template.json'
                ).resolve(),
            )
            self.assertEqual(
                spec.merged_input_path,
                (run_root / 'eval' / 'external_base_ability.json').resolve(),
            )

    def test_build_external_base_ability_payload(self) -> None:
        payload = build_external_base_ability_payload(
            source_family='external_generic',
            probe_set='rls_razor',
            suite_ids=[
                'hellaswag',
                'truthfulqa',
            ],
            checkpoint_scores={
                'baseline': {
                    'hellaswag': 0.7,
                    'truthfulqa': 0.6,
                },
                'global_step_1': {
                    'hellaswag': 0.72,
                    'truthfulqa': 0.58,
                },
            },
        )
        self.assertEqual(
            payload['checkpoint_labels'],
            ['baseline', 'global_step_1'],
        )
        self.assertEqual(payload['scores'], [0.72, 0.58])
        self.assertEqual(payload['stage0_scores'], [0.7, 0.6])

    def test_build_external_base_ability_run_spec_sorts_global_steps(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_root = Path(tmp_dir) / 'runs' / 'muon' / 'unit'
            exp_dir = run_root / 'eval' / 'upstream_exp'
            (exp_dir / 'global_step_10' / 'actor').mkdir(parents=True)
            (exp_dir / 'global_step_2' / 'actor').mkdir(parents=True)
            launch_manifest = {
                'method_id': 'muon',
                'experiment_name': 'unit',
                'repo_root': str(REPO_ROOT),
                'run_root': str(run_root),
                'hydra_overrides': [
                    'actor_rollout_ref.model.path=Qwen/Qwen3-4B'
                ],
            }
            eval_manifest = {
                'method_id': 'muon',
                'experiment_name': 'unit',
                'repo_root': str(REPO_ROOT),
                'run_root': str(run_root),
                'exp_dir': str(exp_dir),
                'base_ability': {
                    'enabled': True,
                    'source_family': 'external_generic',
                    'probe_set': 'rls_razor',
                    'suite_ids': ['hellaswag', 'truthfulqa'],
                },
            }
            spec = build_external_base_ability_run_spec(
                launch_manifest=launch_manifest,
                eval_manifest=eval_manifest,
            )
            self.assertEqual(
                [entry.label for entry in spec.checkpoints],
                ['baseline', 'global_step_2', 'global_step_10'],
            )

    def test_build_external_base_ability_payload_uses_latest_global_step(
        self,
    ) -> None:
        payload = build_external_base_ability_payload(
            source_family='external_generic',
            probe_set='rls_razor',
            suite_ids=['hellaswag', 'truthfulqa'],
            checkpoint_scores={
                'baseline': {
                    'hellaswag': 0.7,
                    'truthfulqa': 0.6,
                },
                'global_step_10': {
                    'hellaswag': 0.8,
                    'truthfulqa': 0.7,
                },
                'global_step_2': {
                    'hellaswag': 0.72,
                    'truthfulqa': 0.58,
                },
            },
        )
        self.assertEqual(
            payload['checkpoint_labels'],
            ['baseline', 'global_step_2', 'global_step_10'],
        )
        self.assertEqual(payload['scores'], [0.8, 0.7])
        self.assertEqual(payload['stage0_scores'], [0.7, 0.6])

    def test_prepare_external_base_ability_run_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_root = Path(tmp_dir) / 'runs' / 'muon' / 'unit'
            (run_root / 'manifests').mkdir(parents=True)
            exp_dir = run_root / 'eval' / 'upstream_exp'
            (exp_dir / 'global_step_1').mkdir(parents=True)
            launch_manifest = {
                'method_id': 'muon',
                'experiment_name': 'unit',
                'repo_root': str(REPO_ROOT),
                'run_root': str(run_root),
                'hydra_overrides': [
                    'actor_rollout_ref.model.path=Qwen/Qwen3-4B'
                ],
            }
            eval_manifest = {
                'method_id': 'muon',
                'experiment_name': 'unit',
                'repo_root': str(REPO_ROOT),
                'run_root': str(run_root),
                'exp_dir': str(exp_dir),
                'base_ability': {
                    'enabled': True,
                    'source_family': 'external_generic',
                    'probe_set': 'rls_razor',
                    'suite_ids': ['hellaswag', 'truthfulqa'],
                },
                'base_ability_template_path': str(
                    run_root / 'eval' / 'external_base_ability.template.json'
                ),
                'base_ability_input_path': str(
                    run_root / 'eval' / 'external_base_ability.json'
                ),
            }
            (run_root / 'manifests' / 'launch.json').write_text(
                json.dumps(launch_manifest), encoding='utf-8'
            )
            (run_root / 'manifests' / 'eval.json').write_text(
                json.dumps(eval_manifest), encoding='utf-8'
            )
            completed = subprocess.run(
                [
                    'python3',
                    str(PREPARE_SCRIPT),
                    '--run-root',
                    str(run_root),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertTrue(
                (
                    run_root / 'eval' / 'external_base_ability_run_spec.json'
                ).is_file()
            )
            self.assertIn('checkpoints', completed.stdout)

    def test_prepare_external_base_ability_run_cli_accepts_override(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_root = Path(tmp_dir) / 'runs' / 'muon' / 'unit'
            (run_root / 'manifests').mkdir(parents=True)
            exp_dir = run_root / 'eval' / 'upstream_exp'
            (exp_dir / 'global_step_1').mkdir(parents=True)
            launch_manifest = {
                'method_id': 'muon',
                'experiment_name': 'unit',
                'repo_root': str(REPO_ROOT),
                'run_root': str(run_root),
                'hydra_overrides': [
                    'actor_rollout_ref.model.path=Qwen/Qwen3-4B'
                ],
            }
            eval_manifest = {
                'method_id': 'muon',
                'experiment_name': 'unit',
                'repo_root': str(REPO_ROOT),
                'run_root': str(run_root),
                'exp_dir': str(exp_dir),
                'base_ability_template_path': str(
                    run_root / 'eval' / 'external_base_ability.template.json'
                ),
                'base_ability_input_path': str(
                    run_root / 'eval' / 'external_base_ability.json'
                ),
            }
            (run_root / 'manifests' / 'launch.json').write_text(
                json.dumps(launch_manifest), encoding='utf-8'
            )
            (run_root / 'manifests' / 'eval.json').write_text(
                json.dumps(eval_manifest), encoding='utf-8'
            )
            completed = subprocess.run(
                [
                    'python3',
                    str(PREPARE_SCRIPT),
                    '--run-root',
                    str(run_root),
                    '--probe-set',
                    'rls_razor',
                    '--source-family',
                    'external_generic',
                    '--suite-id',
                    'hellaswag',
                    '--suite-id',
                    'truthfulqa',
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            payload = json.loads(completed.stdout)
            self.assertEqual(payload['probe_set'], 'rls_razor')
            self.assertEqual(payload['suite_ids'], ['hellaswag', 'truthfulqa'])

    def test_build_external_base_ability_payload_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            input_path = tmp_root / 'external_checkpoint_scores.json'
            output_path = tmp_root / 'external_base_ability.json'
            input_path.write_text(
                json.dumps(
                    {
                        'source_family': 'external_generic',
                        'probe_set': 'rls_razor',
                        'suite_ids': ['hellaswag', 'truthfulqa'],
                        'checkpoint_scores': {
                            'baseline': {
                                'hellaswag': 0.7,
                                'truthfulqa': 0.6,
                            },
                            'global_step_2': {
                                'hellaswag': 0.72,
                                'truthfulqa': 0.58,
                            },
                        },
                    }
                ),
                encoding='utf-8',
            )
            completed = subprocess.run(
                [
                    'python3',
                    str(BUILD_SCRIPT),
                    '--input',
                    str(input_path),
                    '--output',
                    str(output_path),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            payload = json.loads(output_path.read_text(encoding='utf-8'))
            self.assertEqual(payload['scores'], [0.72, 0.58])
            self.assertEqual(payload['stage0_scores'], [0.7, 0.6])
            self.assertIn('checkpoint_labels', completed.stdout)

    def test_collect_lm_eval_harness_checkpoint_scores(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            spec = ExternalBaseAbilityRunSpec(
                method_id='muon',
                experiment_name='unit',
                probe_set='rls_razor',
                source_family='external_generic',
                suite_ids=[
                    'hellaswag',
                    'truthfulqa',
                    'mmlu',
                    'ifeval',
                    'winogrande',
                    'humaneval',
                ],
                repo_root=REPO_ROOT,
                run_root=tmp_root / 'runs' / 'muon' / 'unit',
                exp_dir=tmp_root / 'runs' / 'muon' / 'unit' / 'eval',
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
                        label='global_step_50',
                        checkpoint_dir=str(tmp_root / 'actor'),
                        global_step=50,
                        checkpoint_format='fsdp_sharded_actor',
                        export_required=True,
                        model_path_hint=None,
                        export_output_dir=str(tmp_root / 'export'),
                    ),
                ],
                template_input_path=tmp_root / 'template.json',
                merged_input_path=tmp_root / 'external_base_ability.json',
            )
            results_root = (
                tmp_root / 'runs' / 'muon' / 'unit' / 'eval' / 'external_runs'
                / 'lm_eval_harness'
            )
            self.write_lm_eval_results(
                results_root / 'baseline',
                hellaswag=0.71,
                truthfulqa=0.44,
                mmlu=0.52,
                ifeval=0.61,
                winogrande=0.73,
                humaneval=0.22,
            )
            self.write_lm_eval_results(
                results_root / 'global_step_50',
                hellaswag=0.75,
                truthfulqa=0.47,
                mmlu=0.56,
                ifeval=0.66,
                winogrande=0.77,
                humaneval=0.25,
            )
            checkpoint_scores = collect_lm_eval_harness_checkpoint_scores(spec)
            self.assertEqual(
                checkpoint_scores['baseline'],
                {
                    'hellaswag': 0.71,
                    'truthfulqa': 0.44,
                    'mmlu': 0.52,
                    'ifeval': 0.61,
                    'winogrande': 0.73,
                    'humaneval': 0.22,
                },
            )
            self.assertEqual(
                checkpoint_scores['global_step_50']['humaneval'],
                0.25,
            )

    def test_materialize_external_base_ability_from_lm_eval_harness(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            run_root = tmp_root / 'runs' / 'muon' / 'unit'
            spec = ExternalBaseAbilityRunSpec(
                method_id='muon',
                experiment_name='unit',
                probe_set='rls_razor',
                source_family='external_generic',
                suite_ids=[
                    'hellaswag',
                    'truthfulqa',
                    'mmlu',
                    'ifeval',
                    'winogrande',
                    'humaneval',
                ],
                repo_root=REPO_ROOT,
                run_root=run_root,
                exp_dir=run_root / 'eval',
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
                        label='global_step_2',
                        checkpoint_dir=str(tmp_root / 'step2'),
                        global_step=2,
                        checkpoint_format='fsdp_sharded_actor',
                        export_required=True,
                        model_path_hint=None,
                        export_output_dir=str(tmp_root / 'export2'),
                    ),
                    ExternalCheckpointSpec(
                        label='global_step_10',
                        checkpoint_dir=str(tmp_root / 'step10'),
                        global_step=10,
                        checkpoint_format='fsdp_sharded_actor',
                        export_required=True,
                        model_path_hint=None,
                        export_output_dir=str(tmp_root / 'export10'),
                    ),
                ],
                template_input_path=run_root / 'eval' / 'template.json',
                merged_input_path=(
                    run_root / 'eval' / 'external_base_ability.json'
                ),
            )
            results_root = (
                run_root / 'eval' / 'external_runs' / 'lm_eval_harness'
            )
            self.write_lm_eval_results(
                results_root / 'baseline',
                hellaswag=0.71,
                truthfulqa=0.44,
                mmlu=0.52,
                ifeval=0.61,
                winogrande=0.73,
                humaneval=0.22,
            )
            self.write_lm_eval_results(
                results_root / 'global_step_2',
                hellaswag=0.74,
                truthfulqa=0.46,
                mmlu=0.54,
                ifeval=0.63,
                winogrande=0.75,
                humaneval=0.24,
            )
            self.write_lm_eval_results(
                results_root / 'global_step_10',
                hellaswag=0.77,
                truthfulqa=0.49,
                mmlu=0.57,
                ifeval=0.67,
                winogrande=0.78,
                humaneval=0.27,
            )
            checkpoint_scores_path = (
                run_root / 'eval' / 'external_checkpoint_scores.json'
            )
            payload = materialize_external_base_ability_from_lm_eval_harness(
                spec,
                checkpoint_scores_output_path=checkpoint_scores_path,
            )
            self.assertEqual(
                payload['checkpoint_labels'],
                ['baseline', 'global_step_2', 'global_step_10'],
            )
            self.assertEqual(
                payload['scores'],
                [0.77, 0.49, 0.57, 0.67, 0.78, 0.27],
            )
            self.assertEqual(
                payload['stage0_scores'],
                [0.71, 0.44, 0.52, 0.61, 0.73, 0.22],
            )
            self.assertAlmostEqual(
                payload['forgetting'],
                (sum(payload['stage0_scores']) - sum(payload['scores'])) / 6,
            )
            self.assertTrue(spec.merged_input_path.is_file())
            self.assertTrue(checkpoint_scores_path.is_file())

    def test_materialize_lm_eval_harness_external_base_ability_cli(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            run_root = tmp_root / 'runs' / 'muon' / 'unit'
            run_spec_path = tmp_root / 'external_base_ability_run_spec.json'
            output_path = run_root / 'eval' / 'external_base_ability.json'
            checkpoint_scores_path = (
                run_root / 'eval' / 'external_checkpoint_scores.json'
            )
            payload = {
                'method_id': 'muon',
                'experiment_name': 'unit',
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
                'repo_root': str(REPO_ROOT),
                'run_root': str(run_root),
                'exp_dir': str(run_root / 'eval'),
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
                    },
                    {
                        'label': 'global_step_5',
                        'checkpoint_dir': str(tmp_root / 'step5'),
                        'global_step': 5,
                        'checkpoint_format': 'fsdp_sharded_actor',
                        'export_required': True,
                        'model_path_hint': None,
                        'export_output_dir': str(tmp_root / 'export5'),
                    },
                ],
                'template_input_path': str(
                    run_root / 'eval' / 'template.json'
                ),
                'merged_input_path': str(output_path),
            }
            run_spec_path.write_text(
                json.dumps(payload),
                encoding='utf-8',
            )
            results_root = (
                run_root / 'eval' / 'external_runs' / 'lm_eval_harness'
            )
            self.write_lm_eval_results(
                results_root / 'baseline',
                hellaswag=0.7,
                truthfulqa=0.4,
                mmlu=0.5,
                ifeval=0.6,
                winogrande=0.7,
                humaneval=0.2,
            )
            self.write_lm_eval_results(
                results_root / 'global_step_5',
                hellaswag=0.73,
                truthfulqa=0.43,
                mmlu=0.54,
                ifeval=0.63,
                winogrande=0.75,
                humaneval=0.24,
            )
            completed = subprocess.run(
                [
                    'python3',
                    str(MATERIALIZE_SCRIPT),
                    '--run-spec',
                    str(run_spec_path),
                    '--checkpoint-scores-output',
                    str(checkpoint_scores_path),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            merged_payload = json.loads(
                output_path.read_text(encoding='utf-8')
            )
            self.assertEqual(
                merged_payload['scores'],
                [0.73, 0.43, 0.54, 0.63, 0.75, 0.24],
            )
            self.assertIn('checkpoint_labels', completed.stdout)
            checkpoint_payload = json.loads(
                checkpoint_scores_path.read_text(encoding='utf-8')
            )
            self.assertEqual(
                checkpoint_payload['checkpoint_scores']['baseline']['mmlu'],
                0.5,
            )


if __name__ == '__main__':
    unittest.main()
