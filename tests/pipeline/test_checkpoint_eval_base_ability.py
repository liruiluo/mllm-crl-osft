from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from continual_reasoning_gym.base_ability import (
    ExternalBaseAbilityRunSpec,
    ExternalCheckpointSpec,
    materialize_external_base_ability_from_lm_eval_harness,
)
from continual_reasoning_gym.evaluation import (
    normalize_checkpoint_cl_payload,
)


class CheckpointEvalBaseAbilityTest(unittest.TestCase):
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
                            'acc_norm,none': hellaswag,
                        },
                        'truthfulqa_mc2': {
                            'acc_norm,none': truthfulqa,
                        },
                        'mmlu': {
                            'acc,none': mmlu,
                        },
                        'ifeval': {
                            'prompt_level_strict_acc,none': ifeval,
                        },
                        'winogrande': {
                            'acc,none': winogrande,
                        },
                        'humaneval': {
                            'pass@1,create_test': humaneval,
                        },
                    }
                }
            )
            + '\n',
            encoding='utf-8',
        )

    def test_normalize_checkpoint_payload_with_external_base_ability(
        self,
    ) -> None:
        payload = {
            'tasks': ['task_a'],
            'perf': [[0.5]],
            'cl_metrics': {
                'avg_success_rate': 0.5,
                'zero_shot_forward_transfer': None,
                'learning_forward_transfer': None,
                'backward_transfer': 0.0,
            },
            'base_ability': {
                'suite_ids': [
                    'hellaswag',
                    'truthfulqa',
                    'mmlu',
                    'ifeval',
                    'winogrande',
                    'humaneval',
                ],
                'task_names': [
                    'hellaswag',
                    'truthfulqa',
                    'mmlu',
                    'ifeval',
                    'winogrande',
                    'humaneval',
                ],
                'scores': [0.7, 0.6, 0.4, 0.5, 0.65, 0.3],
                'stage0_scores': [0.75, 0.65, 0.45, 0.55, 0.7, 0.35],
                'forgetting': 0.05,
            },
        }
        normalized = normalize_checkpoint_cl_payload('muon', payload)
        self.assertIn('base_ability', normalized)
        self.assertEqual(
            normalized['base_ability']['task_names'],
            [
                'hellaswag',
                'truthfulqa',
                'mmlu',
                'ifeval',
                'winogrande',
                'humaneval',
            ],
        )

    def test_external_base_ability_file_shape_matches_eval_merge_contract(
        self,
    ) -> None:
        payload = {
            'suite_ids': [
                'hellaswag',
                'truthfulqa',
                'mmlu',
                'ifeval',
                'winogrande',
                'humaneval',
            ],
            'task_names': [
                'hellaswag',
                'truthfulqa',
                'mmlu',
                'ifeval',
                'winogrande',
                'humaneval',
            ],
            'scores': [0.7, 0.6, 0.4, 0.5, 0.65, 0.3],
            'stage0_scores': [0.75, 0.65, 0.45, 0.55, 0.7, 0.35],
            'forgetting': 0.05,
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / 'external_base_ability.json'
            path.write_text(json.dumps(payload), encoding='utf-8')
            roundtrip = json.loads(path.read_text(encoding='utf-8'))
            self.assertEqual(roundtrip['suite_ids'], payload['suite_ids'])
            self.assertEqual(roundtrip['scores'], payload['scores'])

    def test_lm_eval_materialization_round_trips_into_benchmark_result(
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
                repo_root=tmp_root,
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
                        label='global_step_5',
                        checkpoint_dir=str(tmp_root / 'step5'),
                        global_step=5,
                        checkpoint_format='fsdp_sharded_actor',
                        export_required=True,
                        model_path_hint=None,
                        export_output_dir=str(tmp_root / 'export5'),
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
                hellaswag=0.70,
                truthfulqa=0.40,
                mmlu=0.50,
                ifeval=0.60,
                winogrande=0.70,
                humaneval=0.20,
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
            base_payload = (
                materialize_external_base_ability_from_lm_eval_harness(
                    spec,
                )
            )
            normalized = normalize_checkpoint_cl_payload(
                'muon',
                {
                    'tasks': ['task_a'],
                    'perf': [[0.5]],
                    'cl_metrics': {
                        'avg_success_rate': 0.5,
                        'zero_shot_forward_transfer': None,
                        'learning_forward_transfer': None,
                        'backward_transfer': 0.0,
                    },
                    'base_ability': base_payload,
                },
            )
            self.assertEqual(
                normalized['base_ability']['scores'],
                [0.73, 0.43, 0.54, 0.63, 0.75, 0.24],
            )
            self.assertEqual(
                normalized['base_ability']['stage0_scores'],
                [0.70, 0.40, 0.50, 0.60, 0.70, 0.20],
            )
            self.assertAlmostEqual(
                normalized['base_ability']['summary']['average_score'],
                sum(normalized['base_ability']['scores']) / 6,
            )


if __name__ == '__main__':
    unittest.main()
