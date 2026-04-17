from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from continual_reasoning_gym.orchestration import (
    prepare_experiment_from_payload,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class OrchestrationPrepareTest(unittest.TestCase):
    def test_prepare_from_payload_for_osft(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_root = Path(tmp_dir) / 'runs'
            payload = prepare_experiment_from_payload(
                {
                    'experiment_name': 'hydra_osft',
                    'task_config': '/tmp/fake-task.yaml',
                    'model_path': 'Qwen/Qwen3-4B',
                    'output_root': str(output_root),
                    'method': {
                        'name': 'osft',
                        'trainer_config_name': 'ppo_trainer',
                        'extra_overrides': ['data.train_batch_size=4'],
                        'osft': {
                            'rank_ratio': 0.25,
                            'target_patterns': ['q_proj'],
                            'initialize_osft': True,
                            'fsdp2_lazy_init': False,
                            'upcast_dtype': 'float32',
                            'output_dtype': 'bfloat16',
                        },
                    },
                }
            )

            self.assertEqual(payload['method_id'], 'osft')
            self.assertTrue(payload['eval_enabled'])
            run_root = output_root / 'osft' / 'hydra_osft'
            launch_manifest = json.loads(
                (
                    run_root / 'manifests' / 'launch.json'
                ).read_text(encoding='utf-8')
            )
            self.assertEqual(
                launch_manifest['command'][1],
                str(REPO_ROOT / 'tools' / 'run' / 'train_method_adapter.py'),
            )
            self.assertIn('--method-id', launch_manifest['command'])
            self.assertIn('osft', launch_manifest['command'])
            self.assertIn(
                '++actor_rollout_ref.osft.rank_ratio=0.25',
                launch_manifest['hydra_overrides'],
            )
            self.assertIn(
                'actor_rollout_ref.actor.fsdp_config.use_orig_params=True',
                launch_manifest['hydra_overrides'],
            )

    def test_prepare_from_payload_uses_common_model_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_root = Path(tmp_dir) / 'runs'
            payload = prepare_experiment_from_payload(
                {
                    'experiment_name': 'hydra_common_model',
                    'task_config': '/tmp/fake-task.yaml',
                    'output_root': str(output_root),
                    'common': {
                        'model': {
                            'path': 'Qwen/Qwen3-4B-Instruct',
                            'use_shm': False,
                        }
                    },
                    'method': {
                        'name': 'ewc',
                        'trainer_config_name': 'ppo_trainer',
                        'extra_overrides': [],
                    },
                }
            )

            self.assertEqual(payload['method_id'], 'ewc')
            run_root = output_root / 'ewc' / 'hydra_common_model'
            launch_manifest = json.loads(
                (
                    run_root / 'manifests' / 'launch.json'
                ).read_text(encoding='utf-8')
            )
            self.assertIn(
                'actor_rollout_ref.model.path=Qwen/Qwen3-4B-Instruct',
                launch_manifest['hydra_overrides'],
            )
            self.assertIn(
                'actor_rollout_ref.model.use_shm=false',
                launch_manifest['hydra_overrides'],
            )

    def test_prepare_from_payload_allows_common_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_root = Path(tmp_dir) / 'runs'
            payload = prepare_experiment_from_payload(
                {
                    'experiment_name': 'hydra_common_override',
                    'task_config': '/tmp/fake-task.yaml',
                    'model_path': 'Qwen/Qwen3-4B',
                    'output_root': str(output_root),
                    'common': {
                        'rollout': {'n': 7},
                        'trainer': {
                            'n_gpus_per_node': 8,
                            'ray_num_cpus': 128,
                        },
                    },
                    'method': {
                        'name': 'ewc',
                        'trainer_config_name': 'ppo_trainer',
                        'extra_overrides': [],
                    },
                }
            )

            self.assertEqual(payload['method_id'], 'ewc')
            run_root = output_root / 'ewc' / 'hydra_common_override'
            launch_manifest = json.loads(
                (
                    run_root / 'manifests' / 'launch.json'
                ).read_text(encoding='utf-8')
            )
            self.assertIn(
                'actor_rollout_ref.rollout.n=7',
                launch_manifest['hydra_overrides'],
            )
            self.assertIn(
                'trainer.n_gpus_per_node=8',
                launch_manifest['hydra_overrides'],
            )
            self.assertIn(
                'ray_kwargs.ray_init.num_cpus=128',
                launch_manifest['hydra_overrides'],
            )

    def test_prepare_from_payload_can_disable_eval(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_root = Path(tmp_dir) / 'runs'
            payload = prepare_experiment_from_payload(
                {
                    'experiment_name': 'generic_ewc',
                    'task_config': '/tmp/fake-task.yaml',
                    'model_path': 'Qwen/Qwen3-4B',
                    'output_root': str(output_root),
                    'eval_enabled': False,
                    'method': {
                        'name': 'ewc',
                        'trainer_config_name': 'ppo_trainer',
                        'extra_overrides': [],
                    },
                }
            )

            self.assertFalse(payload['eval_enabled'])
            run_root = output_root / 'ewc' / 'generic_ewc'
            self.assertFalse((run_root / 'manifests' / 'eval.json').exists())


if __name__ == '__main__':
    unittest.main()
