from __future__ import annotations

import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

try:
    from omegaconf import OmegaConf
except ModuleNotFoundError:  # pragma: no cover
    OmegaConf = None

from continual_reasoning_gym.evaluation import checkpoint_eval


class CheckpointEvalSharedBaselineTest(unittest.TestCase):

    @unittest.skipIf(OmegaConf is None, 'omegaconf unavailable')
    def test_build_shared_baseline_source_config_strips_method_specific_state(
        self,
    ) -> None:
        task_config = OmegaConf.create(
            {
                'actor_rollout_ref': {
                    'model': {
                        'lora_rank': 128,
                        'lora_alpha': 128,
                        'target_modules': '.*(q_proj|v_proj)$',
                        'lora': {
                            'splitlora': {
                                'enabled': True,
                                'target_modules': ['q_proj', 'v_proj'],
                            }
                        },
                    },
                    'osft': {'enabled': True},
                },
                'data': {
                    'sampler': {'enabled': True},
                },
            }
        )

        adjusted = checkpoint_eval.build_shared_baseline_source_config(
            task_config,
            source_method_id='vanilla',
        )

        self.assertEqual(adjusted.actor_rollout_ref.model.lora_rank, 0)
        self.assertEqual(adjusted.actor_rollout_ref.model.lora_alpha, 0)
        self.assertIsNone(adjusted.actor_rollout_ref.model.target_modules)
        self.assertFalse(adjusted.data.sampler.enabled)
        self.assertFalse(adjusted.actor_rollout_ref.osft.enabled)
        self.assertFalse(
            adjusted.actor_rollout_ref.model.lora.splitlora.enabled
        )
        self.assertEqual(
            adjusted.actor_rollout_ref.model.lora.splitlora.target_modules,
            [],
        )

    def test_shared_baseline_cache_reuses_score_across_methods(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir) / 'workspace'
            benchmark_root = workspace_root / 'code' / 'continual-reasoning-gym'
            benchmark_root.mkdir(parents=True)
            task_config = object()
            cache_key_payload = {
                'schema_version': 1,
                'task_name': 'task_a',
                'task_payload': {'difficulty': 'easy', 'seed': 7},
                'metric': 'acc',
                'model_path': 'Qwen/Qwen3-4B',
                'dataset_size': 8,
                'max_prompt_length': 1024,
                'max_response_length': 1024,
                'custom_reward_function': 'pkg://continual_reasoning_gym.integration.reward_bridge',
                'trust_remote_code': False,
            }
            ray_shutdown = Mock()
            fake_ray = types.SimpleNamespace(shutdown=ray_shutdown)

            with patch.dict('sys.modules', {'ray': fake_ray}):
                with patch.object(
                    checkpoint_eval,
                    'build_shared_baseline_cache_payload',
                    return_value=cache_key_payload,
                ), patch.object(
                    checkpoint_eval,
                    'build_trainer',
                    return_value=object(),
                ) as build_trainer, patch.object(
                    checkpoint_eval,
                    'build_shared_baseline_source_config',
                    side_effect=lambda task_config, *, source_method_id: task_config,
                ), patch.object(
                    checkpoint_eval,
                    'validate_and_get_metrics',
                    return_value={
                        'val-core/reasoning_gym/acc/mean@1': 0.625,
                    },
                ) as validate:
                    score = checkpoint_eval.compute_and_cache_shared_baseline_score(
                        method_id='ewc',
                        repo_root=benchmark_root,
                        benchmark_root=benchmark_root,
                        task_config=task_config,
                        task_name='task_a',
                        metric='acc',
                    )

                self.assertEqual(score, 0.625)
                build_trainer.assert_called_once()
                self.assertEqual(
                    build_trainer.call_args.kwargs['method_id'],
                    'vanilla',
                )
                validate.assert_called_once()
                self.assertEqual(ray_shutdown.call_count, 1)

                with patch.object(
                    checkpoint_eval,
                    'build_shared_baseline_cache_payload',
                    return_value=cache_key_payload,
                ):
                    cache_path = checkpoint_eval.resolve_shared_baseline_cache_path(
                        benchmark_root=benchmark_root,
                        task_config=task_config,
                        task_name='task_a',
                        metric='acc',
                    )
                self.assertTrue(cache_path.is_file())
                cache_file_payload = json.loads(
                    cache_path.read_text(encoding='utf-8')
                )
                self.assertEqual(cache_file_payload['score'], 0.625)
                self.assertEqual(
                    cache_file_payload['source_method_id'],
                    'vanilla',
                )

                with patch.object(
                    checkpoint_eval,
                    'build_shared_baseline_cache_payload',
                    return_value=cache_key_payload,
                ), patch.object(
                    checkpoint_eval,
                    'build_shared_baseline_source_config',
                    side_effect=lambda task_config, *, source_method_id: task_config,
                ), patch.object(
                    checkpoint_eval,
                    'build_trainer',
                    side_effect=AssertionError('cache hit should skip trainer'),
                ), patch.object(
                    checkpoint_eval,
                    'validate_and_get_metrics',
                    side_effect=AssertionError(
                        'cache hit should skip validate'
                    ),
                ):
                    cached_score = (
                        checkpoint_eval.compute_and_cache_shared_baseline_score(
                            method_id='prompt_replay',
                            repo_root=benchmark_root,
                            benchmark_root=benchmark_root,
                            task_config=task_config,
                            task_name='task_a',
                            metric='acc',
                        )
                    )

                self.assertEqual(cached_score, 0.625)
                self.assertEqual(ray_shutdown.call_count, 1)


if __name__ == '__main__':
    unittest.main()
