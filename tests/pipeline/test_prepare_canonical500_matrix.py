from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from continual_reasoning_gym.core.adapters.splitlora.utils import SplitLoRAConfig
from tools.prepare.prepare_canonical500_matrix import (
    BASE_ABILITY_CONFIG_PATH,
    METHOD_CONFIG_ROOT,
    METHOD_IDS,
    build_base_ability_payload,
    main,
)


class PrepareCanonical500MatrixTest(unittest.TestCase):
    def test_all_method_ids_have_method_yaml(self) -> None:
        for method_id in METHOD_IDS:
            self.assertTrue(
                (METHOD_CONFIG_ROOT / f'{method_id}.yaml').exists(),
                msg=f'missing conf/method/{method_id}.yaml',
            )

    def test_base_ability_payload_loads_from_conf(self) -> None:
        self.assertTrue(BASE_ABILITY_CONFIG_PATH.exists())
        payload = build_base_ability_payload(enabled=True)
        self.assertTrue(payload['enabled'])
        self.assertEqual(payload['probe_set'], 'rls_razor')
        self.assertEqual(
            payload['suite_ids'],
            [
                'hellaswag',
                'truthfulqa',
                'mmlu',
                'ifeval',
                'winogrande',
                'humaneval',
            ],
        )

    def run_main(self, argv: list[str]) -> int:
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            return main(argv)

    def test_prepare_selected_methods_with_runtime_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_root = Path(tmpdir) / 'results'
            rc = self.run_main(
                [
                    '--output-root',
                    str(output_root),
                    '--label',
                    'canonical500_test',
                    '--gpu-count',
                    '8',
                    '--cpu-count',
                    '128',
                    '--method',
                    'osft',
                    '--method',
                    'splitlora',
                ]
            )
            self.assertEqual(rc, 0)

            osft_launch = json.loads(
                (
                    output_root
                    / 'osft'
                    / 'osft_canonical500_test'
                    / 'manifests'
                    / 'launch.json'
                ).read_text(encoding='utf-8')
            )
            split_launch = json.loads(
                (
                    output_root
                    / 'splitlora'
                    / 'splitlora_canonical500_test'
                    / 'manifests'
                    / 'launch.json'
                ).read_text(encoding='utf-8')
            )

            self.assertEqual(
                osft_launch['protocol_reference']['reference_name'],
                'crl_tasks_algorithmic_qwen3_4b_grpo_fsdp_vllm_910b.sh',
            )
            self.assertEqual(
                osft_launch['protocol_reference']['defaults'][
                    'total_training_steps'
                ],
                500,
            )
            self.assertIn(
                'trainer.n_gpus_per_node=8',
                osft_launch['hydra_overrides'],
            )
            self.assertIn(
                'ray_kwargs.ray_init.num_cpus=128',
                osft_launch['hydra_overrides'],
            )
            self.assertFalse(osft_launch['base_ability']['enabled'])
            self.assertNotIn(
                'actor_rollout_ref.model.target_modules=".*(q_proj|k_proj|v_proj|o_proj)$"',
                split_launch['hydra_overrides'],
            )
            self.assertFalse(
                any(
                    override.startswith(
                        '++actor_rollout_ref.model.lora.splitlora.target_modules='
                    )
                    for override in split_launch['hydra_overrides']
                )
            )
            self.assertIn(
                'actor_rollout_ref.actor.optim.lr=1e-06',
                split_launch['hydra_overrides'],
            )
            self.assertEqual(
                [
                    override
                    for override in split_launch['hydra_overrides']
                    if override.startswith(
                        'actor_rollout_ref.actor.optim.lr='
                    )
                ],
                ['actor_rollout_ref.actor.optim.lr=1e-06'],
            )
            self.assertIn(
                'actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8',
                split_launch['hydra_overrides'],
            )
            self.assertIn(
                'actor_rollout_ref.rollout.gpu_memory_utilization=0.35',
                split_launch['hydra_overrides'],
            )
            self.assertIn(
                'actor_rollout_ref.rollout.max_model_len=2048',
                split_launch['hydra_overrides'],
            )
            self.assertFalse(
                any(
                    override.startswith('rollout.')
                    for override in split_launch['hydra_overrides']
                )
            )

    def test_prepare_prompt_replay_uses_canonical_micro_batch(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_root = Path(tmpdir) / 'results'
            rc = self.run_main(
                [
                    '--output-root',
                    str(output_root),
                    '--label',
                    'canonical500_prompt_replay',
                    '--method',
                    'prompt_replay',
                ]
            )
            self.assertEqual(rc, 0)

            launch = json.loads(
                (
                    output_root
                    / 'prompt_replay'
                    / 'prompt_replay_canonical500_prompt_replay'
                    / 'manifests'
                    / 'launch.json'
                ).read_text(encoding='utf-8')
            )
            self.assertIn(
                'actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8',
                launch['hydra_overrides'],
            )
            self.assertEqual(
                [
                    override
                    for override in launch['hydra_overrides']
                    if override.startswith(
                        'actor_rollout_ref.actor.optim.lr='
                    )
                ],
                ['actor_rollout_ref.actor.optim.lr=1e-06'],
            )


    def test_prepare_splitlora_preserves_upstream_all_linear_default(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_root = Path(tmpdir) / 'results'
            rc = self.run_main(
                [
                    '--output-root',
                    str(output_root),
                    '--label',
                    'canonical500_splitlora_default',
                    '--method',
                    'splitlora',
                ]
            )
            self.assertEqual(rc, 0)

            split_launch = json.loads(
                (
                    output_root
                    / 'splitlora'
                    / 'splitlora_canonical500_splitlora_default'
                    / 'manifests'
                    / 'launch.json'
                ).read_text(encoding='utf-8')
            )
            overrides = split_launch['hydra_overrides']
            self.assertFalse(
                any(
                    override.startswith('actor_rollout_ref.model.target_modules=')
                    for override in overrides
                )
            )
            self.assertFalse(
                any(
                    override.startswith(
                        '++actor_rollout_ref.model.lora.splitlora.target_modules='
                    )
                    for override in overrides
                )
            )


    def test_empty_splitlora_target_module_list_preserves_all_linear(
        self,
    ) -> None:
        config = SplitLoRAConfig.from_mapping(
            {
                'include_mlp': False,
                'target_modules': [],
            }
        )
        self.assertIsNone(config.target_modules)

    def test_splitlora_defaults_match_snapshot_frontier(
        self,
    ) -> None:
        config = SplitLoRAConfig.from_mapping(None)
        self.assertEqual(config.rank, 128)
        self.assertEqual(config.alpha, 128.0)
        self.assertEqual(config.split_alpha, 10.0)
        self.assertEqual(config.max_basis_size, 32)
        self.assertEqual(config.basis_cap_policy, 'head')

    def test_prepare_splitlora_ascend_profile_keeps_reference_rollout_shape(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_root = Path(tmpdir) / 'results'
            rc = self.run_main(
                [
                    '--output-root',
                    str(output_root),
                    '--label',
                    'canonical500_splitlora_ascend',
                    '--method',
                    'splitlora',
                    '--runtime-profile',
                    'ascend',
                ]
            )
            self.assertEqual(rc, 0)

            split_launch = json.loads(
                (
                    output_root
                    / 'splitlora'
                    / 'splitlora_canonical500_splitlora_ascend'
                    / 'manifests'
                    / 'launch.json'
                ).read_text(encoding='utf-8')
            )
            overrides = split_launch['hydra_overrides']
            self.assertNotIn(
                'actor_rollout_ref.rollout.max_model_len=4096',
                overrides,
            )
            self.assertNotIn(
                '+rollout.max_model_len=4096',
                overrides,
            )
            self.assertIn(
                'actor_rollout_ref.rollout.gpu_memory_utilization=0.55',
                overrides,
            )
            self.assertIn(
                'actor_rollout_ref.rollout.max_model_len=2048',
                overrides,
            )
            self.assertIn(
                'actor_rollout_ref.rollout.max_num_seqs=32',
                overrides,
            )
            self.assertFalse(
                any(
                    override.startswith('rollout.')
                    for override in overrides
                )
            )
            self.assertFalse(
                any(
                    override.startswith('actor_rollout_ref.model.target_modules=')
                    for override in overrides
                )
            )


    def test_prepare_can_enable_base_ability(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_root = Path(tmpdir) / 'results'
            rc = self.run_main(
                [
                    '--output-root',
                    str(output_root),
                    '--label',
                    'canonical500_ba',
                    '--method',
                    'muon',
                    '--base-ability-enabled',
                ]
            )
            self.assertEqual(rc, 0)

            eval_manifest = json.loads(
                (
                    output_root
                    / 'muon'
                    / 'muon_canonical500_ba'
                    / 'manifests'
                    / 'eval.json'
                ).read_text(encoding='utf-8')
            )
            self.assertTrue(eval_manifest['base_ability']['enabled'])
            self.assertEqual(
                eval_manifest['base_ability']['probe_set'],
                'rls_razor',
            )

    def test_prepare_can_disable_wandb_for_runtime_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_root = Path(tmpdir) / 'results'
            rc = self.run_main(
                [
                    '--output-root',
                    str(output_root),
                    '--label',
                    'canonical500_console',
                    '--method',
                    'fire',
                    '--disable-wandb',
                ]
            )
            self.assertEqual(rc, 0)

            launch_manifest = json.loads(
                (
                    output_root
                    / 'fire'
                    / 'fire_canonical500_console'
                    / 'manifests'
                    / 'launch.json'
                ).read_text(encoding='utf-8')
            )
            self.assertIn(
                'trainer.logger=[console]',
                launch_manifest['hydra_overrides'],
            )

    def test_prepare_uses_resolved_runtime_model_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_root = Path(tmpdir) / 'results'
            with mock.patch(
                'continual_reasoning_gym.integration.runtime_paths.'
                'resolve_default_model_path_context',
                return_value=mock.Mock(
                    model_path='/workspace/models/Qwen3-4B',
                    source='workspace_root_models',
                ),
            ):
                rc = self.run_main(
                    [
                        '--output-root',
                        str(output_root),
                        '--label',
                        'canonical500_model_runtime',
                        '--method',
                        'osft',
                    ]
                )
            self.assertEqual(rc, 0)

            launch_manifest = json.loads(
                (
                    output_root
                    / 'osft'
                    / 'osft_canonical500_model_runtime'
                    / 'manifests'
                    / 'launch.json'
                ).read_text(encoding='utf-8')
            )
            self.assertIn(
                'actor_rollout_ref.model.path=/workspace/models/Qwen3-4B',
                launch_manifest['hydra_overrides'],
            )
            self.assertEqual(
                launch_manifest['runtime_context']['model_path'],
                '/workspace/models/Qwen3-4B',
            )
            self.assertEqual(
                launch_manifest['protocol_reference']['defaults'][
                    'model_path'
                ],
                '/models/zhangguoxi/Qwen3-4B',
            )

    def test_prepare_muon_default_runtime_uses_fsdp2_overrides(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_root = Path(tmpdir) / 'results'
            rc = self.run_main(
                [
                    '--output-root',
                    str(output_root),
                    '--label',
                    'canonical500_muon_default',
                    '--method',
                    'muon',
                ]
            )
            self.assertEqual(rc, 0)

            launch_manifest = json.loads(
                (
                    output_root
                    / 'muon'
                    / 'muon_canonical500_muon_default'
                    / 'manifests'
                    / 'launch.json'
                ).read_text(encoding='utf-8')
            )
            overrides = set(launch_manifest['hydra_overrides'])
            self.assertIn('actor_rollout_ref.actor.strategy=fsdp2', overrides)
            self.assertIn(
                'actor_rollout_ref.actor.fsdp_config.param_offload=false',
                overrides,
            )
            self.assertIn(
                'actor_rollout_ref.actor.fsdp_config.optimizer_offload=false',
                overrides,
            )
            self.assertIn(
                'actor_rollout_ref.actor.fsdp_config.offload_policy=false',
                overrides,
            )
            self.assertIn(
                'actor_rollout_ref.actor.fsdp_config.use_orig_params=false',
                overrides,
            )

    def test_prepare_muon_ascend_profile_applies_runtime_overrides(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_root = Path(tmpdir) / 'results'
            rc = self.run_main(
                [
                    '--output-root',
                    str(output_root),
                    '--label',
                    'canonical500_muon_ascend',
                    '--method',
                    'muon',
                    '--runtime-profile',
                    'ascend',
                ]
            )
            self.assertEqual(rc, 0)

            launch_manifest = json.loads(
                (
                    output_root
                    / 'muon'
                    / 'muon_canonical500_muon_ascend'
                    / 'manifests'
                    / 'launch.json'
                ).read_text(encoding='utf-8')
            )
            overrides = set(launch_manifest['hydra_overrides'])
            self.assertIn('actor_rollout_ref.actor.strategy=fsdp2', overrides)
            self.assertIn(
                'actor_rollout_ref.actor.fsdp_config.param_offload=false',
                overrides,
            )
            self.assertIn(
                'actor_rollout_ref.actor.fsdp_config.optimizer_offload=false',
                overrides,
            )
            self.assertIn(
                'actor_rollout_ref.actor.fsdp_config.offload_policy=false',
                overrides,
            )
            self.assertIn(
                'actor_rollout_ref.actor.fsdp_config.use_orig_params=false',
                overrides,
            )

    def test_prepare_splitlora_ascend_profile_disables_fsdp_offload(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_root = Path(tmpdir) / 'results'
            rc = self.run_main(
                [
                    '--output-root',
                    str(output_root),
                    '--label',
                    'canonical500_splitlora_ascend',
                    '--method',
                    'splitlora',
                    '--runtime-profile',
                    'ascend',
                ]
            )
            self.assertEqual(rc, 0)

            launch_manifest = json.loads(
                (
                    output_root
                    / 'splitlora'
                    / 'splitlora_canonical500_splitlora_ascend'
                    / 'manifests'
                    / 'launch.json'
                ).read_text(encoding='utf-8')
            )
            overrides = set(launch_manifest['hydra_overrides'])
            self.assertIn(
                'actor_rollout_ref.actor.fsdp_config.param_offload=false',
                overrides,
            )
            self.assertIn(
                'actor_rollout_ref.actor.fsdp_config.optimizer_offload=false',
                overrides,
            )
            self.assertIn(
                'actor_rollout_ref.ref.fsdp_config.param_offload=false',
                overrides,
            )

    def test_prepare_redo_disables_actor_offload_for_task_switch_reset(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_root = Path(tmpdir) / 'results'
            rc = self.run_main(
                [
                    '--output-root',
                    str(output_root),
                    '--label',
                    'canonical500_redo',
                    '--method',
                    'redo',
                ]
            )
            self.assertEqual(rc, 0)

            launch_manifest = json.loads(
                (
                    output_root
                    / 'redo'
                    / 'redo_canonical500_redo'
                    / 'manifests'
                    / 'launch.json'
                ).read_text(encoding='utf-8')
            )
            overrides = set(launch_manifest['hydra_overrides'])
            self.assertIn(
                'actor_rollout_ref.actor.fsdp_config.param_offload=false',
                overrides,
            )
            self.assertIn(
                'actor_rollout_ref.actor.fsdp_config.optimizer_offload=false',
                overrides,
            )

    def test_prepare_vanilla_manifest_uses_generic_runtime(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_root = Path(tmpdir) / 'results'
            rc = self.run_main(
                [
                    '--output-root',
                    str(output_root),
                    '--label',
                    'canonical500_vanilla',
                    '--method',
                    'vanilla',
                ]
            )
            self.assertEqual(rc, 0)

            launch_manifest = json.loads(
                (
                    output_root
                    / 'vanilla'
                    / 'vanilla_canonical500_vanilla'
                    / 'manifests'
                    / 'launch.json'
                ).read_text(encoding='utf-8')
            )
            self.assertEqual(launch_manifest['method_id'], 'vanilla')
            self.assertEqual(
                launch_manifest['python_module'],
                'continual_reasoning_gym.core.adapters.vanilla.train',
            )
            self.assertEqual(
                launch_manifest['protocol_reference']['reference_name'],
                'crl_tasks_algorithmic_qwen3_4b_grpo_fsdp_vllm_910b.sh',
            )
            self.assertIn(
                'trainer.total_training_steps=500',
                launch_manifest['hydra_overrides'],
            )
            self.assertIn(
                'actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8',
                launch_manifest['hydra_overrides'],
            )
            self.assertNotIn(
                '++actor_rollout_ref.osft.enabled=true',
                launch_manifest['hydra_overrides'],
            )


if __name__ == '__main__':
    unittest.main()
