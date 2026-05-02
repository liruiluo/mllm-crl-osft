from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover - dependency varies by host
    torch = None

from continual_reasoning_gym.evaluation import prepare_method_eval_runtime
from continual_reasoning_gym.core.adapters.muon.ascend_env import (
    ensure_atb_runtime_env,
    maybe_prepare_atb_runtime_env,
)
from continual_reasoning_gym.orchestration import (
    prepare_experiment_from_payload,
)

if torch is not None:
    from continual_reasoning_gym.core.mechanisms.optim.muon import Muon, build_param_groups


if torch is not None:
    class ToyMuonModule(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = torch.nn.Embedding(8, 4)
            self.linear = torch.nn.Linear(4, 4, bias=True)
            self.lm_head = torch.nn.Linear(4, 8, bias=False)


def assert_python_command(
    test_case: unittest.TestCase,
    command: list[str],
) -> None:
    executable_name = Path(command[0]).name
    test_case.assertRegex(executable_name, r'^python(?:\d+(?:\.\d+)?)?$')


@unittest.skipIf(torch is None, 'torch not installed in this test environment')
class MuonOptimizerMathTest(unittest.TestCase):
    def test_build_param_groups_recovers_named_parameters(self) -> None:
        model = ToyMuonModule()
        param_groups = build_param_groups(
            model.parameters(),
            lr=1e-3,
            weight_decay=0.1,
        )

        self.assertEqual(len(param_groups), 2)
        muon_group, adamw_group = param_groups
        self.assertTrue(muon_group['use_muon'])
        self.assertFalse(adamw_group['use_muon'])

        muon_params = {id(param) for param in muon_group['params']}
        adamw_params = {id(param) for param in adamw_group['params']}

        self.assertIn(id(model.linear.weight), muon_params)
        self.assertNotIn(id(model.embed.weight), muon_params)
        self.assertNotIn(id(model.lm_head.weight), muon_params)
        self.assertIn(id(model.embed.weight), adamw_params)
        self.assertIn(id(model.linear.bias), adamw_params)
        self.assertIn(id(model.lm_head.weight), adamw_params)

    def test_muon_step_updates_params(self) -> None:
        model = ToyMuonModule()
        optimizer = Muon(
            model.parameters(),
            lr=1e-2,
            weight_decay=0.0,
        )
        inputs = torch.tensor([0, 1, 2, 3])
        loss = model.lm_head(model.linear(model.embed(inputs))).sum()
        loss.backward()

        before = model.linear.weight.detach().clone()
        optimizer.step()

        self.assertFalse(torch.equal(before, model.linear.weight.detach()))

    def test_build_param_groups_error_contains_debug_summary(self) -> None:
        model = torch.nn.Embedding(8, 4)
        with self.assertRaisesRegex(
            ValueError,
            (
                r'recovered_named_entries=True; total=1; trainable=1; '
                r'ndim_counts=2:1; '
                r'samples=weight:shape=\(8, 4\):ndim=2:requires_grad=True'
            ),
        ):
            build_param_groups(
                model.parameters(),
                lr=1e-3,
                weight_decay=0.1,
                max_muon_aspect_ratio=0.5,
            )


class MuonPrepareManifestTest(unittest.TestCase):
    def test_prepare_muon_manifest_uses_benchmark_optimizer_module(
        self,
    ) -> None:
        payload = prepare_experiment_from_payload(
            {
                'experiment_name': 'unit_muon',
                'task_config': '/tmp/fake-task.yaml',
                'model_path': 'Qwen/Qwen3-4B',
                'output_root': '/tmp/crg-muon-test',
                'method': {
                    'name': 'muon',
                    'trainer_config_name': 'ppo_trainer',
                    'extra_overrides': [],
                    'muon': {
                        'optimizer_impl': 'continual_reasoning_gym.core.mechanisms.optim.muon',
                        'optimizer': 'Muon',
                        'use_orig_params': True,
                        'momentum': 0.91,
                        'ns_steps': 7,
                    },
                },
            }
        )

        run_root = Path(str(payload['run_root']))
        launch_manifest = json.loads(
            (run_root / 'manifests' / 'launch.json').read_text(
                encoding='utf-8'
            )
        )
        overrides = set(launch_manifest['hydra_overrides'])
        command = launch_manifest['command']

        self.assertIn(
            'actor_rollout_ref.actor.optim.optimizer_impl='
            'continual_reasoning_gym.core.mechanisms.optim.muon',
            overrides,
        )
        assert_python_command(self, command)
        self.assertEqual(
            command[1:3],
            ['-m', 'continual_reasoning_gym.core.adapters.muon.train'],
        )
        self.assertIn(
            'actor_rollout_ref.actor.optim.optimizer=Muon',
            overrides,
        )
        self.assertIn(
            'actor_rollout_ref.actor.strategy=fsdp',
            overrides,
        )
        self.assertIn(
            'actor_rollout_ref.actor.fsdp_config.param_offload=true',
            overrides,
        )
        self.assertIn(
            'actor_rollout_ref.actor.fsdp_config.optimizer_offload=true',
            overrides,
        )
        self.assertIn(
            'actor_rollout_ref.actor.fsdp_config.forward_prefetch=true',
            overrides,
        )
        self.assertIn(
            'actor_rollout_ref.actor.fsdp_config.use_orig_params=true',
            overrides,
        )
        self.assertIn(
            'actor_rollout_ref.actor.ppo_mini_batch_size=256',
            overrides,
        )
        self.assertIn(
            'actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8',
            overrides,
        )
        self.assertIn(
            'actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16',
            overrides,
        )
        self.assertIn('algorithm.adv_estimator=grpo', overrides)
        self.assertIn('data.dataloader_num_workers=0', overrides)
        self.assertIn('trainer.total_training_steps=500', overrides)
        self.assertIn('trainer.total_epochs=13', overrides)
        self.assertIn('trainer.save_freq=50', overrides)
        self.assertIn('trainer.test_freq=50', overrides)
        self.assertIn('+crl.steps_per_task=50', overrides)
        self.assertIn('actor_rollout_ref.rollout.name=vllm', overrides)
        self.assertIn(
            'actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16',
            overrides,
        )
        self.assertEqual(
            launch_manifest['protocol_reference']['reference_kind'],
            'script-backed-baseline',
        )
        self.assertIn(
            '++actor_rollout_ref.actor.optim.override_optimizer_config.momentum=0.91',
            overrides,
        )
        self.assertIn(
            '++actor_rollout_ref.actor.optim.override_optimizer_config.ns_steps=7',
            overrides,
        )

    def test_prepare_muon_manifest_defaults_to_canonical_baseline_runtime(
        self,
    ) -> None:
        payload = prepare_experiment_from_payload(
            {
                'experiment_name': 'unit_muon_default',
                'task_config': '/tmp/fake-task.yaml',
                'model_path': 'Qwen/Qwen3-4B',
                'output_root': '/tmp/crg-muon-test',
                'method': {
                    'name': 'muon',
                    'trainer_config_name': 'ppo_trainer',
                    'extra_overrides': [],
                    'muon': {
                        'optimizer_impl': 'continual_reasoning_gym.core.mechanisms.optim.muon',
                        'optimizer': 'Muon',
                    },
                },
            }
        )

        run_root = Path(str(payload['run_root']))
        launch_manifest = json.loads(
            (run_root / 'manifests' / 'launch.json').read_text(
                encoding='utf-8'
            )
        )
        overrides = set(launch_manifest['hydra_overrides'])
        command = launch_manifest['command']

        assert_python_command(self, command)
        self.assertEqual(
            command[1:3],
            ['-m', 'continual_reasoning_gym.core.adapters.muon.train'],
        )
        self.assertIn('actor_rollout_ref.actor.strategy=fsdp', overrides)
        self.assertIn(
            'actor_rollout_ref.actor.ppo_mini_batch_size=256',
            overrides,
        )
        self.assertIn(
            'actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8',
            overrides,
        )
        self.assertIn(
            'actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16',
            overrides,
        )
        self.assertIn('algorithm.adv_estimator=grpo', overrides)
        self.assertIn('data.dataloader_num_workers=0', overrides)
        self.assertIn('trainer.total_training_steps=500', overrides)
        self.assertIn('trainer.total_epochs=13', overrides)
        self.assertIn('trainer.save_freq=50', overrides)
        self.assertIn('trainer.test_freq=50', overrides)
        self.assertIn('+crl.steps_per_task=50', overrides)
        self.assertIn('actor_rollout_ref.rollout.name=vllm', overrides)
        self.assertIn(
            'actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16',
            overrides,
        )
        self.assertNotIn(
            'actor_rollout_ref.actor.fsdp_config.use_orig_params=true',
            overrides,
        )


class MuonAscendEnvTest(unittest.TestCase):
    def test_ensure_atb_runtime_env_prepends_required_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            atb_home = Path(temp_dir) / 'atb' / 'cxx_abi_1'
            lib_dir = atb_home / 'lib'
            examples_dir = atb_home / 'examples'
            tests_dir = atb_home / 'tests' / 'atbopstest'
            bin_dir = atb_home / 'bin'
            for path in (lib_dir, examples_dir, tests_dir, bin_dir):
                path.mkdir(parents=True, exist_ok=True)
            (lib_dir / 'libatb.so').write_text('', encoding='utf-8')

            old_env = os.environ.copy()
            try:
                os.environ['CRG_MUON_ATB_ROOT'] = str(atb_home.parent)
                os.environ['CRG_MUON_ATB_CXX_ABI'] = '1'
                os.environ.pop('ATB_HOME_PATH', None)
                os.environ['LD_LIBRARY_PATH'] = '/existing/ld'
                os.environ['PATH'] = '/existing/path'

                resolved = ensure_atb_runtime_env()

                self.assertEqual(resolved, atb_home.resolve())
                self.assertEqual(
                    os.environ['ATB_HOME_PATH'], str(atb_home.resolve())
                )
                self.assertTrue(
                    os.environ['LD_LIBRARY_PATH'].startswith(
                        f'{lib_dir}:{examples_dir}:{tests_dir}'
                    )
                )
                self.assertTrue(
                    os.environ['PATH'].startswith(f'{bin_dir}')
                )
                self.assertEqual(
                    os.environ['ATB_STREAM_SYNC_EVERY_KERNEL_ENABLE'], '0'
                )
                self.assertEqual(os.environ['LCCL_PARALLEL'], '0')
            finally:
                os.environ.clear()
                os.environ.update(old_env)

    def test_maybe_prepare_atb_runtime_env_skips_missing_runtime(self) -> None:
        old_env = os.environ.copy()
        try:
            os.environ.pop('ATB_HOME_PATH', None)
            os.environ['CRG_MUON_ATB_ROOT'] = (
                '/tmp/definitely-missing-atb-root'
            )
            self.assertIsNone(maybe_prepare_atb_runtime_env())
        finally:
            os.environ.clear()
            os.environ.update(old_env)


class MuonEvalRuntimePrepTest(unittest.TestCase):
    def test_prepare_method_eval_runtime_skips_without_atb(self) -> None:
        for method_id in ('muon', 'fire', 'redo'):
            with self.subTest(method_id=method_id):
                with (
                    mock.patch(
                        'continual_reasoning_gym.core.adapters.muon.eval_support.maybe_prepare_atb_runtime_env',
                        return_value=None,
                    ) as prepare_atb,
                    mock.patch(
                        'continual_reasoning_gym.core.adapters.muon.eval_support.ensure_harmony_encoding_ready'
                    ) as ensure_harmony,
                    mock.patch(
                        'continual_reasoning_gym.core.adapters.muon.eval_support.'
                        'patch_vllm_ascend_sleep_saved_buffers'
                    ) as patch_sleep_buffers,
                ):
                    prepare_method_eval_runtime(method_id)
                    prepare_atb.assert_called_once_with()
                    ensure_harmony.assert_not_called()
                    patch_sleep_buffers.assert_not_called()

    def test_prepare_method_eval_runtime_bootstraps_any_ascend_eval(
        self,
    ) -> None:
        for method_id in ('muon', 'fire', 'redo'):
            with self.subTest(method_id=method_id):
                with (
                    mock.patch(
                        'continual_reasoning_gym.core.adapters.muon.eval_support.maybe_prepare_atb_runtime_env',
                        return_value='/fake/atb',
                    ) as prepare_atb,
                    mock.patch(
                        'continual_reasoning_gym.core.adapters.muon.eval_support.ensure_harmony_encoding_ready'
                    ) as ensure_harmony,
                    mock.patch(
                        'continual_reasoning_gym.core.adapters.muon.eval_support.'
                        'patch_vllm_ascend_sleep_saved_buffers'
                    ) as patch_sleep_buffers,
                ):
                    prepare_method_eval_runtime(method_id)
                    prepare_atb.assert_called_once_with()
                    ensure_harmony.assert_called_once_with()
                    patch_sleep_buffers.assert_called_once_with()
