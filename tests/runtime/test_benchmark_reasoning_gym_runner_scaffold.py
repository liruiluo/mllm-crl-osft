from __future__ import annotations

import importlib
import sys
import types
import unittest
from unittest import mock

class _FakeTrainer:
    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.init_workers_called = False
        self.fit_called = False

    def init_workers(self) -> None:
        self.init_workers_called = True

    def fit(self) -> None:
        self.fit_called = True


class BenchmarkReasoningGymRunnerScaffoldTest(unittest.TestCase):
    def load_runner_module(self):
        fake_omegaconf = types.ModuleType('omegaconf')
        fake_omegaconf.OmegaConf = types.SimpleNamespace(
            to_container=lambda config, resolve=True: {'ok': True},
            resolve=lambda config: None,
        )
        fake_trainer_module = types.ModuleType('verl.trainer.ppo.ray_trainer')
        fake_trainer_module.RayPPOTrainer = _FakeTrainer
        fake_reward_module = types.ModuleType('verl.trainer.ppo.reward')
        fake_reward_module.load_reward_manager = lambda *args, **kwargs: None
        fake_utils_module = types.ModuleType('verl.trainer.ppo.utils')
        fake_utils_module.need_critic = lambda config: True
        fake_utils_module.need_reference_policy = lambda config: True
        fake_verl_utils_module = types.ModuleType('verl.utils')
        fake_verl_utils_module.hf_processor = lambda *args, **kwargs: None
        fake_verl_utils_module.hf_tokenizer = lambda *args, **kwargs: None
        fake_config_module = types.ModuleType('verl.utils.config')
        fake_config_module.validate_config = lambda *args, **kwargs: None
        fake_fs_module = types.ModuleType('verl.utils.fs')
        fake_fs_module.copy_to_local = lambda *args, **kwargs: 'local-model'
        fake_datasets_module = types.ModuleType(
            'continual_reasoning_gym.data.datasets'
        )
        fake_datasets_module.prepare_datasets = (
            lambda config, tokenizer: ('train_dataset', 'val_dataset')
        )
        fake_substrate_bridge_module = types.ModuleType(
            'continual_reasoning_gym.integration.substrate_bridge'
        )

        class _FakeReasoningGymRunner:
            pass

        fake_substrate_bridge_module.ReasoningGymRunner = _FakeReasoningGymRunner

        module_name = 'continual_reasoning_gym.data.reasoning_gym_runner'
        original = sys.modules.pop(module_name, None)
        try:
            with mock.patch.dict(
                sys.modules,
                {
                    'omegaconf': fake_omegaconf,
                    'verl.trainer.ppo.ray_trainer': fake_trainer_module,
                    'verl.trainer.ppo.reward': fake_reward_module,
                    'verl.trainer.ppo.utils': fake_utils_module,
                    'verl.utils': fake_verl_utils_module,
                    'verl.utils.config': fake_config_module,
                    'verl.utils.fs': fake_fs_module,
                    'continual_reasoning_gym.data.datasets': fake_datasets_module,
                    'continual_reasoning_gym.integration.substrate_bridge': fake_substrate_bridge_module,
                },
            ):
                return importlib.import_module(module_name)
        finally:
            sys.modules.pop(module_name, None)
            if original is not None:
                sys.modules[module_name] = original

    def test_shared_run_scaffold_calls_hooks_in_order(self) -> None:
        runner_module = self.load_runner_module()

        class _ScaffoldRunner(runner_module.BenchmarkReasoningGymRunner):
            trainer_cls = _FakeTrainer

            def __init__(self) -> None:
                self.role_worker_mapping = {}
                self.mapping = {}
                self.trace: list[object] = []

            def before_setup(self, config) -> None:
                self.trace.append('before_setup')

            def add_actor_rollout_worker(self, config):
                self.trace.append('add_actor_rollout_worker')
                return 'actor_cls', 'ray_group'

            def add_critic_worker(self, config) -> None:
                self.trace.append('add_critic_worker')

            def add_ref_policy_worker(self, config, actor_rollout_cls) -> None:
                self.trace.append(('add_ref_policy_worker', actor_rollout_cls))

            def init_resource_pool_mgr(self, config):
                self.trace.append('init_resource_pool_mgr')
                return 'resource_pool'

            def prepare_runner_datasets(
                self,
                config,
                tokenizer,
                train_dataset,
                val_dataset,
            ):
                self.trace.append(
                    ('prepare_runner_datasets', tokenizer, train_dataset)
                )
                return 'wrapped_train', 'wrapped_val'

            def after_init_workers(
                self,
                config,
                trainer,
                train_dataset,
                val_dataset,
            ) -> None:
                self.trace.append(
                    (
                        'after_init_workers',
                        train_dataset,
                        val_dataset,
                        trainer.init_workers_called,
                    )
                )

        config = types.SimpleNamespace(
            actor_rollout_ref=types.SimpleNamespace(
                model=types.SimpleNamespace(
                    path='fake-model',
                    get=lambda name, default=None: False,
                )
            ),
            data=types.SimpleNamespace(
                get=lambda name, default=None: False,
            ),
            reward_model=types.SimpleNamespace(
                get=lambda name, default=None: {},
            ),
        )
        runner = _ScaffoldRunner()

        with (
            mock.patch.object(
                runner_module, 'validate_config', autospec=True
            ) as validate_config,
            mock.patch.object(
                runner_module,
                'need_reference_policy',
                autospec=True,
                return_value=True,
            ),
            mock.patch.object(
                runner_module,
                'need_critic',
                autospec=True,
                return_value=True,
            ),
            mock.patch.object(
                runner_module,
                'copy_to_local',
                autospec=True,
                return_value='local-model',
            ),
            mock.patch.object(
                runner_module,
                'hf_tokenizer',
                autospec=True,
                return_value='tokenizer',
            ),
            mock.patch.object(
                runner_module,
                'hf_processor',
                autospec=True,
                return_value='processor',
            ),
            mock.patch.object(
                runner_module,
                'load_reward_manager',
                autospec=True,
                side_effect=['reward_fn', 'val_reward_fn'],
            ),
            mock.patch.object(
                runner_module,
                'prepare_datasets',
                autospec=True,
                return_value=('train_dataset', 'val_dataset'),
            ),
        ):
            runner.run(config)

        validate_config.assert_called_once()
        self.assertEqual(
            runner.trace,
            [
                'before_setup',
                'add_actor_rollout_worker',
                'add_critic_worker',
                ('add_ref_policy_worker', 'actor_cls'),
                'init_resource_pool_mgr',
                ('prepare_runner_datasets', 'tokenizer', 'train_dataset'),
                ('after_init_workers', 'wrapped_train', 'wrapped_val', True),
            ],
        )


if __name__ == '__main__':
    unittest.main()
