from __future__ import annotations

import contextlib
import types
import unittest
from importlib import import_module
from unittest import mock

import continual_reasoning_gym.integration.harmony_bootstrap as harmony_bootstrap


class HarmonyBootstrapTest(unittest.TestCase):
    def test_ensure_harmony_runtime_ready_bootstraps_cache_and_loads_vocab(
        self,
    ) -> None:
        fake_module = types.SimpleNamespace(
            HarmonyEncodingName=types.SimpleNamespace(
                HARMONY_GPT_OSS='HarmonyGptOss',
            ),
            load_harmony_encoding=mock.Mock(),
        )
        with (
            mock.patch.object(
                harmony_bootstrap,
                'ensure_harmony_tiktoken_cache',
                return_value='/tmp/tiktoken-cache',
            ) as ensure_cache,
            mock.patch.dict(
                'sys.modules',
                {'openai_harmony': fake_module},
            ),
        ):
            cache_dir = harmony_bootstrap.ensure_harmony_runtime_ready()

        self.assertEqual(cache_dir, '/tmp/tiktoken-cache')
        ensure_cache.assert_called_once_with('./tiktoken_cache')
        fake_module.load_harmony_encoding.assert_called_once_with(
            'HarmonyGptOss'
        )


class TrainEntrypointHarmonyBootstrapTest(unittest.TestCase):
    def test_run_reasoning_gym_ppo_bootstraps_harmony_before_run(self) -> None:
        fake_ray = types.SimpleNamespace(remote=mock.Mock())
        def fake_run_ppo(*args, **kwargs):
            return None

        def fake_auto_set_device(*args, **kwargs):
            return None

        fake_trainer = types.SimpleNamespace(run_ppo=fake_run_ppo)
        fake_device = types.SimpleNamespace(
            auto_set_device=fake_auto_set_device,
        )
        fake_omegaconf = types.SimpleNamespace(
            OmegaConf=types.SimpleNamespace(
                select=lambda *args, **kwargs: None,
                create=lambda *args, **kwargs: types.SimpleNamespace(),
            ),
            open_dict=contextlib.nullcontext,
        )
        fake_task_config = types.SimpleNamespace(
            load_and_merge_task_config=mock.Mock(),
        )

        with mock.patch.dict(
            'sys.modules',
            {
                'ray': fake_ray,
                'omegaconf': fake_omegaconf,
                'verl.trainer.main_ppo': fake_trainer,
                'verl.utils.device': fake_device,
                'continual_reasoning_gym.core.task_config': fake_task_config,
            },
        ):
            train_entrypoint = import_module(
                'continual_reasoning_gym.orchestration.train_entrypoint'
            )

        with (
            mock.patch.object(
                train_entrypoint,
                'load_and_merge_task_config',
                return_value='merged-config',
            ),
            mock.patch.object(
                train_entrypoint,
                'ensure_harmony_runtime_ready',
                return_value='/tmp/cache',
            ) as ensure_harmony,
            mock.patch.object(
                train_entrypoint,
                'inject_ray_runtime_pythonpath',
            ) as inject_pythonpath,
            mock.patch.object(
                train_entrypoint,
                'auto_set_device',
            ) as set_device,
            mock.patch.object(train_entrypoint.ray, 'remote') as ray_remote,
            mock.patch.object(train_entrypoint, 'run_ppo') as run_ppo,
        ):
            ray_remote.return_value = mock.Mock(return_value='remote-runner')
            train_entrypoint.run_reasoning_gym_ppo(
                'raw-config',
                task_runner_cls=object,
            )

        ensure_harmony.assert_called_once_with()
        inject_pythonpath.assert_called_once_with('merged-config')
        set_device.assert_called_once_with('merged-config')
        run_ppo.assert_called_once_with('merged-config', 'remote-runner')


class SplitLoRATrainHarmonyBootstrapTest(unittest.TestCase):
    def test_splitlora_train_main_uses_shared_train_builder(self) -> None:
        fake_task_runner = types.SimpleNamespace(
            SplitLoRAReasoningGymRunner=object,
        )
        fake_main = types.SimpleNamespace(__wrapped__=lambda config: config)
        build_reasoning_gym_ppo_main = mock.Mock(return_value=fake_main)

        with mock.patch.dict(
            'sys.modules',
            {
                'continual_reasoning_gym.core.adapters.splitlora.task_runner': (
                    fake_task_runner
                ),
                'continual_reasoning_gym.orchestration.train_entrypoint': (
                    types.SimpleNamespace(
                        build_reasoning_gym_ppo_main=(
                            build_reasoning_gym_ppo_main
                        )
                    )
                ),
            },
        ):
            train = import_module(
                'continual_reasoning_gym.core.adapters.splitlora.train'
            )

        build_reasoning_gym_ppo_main.assert_called_once()
        args, kwargs = build_reasoning_gym_ppo_main.call_args
        self.assertIs(args[0], fake_task_runner.SplitLoRAReasoningGymRunner)
        self.assertIs(train.main, fake_main)
        before_run = kwargs['before_run']
        with mock.patch.object(
            train,
            'install_splitlora_sync_debug_hooks',
        ) as install_sync_debug_hooks:
            before_run('raw-config')
        install_sync_debug_hooks.assert_called_once_with()
