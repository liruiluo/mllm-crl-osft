from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import types
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = REPO_ROOT / 'continual_reasoning_gym' / 'orchestration' / 'train_entrypoint.py'


class AttrNamespace(types.SimpleNamespace):
    pass


def to_namespace(value):
    if isinstance(value, dict):
        return AttrNamespace(**{k: to_namespace(v) for k, v in value.items()})
    if isinstance(value, list):
        return [to_namespace(v) for v in value]
    return value


def select_attr(config, path):
    current = config
    for part in path.split('.'):
        if current is None or not hasattr(current, part):
            return None
        current = getattr(current, part)
    return current


def fake_run_ppo(*args, **kwargs):
    del args, kwargs


def fake_auto_set_device(config):
    del config


def fake_hydra_main(**kwargs):
    del kwargs

    def decorate(fn):
        return fn

    return decorate


def fake_remote(**kwargs):
    del kwargs

    def decorate(cls):
        return cls

    return decorate


def fake_open_dict(config):
    del config
    return nullcontext()




FAKE_OMEGACONF_MODULE = types.SimpleNamespace(
    OmegaConf=types.SimpleNamespace(
        create=to_namespace,
        select=select_attr,
    ),
    open_dict=fake_open_dict,
)


def load_train_entrypoint_module():
    module_name = 'tests.train_entrypoint_for_test'
    spec = importlib.util.spec_from_file_location(module_name, MODULE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'failed to load module spec for {MODULE_PATH}')

    fake_main_ppo = types.SimpleNamespace(run_ppo=fake_run_ppo)
    fake_device = types.SimpleNamespace(auto_set_device=fake_auto_set_device)
    fake_harmony = types.SimpleNamespace(
        ensure_harmony_runtime_ready=lambda: Path('/tmp/tiktoken-cache')
    )
    fake_task_config = types.SimpleNamespace(
        load_and_merge_task_config=lambda config: config
    )

    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(
        sys.modules,
        {
            'ray': types.SimpleNamespace(remote=fake_remote),
            'verl': types.SimpleNamespace(),
            'verl.trainer': types.SimpleNamespace(),
            'verl.trainer.main_ppo': fake_main_ppo,
            'verl.utils': types.SimpleNamespace(),
            'verl.utils.device': fake_device,
            'continual_reasoning_gym.integration.harmony_bootstrap': fake_harmony,
            'continual_reasoning_gym.core.task_config': fake_task_config,
            'omegaconf': FAKE_OMEGACONF_MODULE,
        },
    ):
        spec.loader.exec_module(module)
    return module


class TrainEntrypointRuntimeEnvTests(unittest.TestCase):
    def setUp(self) -> None:
        self.module = load_train_entrypoint_module()
        self.fake_omegaconf = FAKE_OMEGACONF_MODULE

    def test_inject_ray_runtime_pythonpath_merges_workspace_and_existing(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir) / 'workspace'
            benchmark_root = workspace_root / 'continual-reasoning-gym'
            verl_root = workspace_root / 'verl'
            mllm_crl_root = workspace_root / 'mllm-crl'
            benchmark_root.mkdir(parents=True)
            verl_root.mkdir(parents=True)
            mllm_crl_root.mkdir(parents=True)

            config = to_namespace(
                {
                    'ray_kwargs': {
                        'ray_init': {
                            'runtime_env': {
                                'env_vars': {
                                    'TOKENIZERS_PARALLELISM': 'true',
                                    'PYTHONPATH': '/config/path',
                                }
                            }
                        }
                    }
                }
            )

            with mock.patch.object(
                self.module,
                'BENCHMARK_ROOT',
                benchmark_root,
            ), mock.patch.object(
                self.module,
                'WORKSPACE_ROOT',
                workspace_root,
            ), mock.patch.dict(
                os.environ,
                {'PYTHONPATH': '/env/path'},
                clear=False,
            ), mock.patch.dict(
                sys.modules,
                {'omegaconf': self.fake_omegaconf},
            ):
                self.module.inject_ray_runtime_pythonpath(config)

            pythonpath_entries = select_attr(
                config,
                'ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH',
            ).split(os.pathsep)
            self.assertIn(str(benchmark_root), pythonpath_entries)
            self.assertIn(str(mllm_crl_root), pythonpath_entries)
            self.assertIn(str(verl_root), pythonpath_entries)
            self.assertIn('/config/path', pythonpath_entries)
            self.assertIn('/env/path', pythonpath_entries)

    def test_inject_ray_runtime_pythonpath_passthroughs_visible_devices(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir) / 'workspace'
            benchmark_root = workspace_root / 'continual-reasoning-gym'
            benchmark_root.mkdir(parents=True)

            config = to_namespace({})

            with mock.patch.object(
                self.module,
                'BENCHMARK_ROOT',
                benchmark_root,
            ), mock.patch.object(
                self.module,
                'WORKSPACE_ROOT',
                workspace_root,
            ), mock.patch.dict(
                os.environ,
                {
                    'NPU_VISIBLE_DEVICES': '4,5,6,7',
                    'ASCEND_RT_VISIBLE_DEVICES': '4,5,6,7',
                },
                clear=False,
            ), mock.patch.dict(
                sys.modules,
                {'omegaconf': self.fake_omegaconf},
            ):
                self.module.inject_ray_runtime_pythonpath(config)

            env_vars = select_attr(
                config,
                'ray_kwargs.ray_init.runtime_env.env_vars',
            )
            self.assertEqual(
                env_vars.NPU_VISIBLE_DEVICES,
                '4,5,6,7',
            )
            self.assertEqual(
                env_vars.ASCEND_RT_VISIBLE_DEVICES,
                '4,5,6,7',
            )

    def test_inject_ray_runtime_pythonpath_creates_missing_nodes(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir) / 'workspace'
            benchmark_root = workspace_root / 'continual-reasoning-gym'
            benchmark_root.mkdir(parents=True)

            config = to_namespace({})

            with mock.patch.object(
                self.module,
                'BENCHMARK_ROOT',
                benchmark_root,
            ), mock.patch.object(
                self.module,
                'WORKSPACE_ROOT',
                workspace_root,
            ), mock.patch.dict(os.environ, {}, clear=True), mock.patch.dict(
                sys.modules,
                {'omegaconf': self.fake_omegaconf},
            ):
                self.module.inject_ray_runtime_pythonpath(config)

            self.assertEqual(
                select_attr(
                    config,
                    'ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH',
                ),
                str(benchmark_root),
            )

    def test_build_reasoning_gym_ppo_main_runs_before_hook_then_shared_runner(
        self,
    ) -> None:
        trace: list[tuple] = []

        def before_run(config):
            trace.append(('before_run', config))

        def fake_run_reasoning_gym_ppo(
            config,
            task_runner_cls,
            *,
            prepare_config=None,
        ):
            trace.append(
                (
                    'run_reasoning_gym_ppo',
                    config,
                    task_runner_cls,
                    prepare_config,
                )
            )

        runner_cls = object()
        prepare_config = object()
        config = object()

        with mock.patch.dict(
            sys.modules,
            {'hydra': types.SimpleNamespace(main=fake_hydra_main)},
        ), mock.patch.object(
            self.module,
            'run_reasoning_gym_ppo',
            fake_run_reasoning_gym_ppo,
        ):
            main = self.module.build_reasoning_gym_ppo_main(
                runner_cls,
                prepare_config=prepare_config,
                before_run=before_run,
            )
            main(config)

        self.assertEqual(
            trace,
            [
                ('before_run', config),
                (
                    'run_reasoning_gym_ppo',
                    config,
                    runner_cls,
                    prepare_config,
                ),
            ],
        )


if __name__ == '__main__':
    unittest.main()
