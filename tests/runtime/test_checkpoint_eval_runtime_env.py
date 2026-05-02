from __future__ import annotations

import importlib.util
import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = (
    REPO_ROOT
    / 'continual_reasoning_gym'
    / 'evaluation'
    / 'checkpoint_eval.py'
)


def deep_merge(left, right):
    if isinstance(left, dict) and isinstance(right, dict):
        merged = dict(left)
        for key, value in right.items():
            merged[key] = deep_merge(merged.get(key), value)
        return merged
    return right


def load_checkpoint_eval_module(fake_ray):
    module_name = 'tests.checkpoint_eval_for_test'
    spec = importlib.util.spec_from_file_location(module_name, MODULE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'failed to load module spec for {MODULE_PATH}')

    fake_omegaconf = types.SimpleNamespace(
        OmegaConf=types.SimpleNamespace(
            merge=deep_merge,
            create=lambda value: value,
            to_container=lambda value, resolve=False: value,
        )
    )
    fake_runtime_context = types.SimpleNamespace(
        install_runtime_context=lambda **kwargs: None,
        instantiate_runtime_runner=lambda module: module,
        resolve_runtime_hooks=lambda method_id: ('fake.loader', 'fake.runner'),
    )

    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(
        sys.modules,
        {
            'ray': fake_ray,
            'omegaconf': fake_omegaconf,
            'continual_reasoning_gym.data.datasets': types.SimpleNamespace(
                prepare_datasets=lambda *args, **kwargs: None
            ),
            'continual_reasoning_gym.evaluation.metrics': types.SimpleNamespace(
                average_accuracy=lambda *args, **kwargs: 0.0,
                backward_transfer=lambda *args, **kwargs: 0.0,
            ),
            'continual_reasoning_gym.orchestration.launch': types.SimpleNamespace(
                current_workspace_experiment_artifacts_root=lambda: Path('/tmp')
            ),
            'continual_reasoning_gym.core.methods': types.SimpleNamespace(
                load_eval_support_module=lambda method_id: None,
                method_spec_map=lambda: {},
            ),
            'continual_reasoning_gym.integration.runtime_context': (
                fake_runtime_context
            ),
            'verl.trainer.constants_ppo': types.SimpleNamespace(
                get_ppo_ray_runtime_env=lambda: {
                    'env_vars': {'TOKENIZERS_PARALLELISM': 'false'}
                }
            ),
        },
    ):
        spec.loader.exec_module(module)
    return module


class CheckpointEvalRuntimeEnvTests(unittest.TestCase):
    def test_merge_runtime_env_passthrough_env_vars_adds_cache_env(self) -> None:
        fake_ray = types.SimpleNamespace(
            is_initialized=lambda: True,
            init=lambda **kwargs: None,
        )
        module = load_checkpoint_eval_module(fake_ray)

        with mock.patch.dict(
            os.environ,
            {
                'TIKTOKEN_RS_CACHE_DIR': '/tmp/tiktoken-cache',
                'ATB_HOME_PATH': '/fake/atb',
            },
            clear=False,
        ):
            merged = module.merge_runtime_env_passthrough_env_vars(
                {'EXISTING': '1'}
            )

        self.assertEqual(merged['EXISTING'], '1')
        self.assertEqual(
            merged['TIKTOKEN_RS_CACHE_DIR'],
            '/tmp/tiktoken-cache',
        )
        self.assertEqual(merged['ATB_HOME_PATH'], '/fake/atb')

    def test_ensure_ray_initialized_passes_runtime_env_passthroughs(self) -> None:
        captured: dict[str, object] = {}

        def fake_init(**kwargs):
            captured.update(kwargs)

        fake_ray = types.SimpleNamespace(
            is_initialized=lambda: False,
            init=fake_init,
        )
        module = load_checkpoint_eval_module(fake_ray)
        config = types.SimpleNamespace(
            ray_kwargs={
                'ray_init': {
                    'num_cpus': 8,
                    'runtime_env': {'env_vars': {'CUSTOM': 'kept'}},
                }
            }
        )

        with mock.patch.dict(
            os.environ,
            {
                'TIKTOKEN_RS_CACHE_DIR': '/tmp/tiktoken-cache',
                'ATB_HOME_PATH': '/fake/atb',
                'NPU_VISIBLE_DEVICES': '0,1,2,3',
            },
            clear=False,
        ), mock.patch.dict(
            sys.modules,
            {
                'ray': fake_ray,
                'omegaconf': types.SimpleNamespace(
                    OmegaConf=types.SimpleNamespace(
                        merge=deep_merge,
                        create=lambda value: value,
                        to_container=lambda value, resolve=False: value,
                    )
                ),
                'verl.trainer.constants_ppo': types.SimpleNamespace(
                    get_ppo_ray_runtime_env=lambda: {
                        'env_vars': {'TOKENIZERS_PARALLELISM': 'false'}
                    }
                ),
            },
        ):
            module.ensure_ray_initialized(config)

        runtime_env = captured['runtime_env']
        self.assertEqual(captured['num_cpus'], 8)
        self.assertEqual(runtime_env['env_vars']['CUSTOM'], 'kept')
        self.assertEqual(
            runtime_env['env_vars']['TOKENIZERS_PARALLELISM'],
            'false',
        )
        self.assertEqual(
            runtime_env['env_vars']['TIKTOKEN_RS_CACHE_DIR'],
            '/tmp/tiktoken-cache',
        )
        self.assertEqual(
            runtime_env['env_vars']['ATB_HOME_PATH'],
            '/fake/atb',
        )
        self.assertEqual(
            runtime_env['env_vars']['NPU_VISIBLE_DEVICES'],
            '0,1,2,3',
        )


if __name__ == '__main__':
    unittest.main()
