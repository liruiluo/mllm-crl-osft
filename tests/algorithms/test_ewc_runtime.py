from __future__ import annotations

import importlib.util
import json
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover
    torch = None

from continual_reasoning_gym.orchestration import (
    prepare_experiment_from_payload,
)
from continual_reasoning_gym.core.mechanisms.regularization.ewc import (
    EWCConfig,
    OnlineEWCState,
)


@unittest.skipIf(torch is None, 'torch not installed in this test environment')
class OnlineEWCStateTest(unittest.TestCase):
    def test_online_ewc_penalty_grows_after_consolidation(self) -> None:
        model = torch.nn.Linear(4, 3)
        state = OnlineEWCState(EWCConfig(enabled=True, penalty_coef=2.0))
        named_params = state.iter_trainable_named_params(model)
        fake_grads = tuple(torch.ones_like(param) for _, param in named_params)
        state.accumulate_fisher_from_grads(
            named_params=named_params,
            grads=fake_grads,
            task_name='task_a',
        )
        summary = state.consolidate_current_task(model, task_name='task_a')
        self.assertTrue(summary['consolidated'])
        self.assertTrue(state.has_reference())

        with torch.no_grad():
            model.weight.add_(1.0)
        penalty = state.estimate_penalty(model)
        self.assertGreater(float(penalty), 0.0)


class EWCPrepareManifestTest(unittest.TestCase):
    def test_prepare_ewc_manifest_uses_benchmark_runtime(self) -> None:
        payload = prepare_experiment_from_payload(
            {
                'experiment_name': 'unit_ewc',
                'task_config': '/tmp/fake-task.yaml',
                'model_path': 'Qwen/Qwen3-4B',
                'output_root': '/tmp/crg-ewc-test',
                'method': {
                    'name': 'ewc',
                    'trainer_config_name': 'ppo_trainer',
                    'extra_overrides': [],
                    'ewc': {
                        'enabled': True,
                        'penalty_coef': 3.5,
                        'fisher_decay': 0.7,
                        'max_fisher_samples': 9,
                    },
                },
            }
        )

        run_root = Path(str(payload['run_root']))
        launch_manifest = json.loads(
            (
                run_root / 'manifests' / 'launch.json'
            ).read_text(encoding='utf-8')
        )
        overrides = set(launch_manifest['hydra_overrides'])
        command = launch_manifest['command']

        self.assertEqual(
            command[1:3],
            ['-m', 'continual_reasoning_gym.core.adapters.ewc.train'],
        )
        self.assertIn('++ewc.enabled=true', overrides)
        self.assertIn('++ewc.penalty_coef=3.5', overrides)
        self.assertIn('++ewc.fisher_decay=0.7', overrides)
        self.assertIn('++ewc.max_fisher_samples=9', overrides)


class EWCWorkerImportCompatibilityTest(unittest.TestCase):
    @unittest.skipIf(
        torch is None,
        'torch not installed in this test environment',
    )
    def test_worker_import_survives_missing_rollout_corr_helper(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        worker_path = (
            repo_root / 'continual_reasoning_gym' / 'methods' / 'ewc' / 'worker.py'
        )

        fake_omegaconf = types.ModuleType('omegaconf')
        fake_omegaconf.OmegaConf = object
        fake_omegaconf.omega_conf_to_container = lambda *args, **kwargs: {}

        class FakeDispatch:
            ONE_TO_ALL = 'one-to-all'

        def register(*args, **kwargs):
            del args, kwargs

            def decorator(fn):
                return fn

            return decorator

        fake_decorator = types.ModuleType(
            'verl.single_controller.base.decorator'
        )
        fake_decorator.Dispatch = FakeDispatch
        fake_decorator.register = register

        fake_core_algos = types.ModuleType('verl.trainer.ppo.core_algos')
        fake_core_algos.agg_loss = lambda *args, **kwargs: 0.0
        fake_core_algos.get_policy_loss_fn = (
            lambda *args, **kwargs: lambda **_: (0.0, {})
        )
        fake_core_algos.kl_penalty = lambda *args, **kwargs: 0.0

        fake_config = types.ModuleType('verl.utils.config')
        fake_config.omega_conf_to_dataclass = lambda config, cls: cls(**config)

        fake_device = types.ModuleType('verl.utils.device')
        fake_device.get_device_id = lambda: 0

        fake_py_functional = types.ModuleType('verl.utils.py_functional')
        fake_py_functional.append_to_dict = lambda dst, src: dst.update(src)

        fake_seqlen = types.ModuleType('verl.utils.seqlen_balancing')
        fake_seqlen.prepare_dynamic_batch = lambda *args, **kwargs: ([], None)

        fake_dp_actor = types.ModuleType('verl.workers.actor.dp_actor')
        fake_dp_actor.DataParallelPPOActor = type(
            'DataParallelPPOActor',
            (),
            {},
        )

        fake_fsdp_workers = types.ModuleType('verl.workers.fsdp_workers')
        fake_fsdp_workers.AsyncActorRolloutRefWorker = type(
            'AsyncActorRolloutRefWorker',
            (),
            {},
        )

        fake_modules = {
            'omegaconf': fake_omegaconf,
            'verl': types.ModuleType('verl'),
            'verl.single_controller': types.ModuleType(
                'verl.single_controller'
            ),
            'verl.single_controller.base': types.ModuleType(
                'verl.single_controller.base'
            ),
            'verl.single_controller.base.decorator': fake_decorator,
            'verl.trainer': types.ModuleType('verl.trainer'),
            'verl.trainer.ppo': types.ModuleType('verl.trainer.ppo'),
            'verl.trainer.ppo.core_algos': fake_core_algos,
            'verl.utils': types.ModuleType('verl.utils'),
            'verl.utils.config': fake_config,
            'verl.utils.device': fake_device,
            'verl.utils.py_functional': fake_py_functional,
            'verl.utils.seqlen_balancing': fake_seqlen,
            'verl.workers': types.ModuleType('verl.workers'),
            'verl.workers.actor': types.ModuleType('verl.workers.actor'),
            'verl.workers.actor.dp_actor': fake_dp_actor,
            'verl.workers.fsdp_workers': fake_fsdp_workers,
        }

        spec = importlib.util.spec_from_file_location(
            'ewc_worker_missing_rollout_corr',
            worker_path,
        )
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        module = importlib.util.module_from_spec(spec)
        with mock.patch.dict(sys.modules, fake_modules):
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)

        self.assertTrue(hasattr(module, 'EWCDataParallelPPOActor'))
        self.assertTrue(hasattr(module, 'EWCActorRolloutRefWorker'))
        self.assertIsNone(module.compute_rollout_corr_metrics_from_logprobs)
