from __future__ import annotations

import contextlib
import sys
import unittest
from types import ModuleType
from types import SimpleNamespace
from typing import ClassVar
from unittest import mock

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover
    torch = None

from continual_reasoning_gym.core.adapters.fire import worker as fire_worker
from continual_reasoning_gym.core.adapters.redo import worker as redo_worker


class FakeFSDP:
    calls: ClassVar[list[dict[str, object]]] = []

    @staticmethod
    @contextlib.contextmanager
    def summon_full_params(
        module,
        *,
        writeback,
        recurse,
        offload_to_cpu=False,
    ):
        del module
        FakeFSDP.calls.append(
            {
                'writeback': writeback,
                'recurse': recurse,
                'offload_to_cpu': offload_to_cpu,
            }
        )
        yield


class FakeFSDPUtils:
    calls: ClassVar[list[tuple[str, object]]] = []

    @classmethod
    def reset(cls) -> None:
        cls.calls.clear()

    @staticmethod
    def load_fsdp_model_to_gpu(module) -> None:
        FakeFSDPUtils.calls.append(('load', module))

    @staticmethod
    def offload_fsdp_model_to_cpu(module) -> None:
        FakeFSDPUtils.calls.append(('offload', module))

    @staticmethod
    def load_fsdp_optimizer(optimizer, device_id) -> None:
        FakeFSDPUtils.calls.append(('load_optimizer', optimizer, device_id))

    @staticmethod
    def offload_fsdp_optimizer(optimizer) -> None:
        FakeFSDPUtils.calls.append(('offload_optimizer', optimizer))


def fake_fsdp_utils_module() -> ModuleType:
    module = ModuleType('verl.utils.fsdp_utils')
    module.load_fsdp_model_to_gpu = FakeFSDPUtils.load_fsdp_model_to_gpu
    module.offload_fsdp_model_to_cpu = (
        FakeFSDPUtils.offload_fsdp_model_to_cpu
    )
    module.load_fsdp_optimizer = FakeFSDPUtils.load_fsdp_optimizer
    module.offload_fsdp_optimizer = FakeFSDPUtils.offload_fsdp_optimizer
    return module


class FIREWorkerRuntimeTest(unittest.TestCase):
    def build_worker(self, *, param_offload: bool):
        worker_cls = fire_worker.FIREActorRolloutRefWorker
        if not hasattr(worker_cls, 'fire_param_context'):
            self.skipTest('FIRE runtime worker unavailable in this env')

        worker = object.__new__(worker_cls)
        worker.actor_module_fsdp = FakeFSDP()
        worker.config = SimpleNamespace(
            actor=SimpleNamespace(
                fsdp_config={'param_offload': param_offload}
            )
        )
        return worker

    def test_fire_param_context_uses_cpu_offload_when_enabled(self) -> None:
        FakeFSDP.calls.clear()
        FakeFSDPUtils.reset()
        worker = self.build_worker(param_offload=True)
        with (
            mock.patch.object(fire_worker, 'FullyShardedDataParallel', FakeFSDP),
            mock.patch.dict(
                sys.modules,
                {'verl.utils.fsdp_utils': fake_fsdp_utils_module()},
            ),
            fire_worker.FIREActorRolloutRefWorker.fire_param_context(worker),
        ):
            pass
        self.assertEqual(FakeFSDP.calls[-1]['offload_to_cpu'], False)
        self.assertEqual(
            FakeFSDPUtils.calls,
            [
                ('load', worker.actor_module_fsdp),
                ('offload', worker.actor_module_fsdp),
            ],
        )

    def test_fire_param_context_keeps_device_params_when_not_offloaded(self) -> None:
        FakeFSDP.calls.clear()
        FakeFSDPUtils.reset()
        worker = self.build_worker(param_offload=False)
        with (
            mock.patch.object(fire_worker, 'FullyShardedDataParallel', FakeFSDP),
            fire_worker.FIREActorRolloutRefWorker.fire_param_context(worker),
        ):
            pass
        self.assertEqual(FakeFSDP.calls[-1]['offload_to_cpu'], False)
        self.assertEqual(FakeFSDPUtils.calls, [])


class REDOWorkerRuntimeTest(unittest.TestCase):
    def build_worker(self, *, param_offload: bool):
        worker_cls = redo_worker.REDOActorRolloutRefWorker
        if not hasattr(worker_cls, 'redo_param_context'):
            self.skipTest('REDO runtime worker unavailable in this env')

        worker = object.__new__(worker_cls)
        worker.actor_module_fsdp = FakeFSDP()
        worker.config = SimpleNamespace(
            actor=SimpleNamespace(
                fsdp_config={'param_offload': param_offload}
            )
        )
        return worker

    def test_redo_param_context_uses_cpu_offload_when_enabled(self) -> None:
        FakeFSDP.calls.clear()
        FakeFSDPUtils.reset()
        worker = self.build_worker(param_offload=True)
        with (
            mock.patch.object(redo_worker, 'FullyShardedDataParallel', FakeFSDP),
            mock.patch.dict(
                sys.modules,
                {'verl.utils.fsdp_utils': fake_fsdp_utils_module()},
            ),
            redo_worker.REDOActorRolloutRefWorker.redo_param_context(worker),
        ):
            pass
        self.assertEqual(FakeFSDP.calls[-1]['offload_to_cpu'], False)
        self.assertEqual(
            FakeFSDPUtils.calls,
            [
                ('load', worker.actor_module_fsdp),
                ('offload', worker.actor_module_fsdp),
            ],
        )

    def test_redo_param_context_keeps_device_params_when_not_offloaded(self) -> None:
        FakeFSDP.calls.clear()
        FakeFSDPUtils.reset()
        worker = self.build_worker(param_offload=False)
        with (
            mock.patch.object(redo_worker, 'FullyShardedDataParallel', FakeFSDP),
            redo_worker.REDOActorRolloutRefWorker.redo_param_context(worker),
        ):
            pass
        self.assertEqual(FakeFSDP.calls[-1]['offload_to_cpu'], False)
        self.assertEqual(FakeFSDPUtils.calls, [])

    def test_redo_param_context_reloads_offloaded_optimizer_state(self) -> None:
        FakeFSDP.calls.clear()
        FakeFSDPUtils.reset()
        worker = self.build_worker(param_offload=True)
        worker.actor_optimizer = object()
        worker.config.actor.fsdp_config['optimizer_offload'] = True
        with (
            mock.patch.object(redo_worker, 'FullyShardedDataParallel', FakeFSDP),
            mock.patch.object(redo_worker, 'get_device_id', lambda: 3),
            mock.patch.dict(
                sys.modules,
                {'verl.utils.fsdp_utils': fake_fsdp_utils_module()},
            ),
            redo_worker.REDOActorRolloutRefWorker.redo_param_context(worker),
        ):
            pass
        self.assertEqual(FakeFSDP.calls[-1]['offload_to_cpu'], False)
        self.assertEqual(
            FakeFSDPUtils.calls,
            [
                ('load', worker.actor_module_fsdp),
                ('load_optimizer', worker.actor_optimizer, 3),
                ('offload_optimizer', worker.actor_optimizer),
                ('offload', worker.actor_module_fsdp),
            ],
        )

    def test_redo_task_switch_uses_compute_device_when_params_are_offloaded(self) -> None:
        if torch is None:
            self.skipTest('torch unavailable')

        worker_cls = redo_worker.REDOActorRolloutRefWorker
        if not hasattr(worker_cls, 'apply_redo_task_switch'):
            self.skipTest('REDO runtime worker unavailable in this env')

        model = torch.nn.Linear(2, 2)
        batch = SimpleNamespace(
            batch={
                'input_ids': torch.ones(2, 2),
                'attention_mask': torch.ones(2, 2),
                'position_ids': torch.ones(2, 2),
            },
            non_tensor_batch={},
        )
        worker = SimpleNamespace(
            _is_actor=True,
            rank=0,
            actor_optimizer=object(),
            redo_config=SimpleNamespace(
                enabled=True,
                tau=0.1,
                use_lecun_init=False,
                calibration_examples=2,
            ),
            redo_actor_model=lambda: model,
            redo_forward_module=lambda: model,
            redo_model_runtime_context=contextlib.nullcontext,
            redo_reset_context=lambda *, model_already_loaded: contextlib.nullcontext(),
            redo_compute_device=lambda actor_model: worker_cls.redo_compute_device(
                worker,
                actor_model,
            ),
        )
        recorded_devices = []

        def fake_move(model_inputs, *, device):
            recorded_devices.append(str(device))
            return model_inputs

        with (
            mock.patch.object(redo_worker, 'get_device_name', lambda: 'cuda'),
            mock.patch.object(redo_worker, 'get_device_id', lambda: 0),
            mock.patch.object(
                redo_worker,
                'build_redo_target_blocks',
                lambda unused_model: [SimpleNamespace(name='block0')],
            ),
            mock.patch.object(
                redo_worker,
                'move_model_inputs_to_device',
                fake_move,
            ),
            mock.patch.object(
                redo_worker,
                'capture_redo_scores',
                lambda unused_module, unused_targets, unused_inputs: {
                    'block0': torch.tensor([0.0])
                },
            ),
            mock.patch.object(
                redo_worker,
                'build_redo_masks',
                lambda unused_activations, *, tau: {
                    'block0': torch.tensor([True])
                },
            ),
            mock.patch.object(
                redo_worker,
                'apply_redo_reset_from_masks',
                lambda **unused_kwargs: {
                    'applied': True,
                    'dormant_count': 1,
                    'total_units': 1,
                },
            ),
        ):
            summary = worker_cls.apply_redo_task_switch(
                worker,
                'task_a',
                'task_b',
                batch,
            )

        self.assertTrue(summary['applied'])
        self.assertEqual(recorded_devices, ['cuda:0'])


if __name__ == '__main__':
    unittest.main()
