from __future__ import annotations

import contextlib
import sys
import unittest
from types import ModuleType
from types import SimpleNamespace
from typing import ClassVar
from unittest import mock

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


def fake_fsdp_utils_module() -> ModuleType:
    module = ModuleType('verl.utils.fsdp_utils')
    module.load_fsdp_model_to_gpu = FakeFSDPUtils.load_fsdp_model_to_gpu
    module.offload_fsdp_model_to_cpu = (
        FakeFSDPUtils.offload_fsdp_model_to_cpu
    )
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


if __name__ == '__main__':
    unittest.main()
