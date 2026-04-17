from __future__ import annotations

import contextlib
import unittest
from types import SimpleNamespace
from typing import ClassVar
from unittest import mock

from continual_reasoning_gym.core.adapters.splitlora import (
    worker as splitlora_worker,
)


class SplitLoRAWorkerRuntimeTest(unittest.TestCase):
    def build_worker(self, *, param_offload: bool):
        worker_cls = splitlora_worker.SplitLoRAActorRolloutRefWorker
        if not hasattr(worker_cls, 'splitlora_param_context'):
            self.skipTest('SplitLoRA runtime worker unavailable in this env')

        worker = object.__new__(worker_cls)
        worker.actor_module_fsdp = FakeFSDP()
        worker.config = SimpleNamespace(
            actor=SimpleNamespace(
                fsdp_config={'param_offload': param_offload}
            )
        )
        return worker

    def test_splitlora_param_context_uses_cpu_offload_when_enabled(
        self,
    ) -> None:
        worker = self.build_worker(param_offload=True)
        with (
            mock.patch.object(
                splitlora_worker,
                'FullyShardedDataParallel',
                FakeFSDP,
            ),
            splitlora_worker.SplitLoRAActorRolloutRefWorker.splitlora_param_context(
                worker
            ),
        ):
            pass
        self.assertEqual(FakeFSDP.calls[-1]['offload_to_cpu'], True)

    def test_splitlora_param_context_keeps_device_params_when_not_offloaded(
        self,
    ) -> None:
        worker = self.build_worker(param_offload=False)
        with (
            mock.patch.object(
                splitlora_worker,
                'FullyShardedDataParallel',
                FakeFSDP,
            ),
            splitlora_worker.SplitLoRAActorRolloutRefWorker.splitlora_param_context(
                worker
            ),
        ):
            pass
        self.assertEqual(FakeFSDP.calls[-1]['offload_to_cpu'], False)

    def test_activate_splitlora_task_resets_base_sync_after_finalize(
        self,
    ) -> None:
        worker_cls = splitlora_worker.SplitLoRAActorRolloutRefWorker
        if not hasattr(worker_cls, 'activate_splitlora_task'):
            self.skipTest('SplitLoRA runtime worker unavailable in this env')

        worker = object.__new__(worker_cls)
        worker.config = SimpleNamespace(model={})
        worker.base_sync_done = True
        worker.rank = 0

        def actor_model():
            return object()

        worker.splitlora_actor_model = actor_model
        worker.splitlora_param_context = contextlib.nullcontext

        with (
            mock.patch.object(
                splitlora_worker,
                'resolve_splitlora_config',
                return_value=SimpleNamespace(enabled=True),
            ),
            mock.patch.object(
                splitlora_worker,
                'is_peft_model',
                return_value=True,
            ),
            mock.patch.object(
                splitlora_worker,
                'transition_task',
                return_value={
                    'task_name': 'task_b',
                    'finalized_previous_task': 'task_a',
                    'finalized_layers': None,
                },
            ),
        ):
            payload = worker_cls.activate_splitlora_task(worker, 'task_b')

        self.assertEqual(payload['task_name'], 'task_b')
        self.assertFalse(worker.base_sync_done)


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


if __name__ == '__main__':
    unittest.main()
