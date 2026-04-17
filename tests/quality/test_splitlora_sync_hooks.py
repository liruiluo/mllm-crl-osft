from __future__ import annotations

import io
import unittest
from collections import OrderedDict
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest import mock

from continual_reasoning_gym.core.adapters.splitlora import sync_debug


class FakeTensor:
    def __init__(self, value: float):
        self.value = value

    def detach(self):
        return self

    def float(self):
        return self

    def norm(self):
        return self

    def cpu(self):
        return self

    def __float__(self) -> float:
        return self.value


def fake_collect_lora_params(_module, _layered_summon, _base_sync_done):
    return OrderedDict([('layer.lora_A.weight', FakeTensor(2.0))])


class FakeVLLMExtension:
    def _update_weights(self, weights, peft_config, base_sync_done):
        return list(weights), peft_config, base_sync_done


class SplitLoRASyncDebugTest(unittest.TestCase):
    def test_install_hooks_patches_collect_and_update_paths(self) -> None:
        fake_fsdp_utils = SimpleNamespace(
            __name__='verl.utils.fsdp_utils',
            collect_lora_params=fake_collect_lora_params,
        )
        fake_fsdp_workers = SimpleNamespace(
            __name__='verl.workers.fsdp_workers',
            collect_lora_params=fake_fsdp_utils.collect_lora_params,
        )
        fake_transformer_impl = SimpleNamespace(
            __name__='verl.workers.engine.fsdp.transformer_impl',
            collect_lora_params=fake_fsdp_utils.collect_lora_params,
        )
        fake_vllm_utils = SimpleNamespace(
            __name__='verl.workers.rollout.vllm_rollout.utils',
            vLLMColocateWorkerExtension=FakeVLLMExtension,
        )
        import_map = {
            'verl.utils.fsdp_utils': fake_fsdp_utils,
            'verl.workers.fsdp_workers': fake_fsdp_workers,
            'verl.workers.engine.fsdp.transformer_impl': fake_transformer_impl,
            'verl.workers.rollout.vllm_rollout.utils': fake_vllm_utils,
        }

        def fake_import(name: str):
            return import_map[name]

        state = sync_debug.SplitLoRASyncDebugState()
        with mock.patch.dict(
            sync_debug.os.environ,
            {
                'CRG_SPLITLORA_SYNC_DEBUG': '1',
                'CRG_SPLITLORA_SYNC_DEBUG_INITIAL_PRINTS': '5',
            },
            clear=False,
        ), mock.patch.object(
            sync_debug,
            'splitlora_sync_debug_state',
            state,
        ), mock.patch(
            'continual_reasoning_gym.core.adapters.splitlora.sync_debug.importlib.import_module',
            side_effect=fake_import,
        ):
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                self.assertTrue(sync_debug.install_splitlora_sync_debug_hooks())
                fake_fsdp_workers.collect_lora_params(
                    None,
                    layered_summon=False,
                    base_sync_done=True,
                )
                fake_vllm_utils.vLLMColocateWorkerExtension()._update_weights(
                    [('layer.lora_B.weight', FakeTensor(1.0))],
                    {'r': 1},
                    base_sync_done=True,
                )

        output = buffer.getvalue()
        self.assertIn('hooks installed', output)
        self.assertIn('collect_lora_params', output)
        self.assertIn('rollout_update_weights', output)

    def test_install_hooks_tolerates_missing_rollout_extension(self) -> None:
        fake_fsdp_utils = SimpleNamespace(
            __name__='verl.utils.fsdp_utils',
            collect_lora_params=fake_collect_lora_params,
        )
        fake_fsdp_workers = SimpleNamespace(
            __name__='verl.workers.fsdp_workers',
            collect_lora_params=fake_fsdp_utils.collect_lora_params,
        )
        fake_transformer_impl = SimpleNamespace(
            __name__='verl.workers.engine.fsdp.transformer_impl',
            collect_lora_params=fake_fsdp_utils.collect_lora_params,
        )
        fake_vllm_utils = SimpleNamespace(
            __name__='verl.workers.rollout.vllm_rollout.utils',
        )
        import_map = {
            'verl.utils.fsdp_utils': fake_fsdp_utils,
            'verl.workers.fsdp_workers': fake_fsdp_workers,
            'verl.workers.engine.fsdp.transformer_impl': fake_transformer_impl,
            'verl.workers.rollout.vllm_rollout.utils': fake_vllm_utils,
        }

        state = sync_debug.SplitLoRASyncDebugState()
        with mock.patch.dict(
            sync_debug.os.environ,
            {'CRG_SPLITLORA_SYNC_DEBUG': '1'},
            clear=False,
        ), mock.patch.object(
            sync_debug,
            'splitlora_sync_debug_state',
            state,
        ), mock.patch(
            'continual_reasoning_gym.core.adapters.splitlora.sync_debug.importlib.import_module',
            side_effect=import_map.__getitem__,
        ):
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                self.assertTrue(sync_debug.install_splitlora_sync_debug_hooks())
                fake_fsdp_workers.collect_lora_params(
                    None,
                    layered_summon=False,
                    base_sync_done=False,
                )

        output = buffer.getvalue()
        self.assertIn('hooks installed', output)
        self.assertIn('rollout_update_weights hook unavailable', output)
        self.assertIn('collect_lora_params', output)


if __name__ == '__main__':
    unittest.main()
