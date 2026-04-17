from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

try:
    import peft
    import torch
    from peft import LoraConfig, TaskType

    from continual_reasoning_gym.core.adapters.splitlora.checkpoint import (
        load_runtime_state,
        prime_runtime_state,
        save_runtime_state,
    )
    from continual_reasoning_gym.core.adapters.splitlora.model import transition_task
    from continual_reasoning_gym.core.adapters.splitlora.peft_patch import (
        enable_splitlora,
        restore_splitlora,
    )
except ImportError:  # pragma: no cover
    peft = None
    torch = None
    LoraConfig = None
    TaskType = None
    load_runtime_state = None
    prime_runtime_state = None
    save_runtime_state = None
    transition_task = None
    enable_splitlora = None
    restore_splitlora = None


VERL_AVAILABLE = importlib.util.find_spec('verl') is not None


@unittest.skipIf(
    torch is None or peft is None or not VERL_AVAILABLE,
    'torch/peft/verl is not available in this environment',
)
class SplitLoRARuntimeCheckpointTest(unittest.TestCase):
    def test_prime_runtime_state_restores_basis_shape_before_weight_load(
        self,
    ) -> None:
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.q_proj = torch.nn.Linear(4, 4, bias=False)

            def forward(self, input_ids=None, **kwargs):
                x = input_ids if input_ids is not None else kwargs['x']
                return self.q_proj(x)

        restore_splitlora()
        enable_splitlora(
            {
                'splitlora': {
                    'enabled': True,
                    'rank': 2,
                    'alpha': 4,
                    'target_modules': ['q_proj'],
                    'feature_sample_size': 8,
                    'feature_sample_per_step': 4,
                    'max_basis_size': 4,
                }
            }
        )
        model = peft.get_peft_model(
            Model(),
            LoraConfig(
                task_type=TaskType.FEATURE_EXTRACTION,
                r=1,
                lora_alpha=1,
                target_modules=['q_proj'],
            ),
        )
        layer = model.base_model.model.q_proj

        transition_task(model, 'task_a')
        for _ in range(8):
            model(input_ids=torch.randn(2, 4))
        with torch.no_grad():
            layer.lora_B['default'].weight.fill_(1.0)
        transition_task(model, 'task_b')
        self.assertGreater(int(layer.splitlora_feature_basis.shape[1]), 0)

        state_dict = model.state_dict()
        with tempfile.TemporaryDirectory() as tmpdir:
            state_path = Path(tmpdir) / 'splitlora_state.json'
            save_runtime_state(state_path, model)

            restored_without_prime = peft.get_peft_model(
                Model(),
                LoraConfig(
                    task_type=TaskType.FEATURE_EXTRACTION,
                    r=1,
                    lora_alpha=1,
                    target_modules=['q_proj'],
                ),
            )
            with self.assertRaises(RuntimeError):
                restored_without_prime.load_state_dict(state_dict)

            restored_with_prime = peft.get_peft_model(
                Model(),
                LoraConfig(
                    task_type=TaskType.FEATURE_EXTRACTION,
                    r=1,
                    lora_alpha=1,
                    target_modules=['q_proj'],
                ),
            )
            prime_runtime_state(state_path, restored_with_prime)
            load_result = restored_with_prime.load_state_dict(state_dict)
            load_runtime_state(state_path, restored_with_prime)

            self.assertFalse(load_result.missing_keys)
            self.assertFalse(load_result.unexpected_keys)
            restored_layer = restored_with_prime.base_model.model.q_proj
            self.assertEqual(
                tuple(restored_layer.splitlora_feature_basis.shape),
                tuple(layer.splitlora_feature_basis.shape),
            )

        restore_splitlora()


if __name__ == '__main__':
    unittest.main()
