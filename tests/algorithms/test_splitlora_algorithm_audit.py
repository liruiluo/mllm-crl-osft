from __future__ import annotations

import unittest

from continual_reasoning_gym.core.adapters.splitlora.config import SplitLoRAConfig
from continual_reasoning_gym.core.adapters.splitlora.layer import SplitLoRALinear
from continual_reasoning_gym.core.adapters.splitlora.model import (
    describe_splitlora_model,
    transition_task,
)


class FakeSplitLoRALayer(SplitLoRALinear):
    def __init__(self) -> None:
        self.prepare_calls: list[tuple[int, str, bool]] = []
        self.finalize_calls: list[tuple[int, str]] = []
        self.basis_dim = 0
        self.num_samples = 0
        self.task_index = -1

    def prepare_for_task(
        self,
        task_index: int,
        adapter_name: str = 'default',
        *,
        reset_adapter: bool = True,
    ) -> None:
        self.prepare_calls.append((task_index, adapter_name, reset_adapter))
        self.task_index = task_index

    def finalize_for_task(
        self,
        task_index: int,
        adapter_name: str = 'default',
    ) -> dict[str, object]:
        self.finalize_calls.append((task_index, adapter_name))
        self.basis_dim = task_index + 1
        self.num_samples = (task_index + 1) * 8
        return {
            'basis_dim': self.basis_dim,
            'num_samples': self.num_samples,
            'split_index': task_index,
            'retained_energy': 0.25 * (task_index + 1),
        }

    def describe_splitlora_state(self) -> dict[str, object]:
        return {
            'basis_dim': self.basis_dim,
            'num_samples': self.num_samples,
            'seen_tokens': len(self.prepare_calls),
            'task_index': self.task_index,
        }


class FakePeftModel:
    def __init__(self) -> None:
        self.peft_config = {'default': object()}
        self.active_adapter = 'default'
        self.active_adapters = ['default']
        self.layer = FakeSplitLoRALayer()
        self.adapter_history: list[str] = []

    def set_adapter(
        self,
        adapter_name: str,
        *,
        inference_mode: bool = False,
    ):
        del inference_mode
        self.active_adapter = adapter_name
        self.active_adapters = [adapter_name]
        self.adapter_history.append(adapter_name)

    def named_modules(self):
        yield '', self
        yield 'decoder.block.q_proj', self.layer


class SplitLoRALifecycleAuditTest(unittest.TestCase):
    def test_transition_finalizes_previous_task_and_records_tracker(self):
        model = FakePeftModel()
        config = SplitLoRAConfig()

        first = transition_task(model, 'task_a', config)
        second = transition_task(model, 'task_b', config)
        description = describe_splitlora_model(model)

        self.assertIsNone(first['finalized_previous_task'])
        self.assertEqual(second['finalized_previous_task'], 'task_a')
        self.assertEqual(model.layer.prepare_calls[0], (0, 'default', True))
        self.assertEqual(model.layer.prepare_calls[1], (1, 'default', True))
        self.assertEqual(model.layer.finalize_calls, [(0, 'default')])
        self.assertEqual(second['finalized_summary']['layer_count'], 1)
        self.assertEqual(
            second['finalized_summary']['nonzero_basis_layers'],
            1,
        )
        self.assertEqual(description['state']['active_task'], 'task_b')
        self.assertEqual(len(description['subspace_history']), 1)
        self.assertEqual(
            description['subspace_history'][0]['task_name'],
            'task_a',
        )
        self.assertEqual(
            description['subspace_history'][0]['basis_dim'],
            1,
        )

    def test_revisit_requires_explicit_allow_task_reuse(self):
        model = FakePeftModel()
        default_config = SplitLoRAConfig()
        transition_task(model, 'task_a', default_config)
        transition_task(model, 'task_b', default_config)

        with self.assertRaisesRegex(ValueError, 'allow_task_reuse=true'):
            transition_task(model, 'task_a', default_config)

    def test_allow_task_reuse_resumes_without_resetting_adapter(self):
        model = FakePeftModel()
        reuse_config = SplitLoRAConfig(allow_task_reuse=True)

        transition_task(model, 'task_a', reuse_config)
        transition_task(model, 'task_b', reuse_config)
        reused = transition_task(model, 'task_a', reuse_config)

        self.assertEqual(reused['task_name'], 'task_a')
        self.assertEqual(reused['finalized_previous_task'], 'task_b')
        self.assertEqual(model.layer.finalize_calls[-1], (1, 'default'))
        self.assertEqual(model.layer.prepare_calls[-1], (0, 'default', False))


if __name__ == '__main__':
    unittest.main()
