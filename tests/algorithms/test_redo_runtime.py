from __future__ import annotations

import json
import unittest
from pathlib import Path
from types import SimpleNamespace

try:
    import numpy as np
except ModuleNotFoundError:  # pragma: no cover
    np = None

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover
    torch = None

from continual_reasoning_gym.orchestration import (
    prepare_experiment_from_payload,
)
from continual_reasoning_gym.core.mechanisms.reset.redo import (
    RedoConfig,
    apply_redo_reset,
    extract_model_inputs,
)
from continual_reasoning_gym.core.task_lifecycle import install_task_switch_hook


@unittest.skipIf(torch is None, 'torch not installed in this test environment')
class RedoResetTest(unittest.TestCase):
    def test_apply_redo_reset_reinitializes_dormant_rows(self) -> None:
        class ToyRedoBlock(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.gate_proj = torch.nn.Linear(4, 6, bias=False)
                self.up_proj = torch.nn.Linear(4, 6, bias=False)
                self.down_proj = torch.nn.Linear(6, 4, bias=False)

            def forward(
                self,
                input_ids,
                attention_mask=None,
                position_ids=None,
                *,
                use_cache: bool = False,
            ):
                del attention_mask, position_ids, use_cache
                x = input_ids.float()
                hidden = torch.relu(self.gate_proj(x)) * self.up_proj(x)
                output = self.down_proj(hidden)
                return SimpleNamespace(logits=output, hidden_states=hidden)

        model = ToyRedoBlock()
        with torch.no_grad():
            model.gate_proj.weight[0].zero_()
            model.up_proj.weight[0].zero_()
            model.down_proj.weight[:, 0].fill_(1.0)

        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        batch = SimpleNamespace(
            batch={
                'input_ids': torch.randn(8, 4),
                'attention_mask': None,
                'position_ids': None,
            }
        )
        before_gate = model.gate_proj.weight.detach().clone()
        before_up = model.up_proj.weight.detach().clone()

        summary = apply_redo_reset(
            forward_module=model,
            actor_model=model,
            optimizer=optimizer,
            batch=batch,
            config=RedoConfig(
                enabled=True,
                tau=0.1,
                use_lecun_init=False,
                calibration_examples=4,
            ),
        )

        self.assertTrue(summary['applied'])
        self.assertGreaterEqual(summary['dormant_count'], 1)
        self.assertFalse(
            torch.equal(before_gate[0], model.gate_proj.weight[0])
        )
        self.assertFalse(
            torch.equal(before_up[0], model.up_proj.weight[0])
        )
        self.assertTrue(
            torch.allclose(
                model.down_proj.weight[:, 0],
                torch.zeros_like(model.down_proj.weight[:, 0]),
            )
        )


class RedoPrepareManifestTest(unittest.TestCase):
    def test_prepare_redo_manifest_uses_benchmark_runtime(self) -> None:
        payload = prepare_experiment_from_payload(
            {
                'experiment_name': 'unit_redo',
                'task_config': '/tmp/fake-task.yaml',
                'model_path': 'Qwen/Qwen3-4B',
                'output_root': '/tmp/crg-redo-test',
                'method': {
                    'name': 'redo',
                    'trainer_config_name': 'ppo_trainer',
                    'extra_overrides': [],
                    'redo': {
                        'enabled': True,
                        'tau': 0.2,
                        'use_lecun_init': True,
                        'calibration_examples': 6,
                    },
                },
            }
        )

        run_root = Path(str(payload['run_root']))
        launch_manifest = json.loads(
            (run_root / 'manifests' / 'launch.json').read_text(
                encoding='utf-8'
            )
        )
        overrides = set(launch_manifest['hydra_overrides'])
        command = launch_manifest['command']

        self.assertEqual(
            command[1:3],
            ['-m', 'continual_reasoning_gym.core.adapters.redo.train'],
        )
        self.assertIn('++redo.enabled=true', overrides)
        self.assertIn('++redo.tau=0.2', overrides)
        self.assertIn('++redo.use_lecun_init=true', overrides)
        self.assertIn('++redo.calibration_examples=6', overrides)


class TaskLifecycleBatchForwardTest(unittest.TestCase):
    class DummyDataset:
        def __init__(self) -> None:
            self.current_task = 'task_a'

        def on_batch_end(self, _batch) -> None:
            self.current_task = 'task_b'

    def test_install_task_switch_hook_can_forward_batch(self) -> None:
        dataset = self.DummyDataset()
        seen = {}

        installed = install_task_switch_hook(
            dataset,
            on_task_switch=lambda previous_task, current_task, batch: (
                seen.update(
                    {
                        'previous_task': previous_task,
                        'current_task': current_task,
                        'batch': batch,
                    }
                )
            ),
            hook_attr='_redo_test_hook',
            pass_batch=True,
        )

        self.assertTrue(installed)
        dataset.on_batch_end({'step': 1})
        self.assertEqual(seen['previous_task'], 'task_a')
        self.assertEqual(seen['current_task'], 'task_b')
        self.assertEqual(seen['batch'], {'step': 1})


class RedoExtractModelInputsTest(unittest.TestCase):
    def test_accepts_empty_multi_modal_list(self) -> None:
        batch = SimpleNamespace(
            batch={
                'input_ids': [[1, 2], [3, 4]],
                'attention_mask': None,
                'position_ids': None,
            },
            non_tensor_batch={'multi_modal_inputs': [{}, {}]},
        )

        model_inputs = extract_model_inputs(batch, max_examples=2)

        self.assertEqual(model_inputs['multi_modal_inputs'], {})

    @unittest.skipIf(
        np is None,
        'numpy not installed in this test environment',
    )
    def test_accepts_empty_multi_modal_numpy_array(self) -> None:
        batch = SimpleNamespace(
            batch={
                'input_ids': [[1, 2], [3, 4]],
                'attention_mask': None,
                'position_ids': None,
            },
            non_tensor_batch={
                'multi_modal_inputs': np.array(
                    [{}, {}],
                    dtype=object,
                )
            },
        )

        model_inputs = extract_model_inputs(batch, max_examples=2)

        self.assertEqual(model_inputs['multi_modal_inputs'], {})

    def test_rejects_non_empty_multi_modal_payload(self) -> None:
        batch = SimpleNamespace(
            batch={
                'input_ids': [[1, 2], [3, 4]],
                'attention_mask': None,
                'position_ids': None,
            },
            non_tensor_batch={'multi_modal_inputs': [{'image': 'present'}]},
        )

        with self.assertRaisesRegex(
            ValueError,
            'text-only calibration batches',
        ):
            extract_model_inputs(batch, max_examples=1)
