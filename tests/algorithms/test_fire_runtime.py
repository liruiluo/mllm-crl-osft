from __future__ import annotations

import json
import unittest
from pathlib import Path

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover
    torch = None

from continual_reasoning_gym.orchestration import (
    prepare_experiment_from_payload,
)
from continual_reasoning_gym.core.mechanisms.reset.fire import FIREConfig, apply_fire_reset


@unittest.skipIf(torch is None, 'torch not installed in this test environment')
class FIREResetTest(unittest.TestCase):
    def test_apply_fire_reset_changes_linear_weight(self) -> None:
        model = torch.nn.Sequential(
            torch.nn.Linear(4, 4, bias=False),
            torch.nn.ReLU(),
            torch.nn.Linear(4, 3, bias=False),
        )
        before = model[0].weight.detach().clone()
        summary = apply_fire_reset(model, FIREConfig(enabled=True, ns_steps=3))

        self.assertTrue(summary['applied'])
        self.assertEqual(summary['num_reset_modules'], 2)
        self.assertFalse(torch.equal(before, model[0].weight.detach()))


class FIREPrepareManifestTest(unittest.TestCase):
    def test_prepare_fire_manifest_uses_benchmark_runtime(self) -> None:
        payload = prepare_experiment_from_payload(
            {
                'experiment_name': 'unit_fire',
                'task_config': '/tmp/fake-task.yaml',
                'model_path': 'Qwen/Qwen3-4B',
                'output_root': '/tmp/crg-fire-test',
                'method': {
                    'name': 'fire',
                    'trainer_config_name': 'ppo_trainer',
                    'extra_overrides': [],
                    'fire': {
                        'enabled': True,
                        'ns_steps': 7,
                        'include_lm_head': True,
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
            ['-m', 'continual_reasoning_gym.core.adapters.fire.train'],
        )
        self.assertIn('++fire.enabled=true', overrides)
        self.assertIn('++fire.ns_steps=7', overrides)
        self.assertIn('++fire.include_lm_head=true', overrides)
