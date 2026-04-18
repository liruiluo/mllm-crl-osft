from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

CASES = (
    (
        'continual_reasoning_gym.core.adapters.fire',
        'continual_reasoning_gym.core.adapters.fire.worker',
        'FIREActorRolloutRefWorker',
    ),
    (
        'continual_reasoning_gym.core.adapters.muon',
        'continual_reasoning_gym.core.adapters.muon.harmony_cache',
        'ensure_harmony_encoding_ready',
    ),
    (
        'continual_reasoning_gym.core.mechanisms.replay',
        'continual_reasoning_gym.core.mechanisms.replay.prompt_replay',
        'PromptReplayConfig',
    ),
    (
        'continual_reasoning_gym.core.mechanisms.reset',
        'continual_reasoning_gym.core.mechanisms.reset.fire',
        'FIREConfig',
    ),
    (
        'continual_reasoning_gym.core.adapters.splitlora',
        'continual_reasoning_gym.core.adapters.splitlora.config',
        'SplitLoRAConfig',
    ),
    (
        'continual_reasoning_gym.integration',
        'continual_reasoning_gym.integration.agent_suite_bridge',
        'build_agent_suite_bridge_payload',
    ),
    (
        'continual_reasoning_gym.integration',
        'continual_reasoning_gym.integration.agent_suite_lane',
        'build_agent_suite_lane_manifest',
    ),
    (
        'continual_reasoning_gym.integration',
        'continual_reasoning_gym.integration.agent_suite_lane',
        'run_agent_suite_external_eval_lane',
    ),
    (
        'continual_reasoning_gym.integration',
        'continual_reasoning_gym.integration.agent_suite_extractors',
        'resolve_agent_stage_extractor_spec',
    ),
    (
        'continual_reasoning_gym.integration',
        'continual_reasoning_gym.integration.agent_suite_live',
        'audit_agent_suite_live_prereqs',
    ),
    (
        'continual_reasoning_gym.integration',
        'continual_reasoning_gym.integration.vlm_suite_bridge',
        'build_vlm_stage_end_eval_payload_from_eval_artifacts',
    ),
    (
        'continual_reasoning_gym.integration',
        'continual_reasoning_gym.integration.vlm_suite_data',
        'bootstrap_vlm_suite_benchmark_data_root',
    ),
    (
        'continual_reasoning_gym.integration',
        'continual_reasoning_gym.integration.vlm_suite_train_data',
        'bootstrap_vlm_suite_train_data_root',
    ),
    (
        'continual_reasoning_gym.integration',
        'continual_reasoning_gym.integration.vlm_suite_live',
        'start_vlm_suite_local_ray_head',
    ),
    (
        'continual_reasoning_gym.integration',
        'continual_reasoning_gym.integration.vlm_suite_lane',
        'build_vlm_suite_lane_manifest',
    ),
    (
        'continual_reasoning_gym.integration',
        'continual_reasoning_gym.integration.vlm_suite_lane',
        'prepare_vlm_suite_stage_inputs',
    ),
    (
        'continual_reasoning_gym.integration',
        'continual_reasoning_gym.integration.vlm_suite_lane',
        'run_vlm_suite_external_eval_stage',
    ),
    (
        'continual_reasoning_gym.integration',
        'continual_reasoning_gym.integration.vlm_suite_lane',
        'run_vlm_suite_external_eval_lane',
    ),
    (
        'continual_reasoning_gym.integration',
        'continual_reasoning_gym.integration.vlm_suite_live',
        'audit_vlm_suite_live_prereqs',
    ),
)


class TestRuntimeSubpackageLazyImport(unittest.TestCase):
    def test_import_package_without_preloading_impl_module(self):
        for package_name, impl_module, export_name in CASES:
            code = '\n'.join(
                [
                    'import importlib, sys',
                    f'package_name = {package_name!r}',
                    f'impl_module = {impl_module!r}',
                    f'export_name = {export_name!r}',
                    'module = importlib.import_module(package_name)',
                    (
                        'print(package_name, "preloaded", '
                        'impl_module in sys.modules)'
                    ),
                    'exported = getattr(module, export_name)',
                    'print(package_name, "export_ok", exported is not None)',
                    (
                        'print(package_name, "loaded_after_attr", '
                        'impl_module in sys.modules)'
                    ),
                ]
            )
            result = subprocess.run(
                [sys.executable, '-c', code],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            with self.subTest(package_name=package_name):
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(
                    f'{package_name} preloaded False',
                    result.stdout,
                )
                self.assertIn(f'{package_name} export_ok True', result.stdout)
                self.assertIn(
                    f'{package_name} loaded_after_attr True',
                    result.stdout,
                )


if __name__ == '__main__':
    unittest.main()
