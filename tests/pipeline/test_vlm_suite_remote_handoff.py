from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from continual_reasoning_gym.integration.vlm_suite_remote_handoff import (
    audit_vlm_suite_remote_handoff,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class VlmSuiteRemoteHandoffTest(unittest.TestCase):
    def test_remote_handoff_reports_sync_items_and_remote_commands(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            workspace_root = Path(tmpdir) / 'crl-benchmark-workspace'
            repo_root = workspace_root / 'code' / 'continual-reasoning-gym'
            repo_root.mkdir(parents=True, exist_ok=True)
            vlm_root = workspace_root / 'code' / 'VisuLogic-Train'
            eval_root = workspace_root / 'code' / 'VisuLogic-Eval'
            benchmark_data_root = (
                workspace_root
                / '运行产物' / '实验产物' / 'continual-reasoning-gym' / 'external-data' / 'VisuLogic'
            )
            train_data_root = (
                workspace_root
                / '运行产物' / '实验产物' / 'continual-reasoning-gym' / 'external-data' / 'VisuLogic-Train'
            )
            _install_fake_vlm_root(vlm_root)
            (eval_root / 'evaluation').mkdir(parents=True, exist_ok=True)
            (eval_root / 'evaluation' / 'eval_model.py').write_text('print("ok")\n', encoding='utf-8')
            _install_fake_benchmark_data_root(benchmark_data_root)
            _install_fake_train_data_root(train_data_root)
            payload = audit_vlm_suite_remote_handoff(
                repo_root=repo_root,
                vlm_root=vlm_root,
                eval_root=eval_root,
                benchmark_data_root=benchmark_data_root,
                train_data_root=train_data_root,
                addr_probe=lambda addr: addr == 'http://127.0.0.1:5000/get_reward',
                ray_cli_probe=lambda: False,
                ray_python_probe=lambda: False,
            )
            self.assertTrue(payload['handoff_ready'])
            self.assertEqual(payload['preferred_target_host'], '8gpu')
            self.assertEqual(len(payload['sync_items']), 5)
            self.assertIn('missing_ray_cli', payload['remote_run_blockers'])
            self.assertIn('missing_ray_python_module', payload['remote_run_blockers'])
            self.assertEqual(len(payload['suggested_sync_commands']), 5)
            self.assertIn(
                'tools/prepare/prepare_vlm_suite_stage_inputs.py',
                payload['remote_commands']['commands']['prepare_stage_inputs']['shell'],
            )

    def test_remote_handoff_cli_uses_explicit_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            workspace_root = Path(tmpdir) / 'crl-benchmark-workspace'
            repo_root = workspace_root / 'code' / 'continual-reasoning-gym'
            repo_root.mkdir(parents=True, exist_ok=True)
            vlm_root = workspace_root / 'code' / 'VisuLogic-Train'
            eval_root = workspace_root / 'code' / 'VisuLogic-Eval'
            benchmark_data_root = (
                workspace_root
                / '运行产物' / '实验产物' / 'continual-reasoning-gym' / 'external-data' / 'VisuLogic'
            )
            train_data_root = (
                workspace_root
                / '运行产物' / '实验产物' / 'continual-reasoning-gym' / 'external-data' / 'VisuLogic-Train'
            )
            _install_fake_vlm_root(vlm_root)
            (eval_root / 'evaluation').mkdir(parents=True, exist_ok=True)
            (eval_root / 'evaluation' / 'eval_model.py').write_text('print("ok")\n', encoding='utf-8')
            _install_fake_benchmark_data_root(benchmark_data_root)
            _install_fake_train_data_root(train_data_root)
            result = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / 'tools' / 'audit' / 'audit_vlm_suite_remote_handoff.py'),
                    '--repo-root', str(repo_root),
                    '--vlm-root', str(vlm_root),
                    '--eval-root', str(eval_root),
                    '--benchmark-data-root', str(benchmark_data_root),
                    '--train-data-root', str(train_data_root),
                    '--remote-workspace-root', '/remote/workspace',
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            payload = json.loads(result.stdout)
            self.assertEqual(payload['remote_workspace_root'], '/remote/workspace')
            self.assertEqual(payload['preferred_target_host'], '8gpu')
            self.assertTrue(payload['handoff_ready'])
            self.assertTrue(payload['sync_items'][0]['exists'])


def _install_fake_vlm_root(vlm_root: Path) -> None:
    examples_root = vlm_root / 'examples' / 'visulogic'
    examples_root.mkdir(parents=True, exist_ok=True)
    for name in (
        'rloo_qwen2_5vl7b.sh',
        'rloo_internvl2_5_38b.sh',
        'srun_qwen2_5vl7b.sh',
        'srun_internvl2_5_38b.sh',
    ):
        (examples_root / name).write_text('#!/usr/bin/env bash\n', encoding='utf-8')
    (examples_root / 'visulogic_train_qwen.jsonl').write_text('[]\n', encoding='utf-8')
    (examples_root / 'visulogic_train_internvl.jsonl').write_text('[]\n', encoding='utf-8')
    (examples_root / 'images').mkdir(parents=True, exist_ok=True)
    (examples_root / 'images' / '00000.png').write_bytes(b'png')


def _install_fake_benchmark_data_root(data_root: Path) -> None:
    (data_root / 'images').mkdir(parents=True, exist_ok=True)
    (data_root / 'data.jsonl').write_text('{"tag": "Quantitative Reasoning"}\n', encoding='utf-8')
    (data_root / 'images.zip').write_bytes(b'zip')
    (data_root / 'images' / '00000.png').write_bytes(b'png')


def _install_fake_train_data_root(data_root: Path) -> None:
    (data_root / 'images').mkdir(parents=True, exist_ok=True)
    (data_root / 'visulogic_train_qwen.jsonl').write_text('[]\n', encoding='utf-8')
    (data_root / 'visulogic_train_internvl.jsonl').write_text('[]\n', encoding='utf-8')
    (data_root / 'visulogic_train_solution.jsonl').write_text('[]\n', encoding='utf-8')
    (data_root / 'images.zip').write_bytes(b'zip')
    (data_root / 'images' / '00000.png').write_bytes(b'png')


if __name__ == '__main__':
    unittest.main()
