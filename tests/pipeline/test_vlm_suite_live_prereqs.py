from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from continual_reasoning_gym.integration.vlm_suite_live import (
    audit_vlm_suite_live_prereqs,
    build_vlm_suite_live_contract,
    build_vlm_suite_local_ray_head_command,
    start_vlm_suite_local_ray_head,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class VlmSuiteLivePrereqsTest(unittest.TestCase):
    def test_local_ray_head_contract_has_expected_ports(self) -> None:
        command = build_vlm_suite_local_ray_head_command()
        self.assertEqual(
            command,
            [
                'ray',
                'start',
                '--head',
                '--node-ip-address',
                '127.0.0.1',
                '--dashboard-host',
                '0.0.0.0',
                '--port',
                '6379',
                '--dashboard-port',
                '8265',
                '--resources',
                '{"COMPUTE": 100000000000000.0, "HEAD": 100000000000000.0}',
            ],
        )

    def test_build_live_contract_and_audit_ready_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            vlm_root = root / 'VisuLogic-Train'
            eval_root = root / 'VisuLogic-Eval'
            _install_fake_vlm_root(vlm_root)
            _install_fake_eval_root(eval_root)
            train_data_root = root / 'external-data' / 'VisuLogic-Train'
            _install_fake_train_data_root(train_data_root)
            contracts = build_vlm_suite_live_contract(
                vlm_root=vlm_root,
                train_data_root=train_data_root,
            )
            self.assertEqual(
                [contract.profile_id for contract in contracts],
                ['qwen2_5vl7b_rloo', 'internvl2_5_38b_rloo'],
            )
            report = audit_vlm_suite_live_prereqs(
                vlm_root=vlm_root,
                train_data_root=train_data_root,
                eval_root=eval_root,
                addr_probe=lambda addr: addr in {
                    'http://127.0.0.1:8265',
                    'http://127.0.0.1:5000/get_reward',
                },
                ray_cli_probe=lambda: True,
                ray_python_probe=lambda: True,
            )
            self.assertTrue(report['ray_cli_available'])
            self.assertTrue(report['ray_python_available'])
            self.assertTrue(report['ready'])
            self.assertEqual(report['blockers'], [])
            self.assertEqual(
                report['ray_start_command'],
                build_vlm_suite_local_ray_head_command(),
            )

    def test_live_prereq_cli_reports_missing_eval_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            vlm_root = root / 'VisuLogic-Train'
            train_data_root = root / 'external-data' / 'VisuLogic-Train'
            _install_fake_vlm_root(vlm_root)
            _install_fake_train_data_root(train_data_root)
            result = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / 'tools/audit/audit_vlm_suite_live_prereqs.py'),
                    '--vlm-root', str(vlm_root),
                    '--train-data-root', str(train_data_root),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            payload = json.loads(result.stdout)
            self.assertFalse(payload['eval_reference_root_exists'])
            self.assertIn('missing_local_eval_reference_root', payload['blockers'])

    def test_start_local_ray_head_dry_run(self) -> None:
        result = start_vlm_suite_local_ray_head(dry_run=True)
        self.assertEqual(result['status'], 'dry_run')
        self.assertEqual(result['command'], build_vlm_suite_local_ray_head_command())


def _install_fake_vlm_root(vlm_root: Path) -> None:
    examples_root = vlm_root / 'examples' / 'visulogic'
    examples_root.mkdir(parents=True, exist_ok=True)
    script_payloads = {
        'rloo_qwen2_5vl7b.sh': '\n'.join(
            [
                'NODE_RANK=${1:-0}',
                'export DATASET="visulogic_train_qwen.jsonl"',
                'PRETRAIN_MODEL="Qwen/Qwen2.5-VL-7B-Instruct"',
                "export RAY_ADDRESS='http://127.0.0.1:8265'",
                'python -m openrlhf.models.remote_rm.option_verifier --dataset $DATASET --input_key message --prompt-template chatml > "log/remote_rm.log" 2>&1 &',
                'ray job submit \\',
                '   -- python3 -m openrlhf.cli.train_ppo_ray \\',
                '   --remote_rm_url http://127.0.0.1:5000/get_reward \\',
                '   --pretrain $PRETRAIN_MODEL \\',
                '   --prompt_data $DATASET',
            ]
        ),
        'rloo_internvl2_5_38b.sh': '\n'.join(
            [
                'NODE_RANK=${1:-0}',
                'export DATASET="visulogic_train_internvl.jsonl"',
                'PRETRAIN_MODEL="OpenGVLab/InternVL2_5-38B"',
                "export RAY_ADDRESS='http://127.0.0.1:8265'",
                'python -m openrlhf.models.remote_rm.option_verifier --dataset $DATASET --input_key message --prompt-template chatml > "log/remote_rm.log" 2>&1 &',
                'ray job submit \\',
                '   -- python3 -m openrlhf.cli.train_ppo_ray \\',
                '   --remote_rm_url http://127.0.0.1:5000/get_reward \\',
                '   --pretrain $PRETRAIN_MODEL \\',
                '   --prompt_data $DATASET',
            ]
        ),
        'srun_qwen2_5vl7b.sh': 'bash train.sh rloo_qwen2_5vl7b.sh\n',
        'srun_internvl2_5_38b.sh': 'bash train.sh rloo_internvl2_5_38b.sh\n',
    }
    for name, payload in script_payloads.items():
        (examples_root / name).write_text(payload + '\n', encoding='utf-8')


def _install_fake_train_data_root(data_root: Path) -> None:
    (data_root / 'images').mkdir(parents=True, exist_ok=True)
    (data_root / 'visulogic_train_qwen.jsonl').write_text('[]\n', encoding='utf-8')
    (data_root / 'visulogic_train_internvl.jsonl').write_text('[]\n', encoding='utf-8')
    (data_root / 'images' / '00000.png').write_bytes(b'png')


def _install_fake_eval_root(eval_root: Path) -> None:
    package_root = eval_root / 'evaluation'
    package_root.mkdir(parents=True, exist_ok=True)
    (package_root / '__init__.py').write_text('', encoding='utf-8')
    (package_root / 'eval_model.py').write_text(
        'def main():\n'
        '    return "ok"\n',
        encoding='utf-8',
    )


if __name__ == '__main__':
    unittest.main()
