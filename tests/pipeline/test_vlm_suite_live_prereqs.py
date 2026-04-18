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
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class VlmSuiteLivePrereqsTest(unittest.TestCase):
    def test_build_live_contract_and_audit_ready_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            vlm_root = root / 'VisuLogic-Train'
            eval_root = root / 'VisuLogic-Eval'
            _install_fake_vlm_root(vlm_root)
            eval_root.mkdir(parents=True, exist_ok=True)
            contracts = build_vlm_suite_live_contract(vlm_root=vlm_root)
            self.assertEqual(
                [contract.profile_id for contract in contracts],
                ['qwen2_5vl7b_rloo', 'internvl2_5_38b_rloo'],
            )
            report = audit_vlm_suite_live_prereqs(
                vlm_root=vlm_root,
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

    def test_live_prereq_cli_reports_missing_eval_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            vlm_root = root / 'VisuLogic-Train'
            _install_fake_vlm_root(vlm_root)
            result = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / 'tools/audit/audit_vlm_suite_live_prereqs.py'),
                    '--vlm-root', str(vlm_root),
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
    (examples_root / 'visulogic_train_qwen.jsonl').write_text('[]\n', encoding='utf-8')
    (examples_root / 'visulogic_train_internvl.jsonl').write_text('[]\n', encoding='utf-8')
    (examples_root / 'images').mkdir(parents=True, exist_ok=True)
    (examples_root / 'images' / '00000.png').write_bytes(b'png')


if __name__ == '__main__':
    unittest.main()
