from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from continual_reasoning_gym.integration.agent_suite_live import (
    audit_agent_suite_live_prereqs,
    build_agent_suite_live_contract,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class AgentSuiteLivePrereqsTest(unittest.TestCase):
    def test_build_live_contract_and_audit_ready_lane(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            agent_root = root / 'AgentGym-RL'
            _install_fake_live_agent_root(agent_root, conda_env='base')
            contracts = build_agent_suite_live_contract(agent_root=agent_root)
            self.assertEqual(
                [contract.stage_id for contract in contracts],
                ['web_navigation', 'deep_search', 'scientific_tasks'],
            )
            self.assertEqual(
                contracts[0].train_data_path,
                (agent_root / 'AgentGym-RL' / 'AgentItemId' / 'webarena_train.json').resolve(),
            )
            report = audit_agent_suite_live_prereqs(
                agent_root=agent_root,
                available_conda_envs=('base',),
                addr_probe=lambda addr: addr == 'http://127.0.0.1:5000',
            )
            self.assertTrue(report['ready'])
            self.assertEqual(report['blockers'], [])
            self.assertTrue(all(stage['ready'] for stage in report['stages']))

    def test_live_prereq_cli_reports_host_ready_against_fake_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            agent_root = root / 'AgentGym-RL'
            _install_fake_live_agent_root(agent_root, conda_env='base')
            result = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / 'tools/audit/audit_agent_suite_live_prereqs.py'),
                    '--agent-root', str(agent_root),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            payload = json.loads(result.stdout)
            self.assertIn('http://127.0.0.1:5000', payload['candidate_env_addrs'])
            self.assertEqual(payload['candidate_env_addrs']['http://127.0.0.1:5000'], True)
            self.assertTrue(payload['ready'])

    def test_live_prereq_cli_handles_missing_conda_binary(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            agent_root = root / 'AgentGym-RL'
            empty_path_dir = root / 'empty-bin'
            empty_path_dir.mkdir(parents=True, exist_ok=True)
            _install_fake_live_agent_root(agent_root, conda_env='base')
            result = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / 'tools/audit/audit_agent_suite_live_prereqs.py'),
                    '--agent-root', str(agent_root),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
                env={
                    **os.environ,
                    'PATH': str(empty_path_dir),
                },
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            payload = json.loads(result.stdout)
            self.assertFalse(payload['ready'])
            self.assertIn('web_navigation:missing_train_conda_env', payload['blockers'])

    def test_live_prereq_reports_env_contract_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            agent_root = root / 'AgentGym-RL'
            _install_fake_live_agent_root(
                agent_root,
                conda_env='base',
                env_server_url='http://127.0.0.1:36005',
            )
            report = audit_agent_suite_live_prereqs(
                agent_root=agent_root,
                available_conda_envs=('base',),
                addr_probe=lambda addr: addr == 'http://127.0.0.1:36005',
            )
            self.assertFalse(report['ready'])
            self.assertIn(
                'web_navigation:train_env_contract_mismatch',
                report['blockers'],
            )
            self.assertIn(
                'scientific_tasks:eval_env_contract_mismatch',
                report['blockers'],
            )
            stage_map = {
                stage['stage_id']: stage
                for stage in report['stages']
            }
            self.assertFalse(
                stage_map['web_navigation'][
                    'train_env_contract_matches_documented'
                ]
            )
            self.assertTrue(
                stage_map['deep_search'][
                    'train_env_contract_matches_documented'
                ]
            )



def _install_fake_live_agent_root(
    agent_root: Path,
    *,
    conda_env: str,
    env_server_url: str = 'http://127.0.0.1:5000',
) -> None:
    task_names = ('webarena', 'searchqa', 'sciworld')
    for task_name in task_names:
        train_script = (
            agent_root / 'examples' / 'train' / 'AgentGym-RL' / f'{task_name}_train.sh'
        )
        eval_script = agent_root / 'examples' / 'eval' / f'{task_name}_eval.sh'
        train_script.parent.mkdir(parents=True, exist_ok=True)
        eval_script.parent.mkdir(parents=True, exist_ok=True)
        train_script.write_text(
            '\n'.join([
                'task_name="%s"' % task_name,
                'cd AgentGym-RL',
                'conda activate %s' % conda_env,
                f'env_server_url="{env_server_url}"',
                'pure_agent_model_name="Qwen2.5-7B-Instruct"',
                'agent_model_path="models/${pure_agent_model_name}"',
                'HYDRA_FULL_ERROR=1 python3 -m verl.agent_trainer.main_ppo \\',
                '    data.train_file=AgentItemId/${task_name}_train.json \\',
                '    actor_rollout_ref.agentgym.env_addr=${env_server_url} \\',
                '    actor_rollout_ref.model.path=${agent_model_path}',
            ]) + '\n',
            encoding='utf-8',
        )
        eval_script.write_text(
            '\n'.join([
                'task_name="%s"' % task_name,
                'cd AgentGym-RL',
                'conda activate %s' % conda_env,
                f'env_server_url="{env_server_url}"',
                'ckpt_path="global_step_150/actor"',
                'model_path=${ckpt_path}/huggingface',
                'cd AgentGym-RL/scripts',
                'HYDRA_FULL_ERROR=1 python3 -m verl.agent_trainer.main_generation \\',
                '    data.path=AgentEval/${task_name} \\',
                '    agentgym.env_addr=${env_server_url} \\',
                '    model.path=${model_path}',
            ]) + '\n',
            encoding='utf-8',
        )

    for task_name in task_names:
        (agent_root / 'AgentGym-RL' / 'AgentItemId').mkdir(parents=True, exist_ok=True)
        (agent_root / 'AgentGym-RL' / 'AgentEval' / task_name).mkdir(parents=True, exist_ok=True)
        (agent_root / 'AgentGym-RL' / 'AgentItemId' / f'{task_name}_train.json').write_text(
            '[]\n',
            encoding='utf-8',
        )
    (agent_root / 'AgentGym-RL' / 'models' / 'Qwen2.5-7B-Instruct').mkdir(parents=True, exist_ok=True)
    (agent_root / 'AgentGym-RL' / 'scripts' / 'global_step_150' / 'actor' / 'huggingface').mkdir(
        parents=True,
        exist_ok=True,
    )


if __name__ == '__main__':
    unittest.main()
