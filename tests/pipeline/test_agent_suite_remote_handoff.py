from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from continual_reasoning_gym.integration.agent_suite_remote_handoff import (
    audit_agent_suite_remote_handoff,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class AgentSuiteRemoteHandoffTest(unittest.TestCase):
    def test_remote_handoff_reports_candidate_hosts_and_commands(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            workspace_root = Path(tmpdir) / 'crl-benchmark-workspace'
            repo_root = workspace_root / 'code' / 'continual-reasoning-gym'
            repo_root.mkdir(parents=True, exist_ok=True)
            agent_root = workspace_root / 'code' / 'AgentGym-RL'
            _install_fake_agent_root(agent_root, conda_env='base')
            payload = audit_agent_suite_remote_handoff(
                repo_root=repo_root,
                agent_root=agent_root,
                target_host='8npu',
                available_conda_envs=('base',),
                addr_probe=lambda addr: addr == 'http://127.0.0.1:5000',
            )
            self.assertTrue(payload['handoff_ready'])
            self.assertEqual(payload['preferred_target_host'], '8npu')
            self.assertEqual(len(payload['sync_items']), 2)
            self.assertEqual(payload['remote_run_blockers'], [])
            self.assertEqual(len(payload['suggested_sync_commands']), 2)
            self.assertIn('--exclude', payload['suggested_sync_commands'][1])
            self.assertIn('AgentGym/agentenv-searchqa/retrieve_data/', payload['suggested_sync_commands'][1])
            self.assertIn(
                'tools/prepare/prepare_agent_suite_lane.py',
                payload['remote_commands']['commands']['prepare_lane']['shell'],
            )

    def test_remote_handoff_cli_accepts_host_agnostic_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            workspace_root = Path(tmpdir) / 'crl-benchmark-workspace'
            repo_root = workspace_root / 'code' / 'continual-reasoning-gym'
            repo_root.mkdir(parents=True, exist_ok=True)
            agent_root = workspace_root / 'code' / 'AgentGym-RL'
            _install_fake_agent_root(agent_root, conda_env='base')
            result = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / 'tools' / 'audit' / 'audit_agent_suite_remote_handoff.py'),
                    '--repo-root', str(repo_root),
                    '--agent-root', str(agent_root),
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
            self.assertEqual(payload['preferred_target_host'], None)
            self.assertEqual(payload['candidate_target_hosts'], ['8gpu', '8npu', '4npu'])
            self.assertEqual(payload['suggested_sync_commands'], [])

    def test_remote_handoff_cli_handles_missing_conda_binary(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            workspace_root = Path(tmpdir) / 'crl-benchmark-workspace'
            repo_root = workspace_root / 'code' / 'continual-reasoning-gym'
            repo_root.mkdir(parents=True, exist_ok=True)
            agent_root = workspace_root / 'code' / 'AgentGym-RL'
            empty_path_dir = workspace_root / 'empty-bin'
            empty_path_dir.mkdir(parents=True, exist_ok=True)
            _install_fake_agent_root(agent_root, conda_env='base')
            result = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / 'tools' / 'audit' / 'audit_agent_suite_remote_handoff.py'),
                    '--repo-root', str(repo_root),
                    '--agent-root', str(agent_root),
                    '--target-host', '8gpu',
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
            self.assertIn('web_navigation:missing_train_conda_env', payload['remote_run_blockers'])


def _install_fake_agent_root(agent_root: Path, *, conda_env: str) -> None:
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
                f'task_name="{task_name}"',
                'cd AgentGym-RL',
                f'conda activate {conda_env}',
                'env_server_url="http://127.0.0.1:5000"',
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
                f'task_name="{task_name}"',
                'cd AgentGym-RL',
                f'conda activate {conda_env}',
                'env_server_url="http://127.0.0.1:5000"',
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
            '[]\n', encoding='utf-8'
        )
    (agent_root / 'AgentGym-RL' / 'models' / 'Qwen2.5-7B-Instruct').mkdir(parents=True, exist_ok=True)
    (agent_root / 'AgentGym-RL' / 'scripts' / 'global_step_150' / 'actor' / 'huggingface').mkdir(
        parents=True,
        exist_ok=True,
    )


if __name__ == '__main__':
    unittest.main()
