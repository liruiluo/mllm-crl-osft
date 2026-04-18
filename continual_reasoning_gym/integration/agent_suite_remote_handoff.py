from __future__ import annotations

from pathlib import Path
import shlex
import subprocess
from typing import Callable, Iterable, Sequence

from continual_reasoning_gym.integration.agent_suite_live import (
    audit_agent_suite_live_prereqs,
)
from continual_reasoning_gym.integration.vlm_suite_remote_handoff import (
    DEFAULT_REMOTE_WORKSPACE_ROOT,
    RemoteSyncItem,
    _build_rsync_commands,
    _describe_git_root,
    _quote_command,
)


DEFAULT_AGENT_CANDIDATE_TARGET_HOSTS = ('8gpu', '8npu', '4npu')
DEFAULT_AGENT_LANE_RELATIVE_ROOT = (
    Path('运行产物')
    / '实验产物'
    / 'continual-reasoning-gym'
    / 'lanes'
    / 'agent_suite_first_wave'
)


def audit_agent_suite_remote_handoff(
    *,
    repo_root: Path | None = None,
    agent_root: Path | None = None,
    target_host: str | None = None,
    remote_workspace_root: Path = DEFAULT_REMOTE_WORKSPACE_ROOT,
    available_conda_envs: Iterable[str] | None = None,
    candidate_env_addrs: tuple[str, ...] = (
        'http://127.0.0.1:36005',
        'http://127.0.0.1:5000',
    ),
    addr_probe: Callable[[str], bool] | None = None,
    candidate_target_hosts: tuple[str, ...] = DEFAULT_AGENT_CANDIDATE_TARGET_HOSTS,
) -> dict[str, object]:
    resolved_paths = _resolve_agent_handoff_paths(
        repo_root=repo_root,
        agent_root=agent_root,
        remote_workspace_root=remote_workspace_root,
    )
    sync_items = _build_agent_sync_items(
        repo_root=resolved_paths['repo_root'],
        agent_root=resolved_paths['agent_root'],
        remote_workspace_root=resolved_paths['remote_workspace_root'],
    )
    sync_payloads = [item.as_dict() for item in sync_items]
    sync_blockers = [
        f"missing_sync_source:{item['label']}"
        for item in sync_payloads
        if item['required'] and not item['exists']
    ]
    live_audit = audit_agent_suite_live_prereqs(
        agent_root=resolved_paths['agent_root'],
        available_conda_envs=available_conda_envs,
        candidate_env_addrs=candidate_env_addrs,
        addr_probe=addr_probe,
    )
    remote_lane_root = (
        resolved_paths['remote_workspace_root'] / DEFAULT_AGENT_LANE_RELATIVE_ROOT
    )
    remote_manifest_path = remote_lane_root / 'manifest.json'
    remote_commands = _build_agent_remote_commands(
        repo_root=resolved_paths['remote_workspace_root'] / 'code' / 'continual-reasoning-gym',
        target_host=target_host,
        remote_agent_root=resolved_paths['remote_workspace_root'] / 'code' / 'AgentGym-RL',
        remote_lane_root=remote_lane_root,
        remote_manifest_path=remote_manifest_path,
    )
    return {
        'suite_id': 'agent',
        'source_format': 'agent_suite_remote_handoff_v1',
        'preferred_target_host': target_host,
        'candidate_target_hosts': list(candidate_target_hosts),
        'local_workspace_root': str(resolved_paths['workspace_root']),
        'local_code_root': str(resolved_paths['code_root']),
        'remote_workspace_root': str(resolved_paths['remote_workspace_root']),
        'handoff_ready': not sync_blockers,
        'sync_ready': not sync_blockers,
        'sync_blockers': sync_blockers,
        'remote_run_blockers': list(live_audit['blockers']),
        'sync_items': sync_payloads,
        'local_repo_snapshots': {
            'continual_reasoning_gym': _describe_git_root(resolved_paths['repo_root']),
            'AgentGym-RL': _describe_git_root(resolved_paths['agent_root']),
        },
        'local_live_prereq_audit': live_audit,
        'remote_lane_root': str(remote_lane_root),
        'remote_manifest_path': str(remote_manifest_path),
        'suggested_sync_commands': (
            _build_rsync_commands(sync_items, target_host=target_host)
            if target_host
            else []
        ),
        'remote_commands': remote_commands,
    }


def _resolve_agent_handoff_paths(
    *,
    repo_root: Path | None,
    agent_root: Path | None,
    remote_workspace_root: Path,
) -> dict[str, Path]:
    resolved_repo_root = (
        Path(__file__).resolve().parents[2]
        if repo_root is None
        else repo_root.resolve()
    )
    workspace_root = resolved_repo_root.parents[1]
    code_root = workspace_root / 'code'
    return {
        'repo_root': resolved_repo_root,
        'workspace_root': workspace_root,
        'code_root': code_root,
        'agent_root': (
            (code_root / 'AgentGym-RL')
            if agent_root is None
            else agent_root.resolve()
        ),
        'remote_workspace_root': remote_workspace_root,
    }


def _build_agent_sync_items(
    *,
    repo_root: Path,
    agent_root: Path,
    remote_workspace_root: Path,
) -> tuple[RemoteSyncItem, ...]:
    return (
        RemoteSyncItem(
            label='crg_repo',
            title='CRG family-owned core repo',
            kind='repo',
            local_path=repo_root,
            remote_path=remote_workspace_root / 'code' / 'continual-reasoning-gym',
        ),
        RemoteSyncItem(
            label='agent_repo',
            title='AgentGym-RL repo',
            kind='repo',
            local_path=agent_root,
            remote_path=remote_workspace_root / 'code' / 'AgentGym-RL',
        ),
    )


def _build_agent_remote_commands(
    *,
    repo_root: Path,
    target_host: str | None,
    remote_agent_root: Path,
    remote_lane_root: Path,
    remote_manifest_path: Path,
) -> dict[str, object]:
    commands = {
        'audit_live_prereqs': [
            'python3',
            'tools/audit/audit_agent_suite_live_prereqs.py',
            '--agent-root', str(remote_agent_root),
        ],
        'prepare_lane': [
            'python3',
            'tools/prepare/prepare_agent_suite_lane.py',
            '--agent-root', str(remote_agent_root),
            '--output-root', str(remote_lane_root),
            '--manifest-out', str(remote_manifest_path),
        ],
        'run_external_eval_lane': [
            'python3',
            'tools/run/run_agent_suite_external_eval_lane.py',
            '--manifest', str(remote_manifest_path),
        ],
    }
    return {
        'target_host': target_host,
        'cwd': str(repo_root),
        'commands': {
            name: {
                'argv': argv,
                'shell': _quote_command(argv),
            }
            for name, argv in commands.items()
        },
    }
