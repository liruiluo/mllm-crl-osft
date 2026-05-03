from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shlex
import subprocess
from typing import Callable, Sequence

from continual_reasoning_gym.integration.vlm_suite_data import (
    audit_vlm_suite_benchmark_data_root,
)
from continual_reasoning_gym.integration.vlm_suite_live import (
    audit_vlm_suite_live_prereqs,
)
from continual_reasoning_gym.integration.vlm_suite_train_data import (
    audit_vlm_suite_train_data_root,
)


DEFAULT_REMOTE_WORKSPACE_ROOT = Path('/workspace/crl-benchmark-workspace')
REMOTE_WORKSPACE_ROOT_BY_TARGET_HOST = {
    '8gpu': Path('/mnt/local0/luolirui/projects/crlvr'),
}
DEFAULT_VLM_TARGET_HOST = '8gpu'
DEFAULT_VLM_LANE_RELATIVE_ROOT = (
    Path('运行产物')
    / '实验产物'
    / 'continual-reasoning-gym'
    / 'lanes'
    / 'vlm_suite_first_wave'
)


@dataclass(frozen=True)
class RemoteSyncItem:
    label: str
    title: str
    kind: str
    local_path: Path
    remote_path: Path
    required: bool = True

    def as_dict(self) -> dict[str, object]:
        exists = self.local_path.exists()
        return {
            'label': self.label,
            'title': self.title,
            'kind': self.kind,
            'local_path': str(self.local_path),
            'remote_path': str(self.remote_path),
            'required': self.required,
            'exists': exists,
            'ready': exists if self.required else True,
        }


def audit_vlm_suite_remote_handoff(
    *,
    repo_root: Path | None = None,
    vlm_root: Path | None = None,
    eval_root: Path | None = None,
    benchmark_data_root: Path | None = None,
    train_data_root: Path | None = None,
    target_host: str = DEFAULT_VLM_TARGET_HOST,
    remote_workspace_root: Path | None = None,
    addr_probe: Callable[[str], bool] | None = None,
    ray_cli_probe: Callable[[], bool] | None = None,
    ray_python_probe: Callable[[], bool] | None = None,
) -> dict[str, object]:
    resolved_paths = _resolve_vlm_handoff_paths(
        repo_root=repo_root,
        vlm_root=vlm_root,
        eval_root=eval_root,
        benchmark_data_root=benchmark_data_root,
        train_data_root=train_data_root,
        target_host=target_host,
        remote_workspace_root=remote_workspace_root,
    )
    sync_items = _build_vlm_sync_items(
        repo_root=resolved_paths['repo_root'],
        vlm_root=resolved_paths['vlm_root'],
        eval_root=resolved_paths['eval_root'],
        benchmark_data_root=resolved_paths['benchmark_data_root'],
        train_data_root=resolved_paths['train_data_root'],
        remote_workspace_root=resolved_paths['remote_workspace_root'],
    )
    sync_payloads = [item.as_dict() for item in sync_items]
    sync_blockers = [
        f"missing_sync_source:{item['label']}"
        for item in sync_payloads
        if item['required'] and not item['exists']
    ]
    benchmark_data_audit = audit_vlm_suite_benchmark_data_root(
        data_root=resolved_paths['benchmark_data_root'],
    )
    train_data_audit = audit_vlm_suite_train_data_root(
        data_root=resolved_paths['train_data_root'],
    )
    local_live_prereq_audit = audit_vlm_suite_live_prereqs(
        vlm_root=resolved_paths['vlm_root'],
        train_data_root=resolved_paths['train_data_root'],
        eval_root=resolved_paths['eval_root'],
        addr_probe=addr_probe,
        ray_cli_probe=ray_cli_probe,
        ray_python_probe=ray_python_probe,
    )
    if not benchmark_data_audit['ready']:
        sync_blockers.append('missing_benchmark_data_root')
    if not train_data_audit['ready']:
        sync_blockers.append('missing_train_data_root')

    remote_lane_root = (
        resolved_paths['remote_workspace_root'] / DEFAULT_VLM_LANE_RELATIVE_ROOT
    )
    remote_manifest_path = remote_lane_root / 'manifest.json'
    remote_commands = _build_vlm_remote_commands(
        repo_root=resolved_paths['remote_workspace_root'] / 'code' / 'continual-reasoning-gym',
        target_host=target_host,
        remote_vlm_root=resolved_paths['remote_workspace_root'] / 'code' / 'VisuLogic-Train',
        remote_eval_root=resolved_paths['remote_workspace_root'] / 'code' / 'VisuLogic-Eval',
        remote_train_data_root=(
            resolved_paths['remote_workspace_root']
            / '运行产物'
            / '实验产物'
            / 'continual-reasoning-gym'
            / 'external-data'
            / 'VisuLogic-Train'
        ),
        remote_benchmark_data_root=(
            resolved_paths['remote_workspace_root']
            / '运行产物'
            / '实验产物'
            / 'continual-reasoning-gym'
            / 'external-data'
            / 'VisuLogic'
        ),
        remote_lane_root=remote_lane_root,
        remote_manifest_path=remote_manifest_path,
    )
    return {
        'suite_id': 'vlm',
        'source_format': 'vlm_suite_remote_handoff_v1',
        'preferred_target_host': target_host,
        'local_workspace_root': str(resolved_paths['workspace_root']),
        'local_code_root': str(resolved_paths['code_root']),
        'remote_workspace_root': str(resolved_paths['remote_workspace_root']),
        'handoff_ready': not sync_blockers,
        'sync_ready': not sync_blockers,
        'sync_blockers': sync_blockers,
        'remote_run_blockers': list(local_live_prereq_audit['blockers']),
        'sync_items': sync_payloads,
        'local_repo_snapshots': {
            'continual_reasoning_gym': _describe_git_root(resolved_paths['repo_root']),
            'VisuLogic-Train': _describe_git_root(resolved_paths['vlm_root']),
            'VisuLogic-Eval': _describe_git_root(resolved_paths['eval_root']),
        },
        'local_benchmark_data_audit': benchmark_data_audit,
        'local_train_data_audit': train_data_audit,
        'local_live_prereq_audit': local_live_prereq_audit,
        'remote_lane_root': str(remote_lane_root),
        'remote_manifest_path': str(remote_manifest_path),
        'suggested_sync_commands': _build_rsync_commands(sync_items, target_host=target_host),
        'remote_commands': remote_commands,
    }


def _resolve_vlm_handoff_paths(
    *,
    repo_root: Path | None,
    vlm_root: Path | None,
    eval_root: Path | None,
    benchmark_data_root: Path | None,
    train_data_root: Path | None,
    target_host: str | None,
    remote_workspace_root: Path | None,
) -> dict[str, Path]:
    resolved_repo_root = (
        Path(__file__).resolve().parents[2]
        if repo_root is None
        else repo_root.resolve()
    )
    workspace_root = resolved_repo_root.parents[1]
    code_root = workspace_root / 'code'
    outputs_root = (
        workspace_root / '运行产物' / '实验产物' / 'continual-reasoning-gym'
    )
    return {
        'repo_root': resolved_repo_root,
        'workspace_root': workspace_root,
        'code_root': code_root,
        'vlm_root': (
            (code_root / 'VisuLogic-Train')
            if vlm_root is None
            else vlm_root.resolve()
        ),
        'eval_root': (
            (code_root / 'VisuLogic-Eval')
            if eval_root is None
            else eval_root.resolve()
        ),
        'benchmark_data_root': (
            (outputs_root / 'external-data' / 'VisuLogic')
            if benchmark_data_root is None
            else benchmark_data_root.resolve()
        ),
        'train_data_root': (
            (outputs_root / 'external-data' / 'VisuLogic-Train')
            if train_data_root is None
            else train_data_root.resolve()
        ),
        'remote_workspace_root': (
            remote_workspace_root
            if remote_workspace_root is not None
            else default_remote_workspace_root_for_target(target_host)
        ),
    }


def default_remote_workspace_root_for_target(target_host: str | None) -> Path:
    if target_host is None:
        return DEFAULT_REMOTE_WORKSPACE_ROOT
    return REMOTE_WORKSPACE_ROOT_BY_TARGET_HOST.get(
        target_host,
        DEFAULT_REMOTE_WORKSPACE_ROOT,
    )


def _build_vlm_sync_items(
    *,
    repo_root: Path,
    vlm_root: Path,
    eval_root: Path,
    benchmark_data_root: Path,
    train_data_root: Path,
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
            label='vlm_train_repo',
            title='VisuLogic-Train repo',
            kind='repo',
            local_path=vlm_root,
            remote_path=remote_workspace_root / 'code' / 'VisuLogic-Train',
        ),
        RemoteSyncItem(
            label='vlm_eval_repo',
            title='VisuLogic-Eval repo',
            kind='repo',
            local_path=eval_root,
            remote_path=remote_workspace_root / 'code' / 'VisuLogic-Eval',
        ),
        RemoteSyncItem(
            label='vlm_benchmark_data_root',
            title='VLM benchmark data root',
            kind='data_root',
            local_path=benchmark_data_root,
            remote_path=(
                remote_workspace_root
                / '运行产物'
                / '实验产物'
                / 'continual-reasoning-gym'
                / 'external-data'
                / 'VisuLogic'
            ),
        ),
        RemoteSyncItem(
            label='vlm_train_data_root',
            title='VLM training-data root',
            kind='data_root',
            local_path=train_data_root,
            remote_path=(
                remote_workspace_root
                / '运行产物'
                / '实验产物'
                / 'continual-reasoning-gym'
                / 'external-data'
                / 'VisuLogic-Train'
            ),
        ),
    )


def _build_vlm_remote_commands(
    *,
    repo_root: Path,
    target_host: str,
    remote_vlm_root: Path,
    remote_eval_root: Path,
    remote_train_data_root: Path,
    remote_benchmark_data_root: Path,
    remote_lane_root: Path,
    remote_manifest_path: Path,
) -> dict[str, object]:
    commands = {
        'audit_live_prereqs': [
            'python3',
            'tools/audit/audit_vlm_suite_live_prereqs.py',
            '--vlm-root', str(remote_vlm_root),
            '--train-data-root', str(remote_train_data_root),
            '--eval-root', str(remote_eval_root),
        ],
        'prepare_lane': [
            'python3',
            'tools/prepare/prepare_vlm_suite_lane.py',
            '--eval-root', str(remote_eval_root),
            '--output-root', str(remote_lane_root),
            '--manifest-out', str(remote_manifest_path),
        ],
        'prepare_stage_inputs': [
            'python3',
            'tools/prepare/prepare_vlm_suite_stage_inputs.py',
            '--manifest', str(remote_manifest_path),
            '--source-data', str(remote_benchmark_data_root / 'data.jsonl'),
            '--source-images-dir', str(remote_benchmark_data_root / 'images'),
        ],
        'run_external_eval_lane': [
            'python3',
            'tools/run/run_vlm_suite_external_eval_lane.py',
            '--manifest', str(remote_manifest_path),
            '--model-path', '<remote_model_path>',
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


def _build_rsync_commands(
    sync_items: Sequence[RemoteSyncItem],
    *,
    target_host: str,
) -> list[str]:
    commands: list[str] = []
    for item in sync_items:
        if not item.local_path.exists():
            continue
        source = _format_rsync_source(item.local_path)
        destination = f'{target_host}:{_format_rsync_destination(item.remote_path)}'
        commands.append(
            _quote_command(['rsync', '-a', '--delete', source, destination])
        )
    return commands


def _format_rsync_source(path: Path) -> str:
    if path.is_dir():
        return f'{path}/'
    return str(path)


def _format_rsync_destination(path: Path) -> str:
    if path.suffix:
        return str(path)
    return f'{path}/'


def _quote_command(argv: Sequence[str]) -> str:
    return ' '.join(shlex.quote(part) for part in argv)


def _describe_git_root(path: Path) -> dict[str, object]:
    if not path.exists():
        return {
            'path': str(path),
            'exists': False,
        }
    if not (path / '.git').exists():
        return {
            'path': str(path),
            'exists': True,
            'is_git_repo': False,
        }
    branch = _git_stdout(path, ['rev-parse', '--abbrev-ref', 'HEAD'])
    commit = _git_stdout(path, ['rev-parse', '--short', 'HEAD'])
    status = _git_stdout(path, ['status', '--short'])
    return {
        'path': str(path),
        'exists': True,
        'is_git_repo': True,
        'branch': branch,
        'commit': commit,
        'dirty': bool(status),
    }


def _git_stdout(repo_root: Path, argv: Sequence[str]) -> str:
    result = subprocess.run(
        ['git', '-C', str(repo_root), *argv],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return ''
    return result.stdout.strip()
