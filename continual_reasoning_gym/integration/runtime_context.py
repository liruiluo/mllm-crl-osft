from __future__ import annotations

import os
import sys
from pathlib import Path

from continual_reasoning_gym.core.methods import (
    requires_mini_trainer_src,
    resolve_runner_module_name,
)


def resolve_first_existing(
    env_name: str,
    candidates: list[Path],
) -> Path:
    env_value = os.environ.get(env_name)
    if env_value:
        candidate = Path(env_value).expanduser().resolve()
        if candidate.exists():
            return candidate
        raise FileNotFoundError(
            f'{env_name} points to a missing path: {candidate}'
        )

    for candidate in candidates:
        resolved = candidate.expanduser().resolve()
        if resolved.exists():
            return resolved
    raise FileNotFoundError(
        f'missing required path for {env_name}; tried: '
        + ', '.join(str(path) for path in candidates)
    )


def install_runtime_context(
    *,
    method_id: str,
    repo_root: Path,
    benchmark_root: Path,
) -> dict[str, str]:
    home = Path.home()
    workspace_root = benchmark_root.parent
    env_map = {
        'MLLM_CRL_UPSTREAM_ROOT': str(
            resolve_first_existing(
                'MLLM_CRL_UPSTREAM_ROOT',
                [
                    workspace_root / 'mllm-crl',
                    repo_root,
                    benchmark_root,
                ],
            )
        ),
        'VERL_UPSTREAM_ROOT': str(
            resolve_first_existing(
                'VERL_UPSTREAM_ROOT',
                [
                    workspace_root / 'verl',
                    Path('/verl'),
                    workspace_root / 'mllm-crl' / 'verl',
                    home / 'huawei_share' / 'rlvr-crl-4npu' / 'verl',
                    home / 'huawei_share' / 'rlvr-crl' / 'verl',
                    home / 'bigai_share' / 'crlvr' / 'verl',
                ],
            )
        ),
    }

    mini_trainer_candidates = [
        workspace_root / 'mini_trainer' / 'src',
        home / 'huawei_share' / 'mini_trainer' / 'src',
    ]
    try:
        env_map['MINI_TRAINER_SRC_ROOT'] = str(
            resolve_first_existing(
                'MINI_TRAINER_SRC_ROOT',
                mini_trainer_candidates,
            )
        )
    except FileNotFoundError:
        if requires_mini_trainer_src(method_id):
            raise

    os.environ.update(env_map)

    path_entries = [
        str(repo_root.resolve()),
        env_map['MLLM_CRL_UPSTREAM_ROOT'],
        str(benchmark_root.resolve()),
        env_map['VERL_UPSTREAM_ROOT'],
    ]
    mini_trainer_root = env_map.get('MINI_TRAINER_SRC_ROOT')
    if mini_trainer_root is not None:
        path_entries.append(mini_trainer_root)

    existing_pythonpath = [
        entry
        for entry in os.environ.get('PYTHONPATH', '').split(os.pathsep)
        if entry
    ]
    merged_pythonpath: list[str] = []
    for entry in path_entries + existing_pythonpath:
        if entry not in merged_pythonpath:
            merged_pythonpath.append(entry)
    os.environ['PYTHONPATH'] = os.pathsep.join(merged_pythonpath)

    for entry in reversed(merged_pythonpath):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    return env_map


def resolve_runtime_hooks(method_id: str) -> tuple[str, str]:
    return (
        'continual_reasoning_gym.core.task_config',
        resolve_runner_module_name(method_id),
    )


def instantiate_runtime_runner(runner_module):
    for class_name in (
        'SplitLoRAReasoningGymRunner',
        'OSFTReasoningGymRunner',
        'EWCReasoningGymRunner',
        'FIREResettingReasoningGymRunner',
        'REDOReasoningGymRunner',
        'PromptReplayReasoningGymRunner',
        'BenchmarkReasoningGymRunner',
        'ReasoningGymRunner',
    ):
        runner_cls = getattr(runner_module, class_name, None)
        if runner_cls is not None:
            return runner_cls()

    raise AttributeError(
        f'no supported ReasoningGym runner class found in {runner_module!r}'
    )
