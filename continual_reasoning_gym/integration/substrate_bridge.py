from __future__ import annotations

"""Narrow compatibility bridge to the upstream substrate.

Keep direct imports from vendored/upstream `mllm_crl` centralized here so
benchmark-owned code can depend on one explicit boundary module instead of
sprinkling substrate imports across runtimes, datasets, and eval code.
"""

import os
import sys
from pathlib import Path


BENCHMARK_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = BENCHMARK_ROOT.parent


def install_default_substrate_import_paths() -> None:
    candidate_strings = [
        str(BENCHMARK_ROOT),
        os.environ.get('MLLM_CRL_UPSTREAM_ROOT'),
        os.environ.get('VERL_UPSTREAM_ROOT'),
        str(WORKSPACE_ROOT / 'mllm-crl'),
        str(WORKSPACE_ROOT / 'verl'),
        str(WORKSPACE_ROOT / 'mllm-crl' / 'verl'),
        '/workspace/verl',
        '/verl',
    ]

    for candidate_string in candidate_strings:
        if not candidate_string:
            continue
        candidate = Path(candidate_string).expanduser()
        if not candidate.exists():
            continue
        resolved = str(candidate.resolve())
        if resolved not in sys.path:
            sys.path.insert(0, resolved)


install_default_substrate_import_paths()

try:
    from mllm_crl.task.reasoning_gym.datasets import (
        ReasoningGymDataset,
    )
    from mllm_crl.task.reasoning_gym.datasets import (
        prepare_datasets as prepare_upstream_datasets,
    )
    from mllm_crl.task.reasoning_gym.task_runner import ReasoningGymRunner
    substrate_import_error = None
except ModuleNotFoundError as exc:
    substrate_import_error = exc

    def raise_substrate_import_error() -> None:
        raise ModuleNotFoundError(
            'mllm_crl substrate dependencies are unavailable; '
            'install the upstream runtime stack before using '
            'substrate-backed dataset/runner paths'
        ) from substrate_import_error

    class ReasoningGymDataset:
        def __init__(self, *args, **kwargs) -> None:
            raise_substrate_import_error()

    def prepare_upstream_datasets(*args, **kwargs):
        raise_substrate_import_error()

    class ReasoningGymRunner:
        def __init__(self, *args, **kwargs) -> None:
            raise_substrate_import_error()

__all__ = [
    'ReasoningGymDataset',
    'ReasoningGymRunner',
    'prepare_upstream_datasets',
]
