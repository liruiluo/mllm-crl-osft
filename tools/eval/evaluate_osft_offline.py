from __future__ import annotations

import argparse
import json
import os
import sys
from importlib import import_module
from pathlib import Path

try:
    from tools.bootstrap_repo import (
        ensure_repo_root,
    )
except ModuleNotFoundError:  # pragma: no cover
    REPO_ROOT_FOR_BOOTSTRAP = Path(__file__).resolve().parents[2]
    repo_root_str = str(REPO_ROOT_FOR_BOOTSTRAP)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)
    from crg_repo_bootstrap_loader import load_bootstrap_attr

    ensure_repo_root = load_bootstrap_attr(
        anchor_file=__file__,
        depth=2,
        name='ensure_repo_root',
    )

REPO_ROOT = ensure_repo_root()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            'Run local offline-HF continual evaluation for an OSFT run.'
        )
    )
    parser.add_argument(
        '--repo-root',
        '--snapshot-root',
        dest='repo_root',
        type=Path,
        required=True,
    )
    parser.add_argument('--exp-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--final-row-output', type=Path, required=True)
    parser.add_argument(
        '--train-log',
        type=Path,
        action='append',
        required=True,
    )
    parser.add_argument('--examples-per-task', type=int, default=8)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--temperature', type=float, default=1.0)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--max-prompt-length', type=int, default=1024)
    parser.add_argument('--max-new-tokens', type=int, default=1024)
    parser.add_argument('--batch-size', type=int, default=2)
    return parser


def resolve_cpu_eval_thread_cap() -> int:
    default_cap = min(os.cpu_count() or 8, 8)
    thread_cap = int(os.environ.get('CRG_CPU_EVAL_THREADS', default_cap))
    if thread_cap < 1:
        raise ValueError(
            f'CRG_CPU_EVAL_THREADS must be >= 1, got {thread_cap}'
        )
    return thread_cap


def load_evaluate_osft_offline():
    module = import_module(
        'continual_reasoning_gym.core.adapters.osft.offline_cl_eval'
    )
    return module.evaluate_osft_offline


def resolve_requested_device(argv: list[str]) -> str:
    for index, item in enumerate(argv):
        if item == '--device' and index + 1 < len(argv):
            return argv[index + 1]
        if item.startswith('--device='):
            return item.split('=', 1)[1]
    return 'auto'


def configure_cpu_eval_environment(argv: list[str]) -> int | None:
    requested_device = resolve_requested_device(argv)
    if requested_device != 'cpu':
        return None

    thread_cap = resolve_cpu_eval_thread_cap()
    os.environ.setdefault('OPENBLAS_NUM_THREADS', str(thread_cap))
    os.environ.setdefault('OMP_NUM_THREADS', str(thread_cap))
    os.environ.setdefault('MKL_NUM_THREADS', str(thread_cap))
    os.environ.setdefault('NUMEXPR_NUM_THREADS', str(thread_cap))
    os.environ.setdefault('VECLIB_MAXIMUM_THREADS', str(thread_cap))
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    return thread_cap


def main() -> int:
    configure_cpu_eval_environment(sys.argv[1:])
    evaluate_osft_offline = load_evaluate_osft_offline()

    parser = build_parser()
    args = parser.parse_args()
    payload = evaluate_osft_offline(
        snapshot_root=args.repo_root.resolve(),
        benchmark_root=REPO_ROOT.resolve(),
        exp_dir=args.exp_dir.resolve(),
        output_path=args.output.resolve(),
        final_row_output_path=args.final_row_output.resolve(),
        train_log_paths=[path.resolve() for path in args.train_log],
        examples_per_task=args.examples_per_task,
        device=args.device,
        temperature=args.temperature,
        seed=args.seed,
        max_prompt_length=args.max_prompt_length,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
    )
    print(
        json.dumps(
            {
                'output': str(args.output.resolve()),
                'metrics': payload['metrics'],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
