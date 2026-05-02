from __future__ import annotations

import sys
import argparse
from pathlib import Path

try:
    from tools.bootstrap_repo import (
        ensure_repo_root,
        load_attr,
    )
except ModuleNotFoundError:  # pragma: no cover
    REPO_ROOT_FOR_BOOTSTRAP = Path(__file__).resolve().parents[2]
    repo_root_str = str(REPO_ROOT_FOR_BOOTSTRAP)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)
    from crg_repo_bootstrap_loader import load_bootstrap_attrs

    ensure_repo_root, load_attr = load_bootstrap_attrs(
        anchor_file=__file__,
        depth=2,
        names=('ensure_repo_root', 'load_attr',),
    )

REPO_ROOT = ensure_repo_root()
evaluate_checkpoint_cl = load_attr(
    'continual_reasoning_gym.evaluation',
    'evaluate_checkpoint_cl',
)
write_checkpoint_eval_output = load_attr(
    'continual_reasoning_gym.evaluation',
    'write_checkpoint_eval_output',
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            'Evaluate checkpoint-based continual-learning metrics locally.'
        )
    )
    parser.add_argument('--method', required=True)
    parser.add_argument('--repo-root', type=Path, required=True)
    parser.add_argument('--exp-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument(
        '--eval-mode',
        choices=['closure', 'full_matrix'],
        default='closure',
    )
    parser.add_argument(
        '--selection',
        choices=['nearest', 'next', 'prev', 'exact'],
        default='nearest',
    )
    parser.add_argument('--val-size-per-task', type=int, default=8)
    parser.add_argument('--val-batch-size', type=int, default=None)
    parser.add_argument(
        '--baseline',
        '--with-baseline',
        dest='baseline',
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        '--metric',
        choices=['auto', 'acc', 'reward'],
        default='auto',
    )
    parser.add_argument('--steps', type=int, nargs='*', default=None)
    parser.add_argument('--tasks', type=str, nargs='*', default=None)
    parser.add_argument(
        '--single-task-exp',
        action='append',
        default=None,
        metavar='TASK=DIR',
    )
    parser.add_argument(
        '--rollout-gpu-memory-utilization',
        type=float,
        default=None,
    )
    parser.add_argument('--base-ability-input', type=Path, default=None)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    payload = evaluate_checkpoint_cl(
        method_id=args.method,
        repo_root=args.repo_root.resolve(),
        benchmark_root=REPO_ROOT,
        exp_dir=args.exp_dir.resolve(),
        eval_mode=args.eval_mode,
        selection=args.selection,
        val_size_per_task=args.val_size_per_task,
        val_batch_size=args.val_batch_size,
        baseline_enabled=(
            args.eval_mode == 'full_matrix'
            if args.baseline is None
            else bool(args.baseline)
        ),
        metric=args.metric,
        steps=args.steps,
        tasks=args.tasks,
        single_task_exp=args.single_task_exp,
        rollout_gpu_memory_utilization=args.rollout_gpu_memory_utilization,
        base_ability_input=(
            None
            if args.base_ability_input is None
            else args.base_ability_input.resolve()
        ),
    )
    write_checkpoint_eval_output(payload, output_path=args.out.resolve())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
