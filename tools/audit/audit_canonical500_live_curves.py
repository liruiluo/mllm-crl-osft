from __future__ import annotations

import sys
import argparse
import json
from pathlib import Path

try:
    from tools.bootstrap_repo import (
        load_attr,
    )
except ModuleNotFoundError:  # pragma: no cover
    REPO_ROOT_FOR_BOOTSTRAP = Path(__file__).resolve().parents[2]
    repo_root_str = str(REPO_ROOT_FOR_BOOTSTRAP)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)
    from crg_repo_bootstrap_loader import load_bootstrap_attr

    load_attr = load_bootstrap_attr(
        anchor_file=__file__,
        depth=2,
        name='load_attr',
    )

DEFAULT_METHODS = (
    'vanilla',
    'osft',
    'splitlora',
    'ewc',
    'fire',
    'redo',
    'muon',
    'prompt_replay',
)


def candidate_log_paths(run_root: Path) -> tuple[Path, ...]:
    return (
        run_root / 'logs' / 'run.log',
        run_root / 'logs' / 'train.log',
        run_root / 'hydra' / 'train.log',
    )


def resolve_log_path(run_root: Path) -> Path:
    for path in candidate_log_paths(run_root):
        if path.is_file():
            return path
    raise ValueError(f'{run_root}: missing run.log/train.log')


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Audit live canonical500 task curves from per-run run.log files '
            'and flag task segments that look suspiciously flat.'
        )
    )
    parser.add_argument(
        '--base-root',
        type=Path,
        required=True,
        help='Base directory containing per-method run roots.',
    )
    parser.add_argument(
        '--label',
        help=(
            'Experiment suffix used to derive run-root names. Defaults to the '
            'base-root directory name.'
        ),
    )
    parser.add_argument(
        '--method',
        dest='methods',
        action='append',
        choices=DEFAULT_METHODS,
        help='Restrict the audit to one or more methods. Defaults to auto.',
    )
    parser.add_argument(
        '--flat-range-threshold',
        type=float,
        default=0.03,
        help='Maximum score range to still treat a segment as near-flat.',
    )
    parser.add_argument(
        '--flat-delta-threshold',
        type=float,
        default=0.03,
        help='Maximum start-to-end delta to still treat as near-flat.',
    )
    parser.add_argument(
        '--fail-on-near-flat-completed',
        action='store_true',
        help='Return non-zero when any completed task segment is near-flat.',
    )
    parser.add_argument(
        '--fail-on-near-flat-active',
        action='store_true',
        help='Return non-zero when the currently active task is near-flat.',
    )
    parser.add_argument(
        '--json',
        action='store_true',
        help='Emit machine-readable JSON instead of text.',
    )
    return parser.parse_args(argv)


def detect_available_methods(
    *,
    base_root: Path,
    label: str,
) -> tuple[str, ...]:
    methods: list[str] = []
    for method_id in DEFAULT_METHODS:
        run_root = base_root / method_id / f'{method_id}_{label}'
        if any(path.is_file() for path in candidate_log_paths(run_root)):
            methods.append(method_id)
    if methods:
        return tuple(methods)
    raise ValueError(
        f'{base_root}: no canonical500 live logs found for label '
        f'{label!r}'
    )


def summarize_method_audit(
    *,
    method_id: str,
    run_root: Path,
    flat_range_threshold: float,
    flat_delta_threshold: float,
) -> dict[str, object]:
    audit_live_task_curves = load_attr(
        'continual_reasoning_gym.evaluation',
        'audit_live_task_curves',
    )
    log_path = resolve_log_path(run_root)
    text = log_path.read_text(encoding='utf-8')
    audit = audit_live_task_curves(
        text=text,
        flat_range_threshold=flat_range_threshold,
        flat_delta_threshold=flat_delta_threshold,
    )
    segments = list(audit['segments'])
    active_segment = segments[-1] if segments else None
    completed_segments = segments[:-1] if len(segments) > 1 else []
    near_flat_completed = [
        segment['task_name']
        for segment in completed_segments
        if segment['assessment'] == 'near_flat'
    ]
    return {
        'method_id': method_id,
        'run_root': str(run_root),
        'log_path': str(log_path),
        'latest_step': audit['latest_step'],
        'num_switches': audit['num_switches'],
        'near_flat_tasks': audit['near_flat_tasks'],
        'near_flat_completed_tasks': near_flat_completed,
        'active_segment': active_segment,
        'segments': segments,
    }


def build_live_curve_matrix_audit(
    *,
    base_root: Path,
    label: str,
    methods: tuple[str, ...],
    flat_range_threshold: float,
    flat_delta_threshold: float,
) -> dict[str, object]:
    method_summaries = []
    near_flat_active_methods = []
    near_flat_completed_methods = []
    for method_id in methods:
        run_root = base_root / method_id / f'{method_id}_{label}'
        summary = summarize_method_audit(
            method_id=method_id,
            run_root=run_root,
            flat_range_threshold=flat_range_threshold,
            flat_delta_threshold=flat_delta_threshold,
        )
        method_summaries.append(summary)
        active_segment = summary['active_segment']
        if (
            isinstance(active_segment, dict)
            and active_segment.get('assessment') == 'near_flat'
        ):
            near_flat_active_methods.append(method_id)
        if summary['near_flat_completed_tasks']:
            near_flat_completed_methods.append(method_id)
    return {
        'base_root': str(base_root),
        'label': label,
        'methods': method_summaries,
        'near_flat_active_methods': near_flat_active_methods,
        'near_flat_completed_methods': near_flat_completed_methods,
    }


def format_method_summary(method_summary: dict[str, object]) -> str:
    active_segment = method_summary['active_segment']
    if isinstance(active_segment, dict):
        active_summary = (
            f"{active_segment['task_name']} "
            f"{active_segment['start_step']}->{active_segment['end_step']} "
            f"{active_segment['assessment']} "
            f"delta={active_segment['score_delta']:.4f}"
        )
    else:
        active_summary = 'none'
    completed = method_summary['near_flat_completed_tasks']
    return (
        f"{method_summary['method_id']}: latest_step="
        f"{method_summary['latest_step']} switches="
        f"{method_summary['num_switches']} "
        f"active={active_summary} "
        f"near_flat_completed={completed}"
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    label = args.label or args.base_root.name
    if args.methods:
        methods = tuple(args.methods)
    else:
        methods = detect_available_methods(
            base_root=args.base_root,
            label=label,
        )
    audit = build_live_curve_matrix_audit(
        base_root=args.base_root,
        label=label,
        methods=methods,
        flat_range_threshold=args.flat_range_threshold,
        flat_delta_threshold=args.flat_delta_threshold,
    )
    if args.json:
        print(json.dumps(audit, ensure_ascii=False, indent=2))
    else:
        print(
            f"base_root={audit['base_root']} label={audit['label']} "
            f"near_flat_active_methods={audit['near_flat_active_methods']} "
            f"near_flat_completed_methods={audit['near_flat_completed_methods']}"
        )
        for summary in audit['methods']:
            print(format_method_summary(summary))
    if (
        args.fail_on_near_flat_completed
        and audit['near_flat_completed_methods']
    ):
        return 1
    if args.fail_on_near_flat_active and audit['near_flat_active_methods']:
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
