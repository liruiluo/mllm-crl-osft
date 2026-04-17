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

audit_live_task_curves = load_attr(
    'continual_reasoning_gym.evaluation',
    'audit_live_task_curves',
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description='Audit task-level score curves from a live CRG run log.'
    )
    parser.add_argument('--log', type=Path, required=True)
    parser.add_argument(
        '--flat-range-threshold',
        type=float,
        default=0.03,
    )
    parser.add_argument(
        '--flat-delta-threshold',
        type=float,
        default=0.03,
    )
    parser.add_argument('--json', action='store_true')
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    text = args.log.read_text(errors='ignore')
    payload = audit_live_task_curves(
        text=text,
        flat_range_threshold=args.flat_range_threshold,
        flat_delta_threshold=args.flat_delta_threshold,
    )
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    print(f"latest_step={payload['latest_step']}")
    print(f"num_switches={payload['num_switches']}")
    near_flat_tasks = payload['near_flat_tasks']
    print(f'near_flat_tasks={near_flat_tasks}')
    for segment in payload['segments']:
        print(
            ' | '.join(
                [
                    str(segment['task_name']),
                    f"{segment['start_step']}->{segment['end_step']}",
                    f"assessment={segment['assessment']}",
                    f"first={segment['first_score']:.4f}",
                    f"last={segment['last_score']:.4f}",
                    f"max={segment['max_score']:.4f}",
                    f"delta={segment['score_delta']:.4f}",
                    f"val={segment['latest_val_acc']}",
                ]
            )
        )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
