from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

try:
    from tools.bootstrap_repo import load_attr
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

audit_vlm_suite_live_prereqs = load_attr(
    'continual_reasoning_gym.integration.vlm_suite_live',
    'audit_vlm_suite_live_prereqs',
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            'Audit whether the local VisuLogic training code root, benchmark-owned '
            'VisuLogic train-data root, and optional VisuLogic-Eval sibling root '
            'satisfy the current VLM suite first-wave live prerequisites.'
        )
    )
    parser.add_argument('--vlm-root', type=Path, required=True)
    parser.add_argument(
        '--train-data-root',
        type=Path,
        default=None,
        help=(
            'optional benchmark-owned VisuLogic-Train data root; defaults to '
            'the workspace output external-data/VisuLogic-Train root'
        ),
    )
    parser.add_argument(
        '--eval-root',
        type=Path,
        default=None,
        help='optional explicit VisuLogic-Eval root; defaults to sibling ../VisuLogic-Eval',
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    result = audit_vlm_suite_live_prereqs(
        vlm_root=args.vlm_root.resolve(),
        train_data_root=args.train_data_root.resolve() if args.train_data_root else None,
        eval_root=args.eval_root.resolve() if args.eval_root else None,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
