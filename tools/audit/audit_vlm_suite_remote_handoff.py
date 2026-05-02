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

audit_vlm_suite_remote_handoff = load_attr(
    'continual_reasoning_gym.integration.vlm_suite_remote_handoff',
    'audit_vlm_suite_remote_handoff',
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            'Build an executable remote-handoff payload for the VLM suite so '
            'the current local CRG/VisuLogic roots and benchmark-owned data roots '
            'can be handed to the canonical remote host without launching the lane yet.'
        )
    )
    parser.add_argument('--repo-root', type=Path, default=None)
    parser.add_argument('--vlm-root', type=Path, default=None)
    parser.add_argument('--eval-root', type=Path, default=None)
    parser.add_argument('--benchmark-data-root', type=Path, default=None)
    parser.add_argument('--train-data-root', type=Path, default=None)
    parser.add_argument('--target-host', default='8gpu')
    parser.add_argument(
        '--remote-workspace-root',
        type=Path,
        default=None,
        help=(
            'optional remote workspace root override; when omitted, the audit '
            'uses the target-host-specific default root'
        ),
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    payload = audit_vlm_suite_remote_handoff(
        repo_root=args.repo_root.resolve() if args.repo_root else None,
        vlm_root=args.vlm_root.resolve() if args.vlm_root else None,
        eval_root=args.eval_root.resolve() if args.eval_root else None,
        benchmark_data_root=(
            args.benchmark_data_root.resolve()
            if args.benchmark_data_root
            else None
        ),
        train_data_root=(
            args.train_data_root.resolve()
            if args.train_data_root
            else None
        ),
        target_host=args.target_host,
        remote_workspace_root=args.remote_workspace_root,
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
