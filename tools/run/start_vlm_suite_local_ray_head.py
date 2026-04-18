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

start_vlm_suite_local_ray_head = load_attr(
    'continual_reasoning_gym.integration.vlm_suite_live',
    'start_vlm_suite_local_ray_head',
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            'Start the local Ray head expected by VisuLogic-Train on '
            '127.0.0.1:6379 / dashboard 8265. Use --dry-run to only print '
            'the canonical command.'
        )
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='print the canonical ray start command without executing it',
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    result = start_vlm_suite_local_ray_head(dry_run=args.dry_run)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result['status'] != 'failed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
