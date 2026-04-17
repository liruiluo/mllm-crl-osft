from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from continual_reasoning_gym.integration.upstream_guard import (  # noqa: E402
    check_subtree_matches_upstream,
)


def default_upstream_repo() -> Path:
    return (REPO_ROOT.parent / 'mllm-crl').resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--upstream-repo',
        type=Path,
        default=default_upstream_repo(),
    )
    parser.add_argument(
        '--upstream-ref',
        type=str,
        default='origin/master',
    )
    parser.add_argument(
        '--subtree',
        type=str,
        default='mllm_crl',
    )
    parser.add_argument(
        '--local-subtree-root',
        type=Path,
        default=REPO_ROOT / 'mllm_crl',
    )
    parser.add_argument(
        '--json',
        action='store_true',
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = check_subtree_matches_upstream(
        local_subtree_root=args.local_subtree_root.resolve(),
        upstream_repo=args.upstream_repo.resolve(),
        upstream_ref=args.upstream_ref,
        subtree=args.subtree,
    )
    payload = {
        'is_clean': summary.is_clean,
        'upstream_repo': str(args.upstream_repo.resolve()),
        'upstream_ref': args.upstream_ref,
        'subtree': args.subtree,
        'local_subtree_root': str(args.local_subtree_root.resolve()),
        'differing': list(summary.differing),
        'missing_local': list(summary.missing_local),
        'local_only': list(summary.local_only),
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    elif summary.is_clean:
        print(
            'OK: local subtree matches upstream '
            f'({payload["subtree"]} @ {payload["upstream_ref"]})'
        )
    else:
        print(
            'MISMATCH: local subtree diverges from upstream '
            f'({payload["subtree"]} @ {payload["upstream_ref"]})'
        )
        for line in summary.lines():
            print(line)
    return 0 if summary.is_clean else 1


if __name__ == '__main__':
    raise SystemExit(main())
