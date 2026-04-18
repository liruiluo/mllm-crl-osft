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

audit_vlm_suite_benchmark_data_root = load_attr(
    'continual_reasoning_gym.integration.vlm_suite_data',
    'audit_vlm_suite_benchmark_data_root',
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            'Audit whether a local VisuLogic benchmark data root already has '
            'the official data.jsonl and extracted images/ needed to prepare '
            'benchmark-owned staged VLM lane inputs.'
        )
    )
    parser.add_argument('--data-root', type=Path, required=True)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    result = audit_vlm_suite_benchmark_data_root(
        data_root=args.data_root.resolve(),
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
