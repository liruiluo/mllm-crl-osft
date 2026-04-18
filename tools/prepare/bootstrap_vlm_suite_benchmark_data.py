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

bootstrap_vlm_suite_benchmark_data_root = load_attr(
    'continual_reasoning_gym.integration.vlm_suite_data',
    'bootstrap_vlm_suite_benchmark_data_root',
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            'Download and unpack the official VisuLogic benchmark data root '
            'so benchmark-owned VLM lane stage inputs can be prepared locally.'
        )
    )
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument(
        '--data-url',
        type=str,
        default='',
        help='optional override for testing/mirroring the data.jsonl URL',
    )
    parser.add_argument(
        '--images-url',
        type=str,
        default='',
        help='optional override for testing/mirroring the images.zip URL',
    )
    parser.add_argument(
        '--discard-archive',
        action='store_true',
        help='delete images.zip after extraction',
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    url_map = {}
    if args.data_url:
        url_map['data.jsonl'] = args.data_url
    if args.images_url:
        url_map['images.zip'] = args.images_url
    result = bootstrap_vlm_suite_benchmark_data_root(
        data_root=args.data_root.resolve(),
        url_map=url_map or None,
        keep_archive=not args.discard_archive,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
