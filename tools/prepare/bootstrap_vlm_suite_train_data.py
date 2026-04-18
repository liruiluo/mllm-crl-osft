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

bootstrap_vlm_suite_train_data_root = load_attr(
    'continual_reasoning_gym.integration.vlm_suite_train_data',
    'bootstrap_vlm_suite_train_data_root',
)
sync_vlm_suite_train_data_links = load_attr(
    'continual_reasoning_gym.integration.vlm_suite_train_data',
    'sync_vlm_suite_train_data_links',
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            'Download the official VisuLogic training jsonl/images root and '
            'optionally link the required qwen/internvl jsonl plus images/ '
            'into VisuLogic-Train/examples/visulogic.'
        )
    )
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--vlm-root', type=Path, default=None)
    parser.add_argument(
        '--qwen-url',
        type=str,
        default='',
        help='optional override for visulogic_train_qwen.jsonl URL',
    )
    parser.add_argument(
        '--internvl-url',
        type=str,
        default='',
        help='optional override for visulogic_train_internvl.jsonl URL',
    )
    parser.add_argument(
        '--solution-url',
        type=str,
        default='',
        help='optional override for visulogic_train_solution.jsonl URL',
    )
    parser.add_argument(
        '--images-url',
        type=str,
        default='',
        help='optional override for training images.zip URL',
    )
    parser.add_argument(
        '--discard-archive',
        action='store_true',
        help='delete images.zip after extraction',
    )
    parser.add_argument(
        '--link-into-vlm-root',
        action='store_true',
        help='symlink qwen/internvl jsonl and images/ into examples/visulogic',
    )
    parser.add_argument(
        '--force-links',
        action='store_true',
        help='replace conflicting existing files/symlinks when linking',
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    url_map = {}
    if args.qwen_url:
        url_map['visulogic_train_qwen.jsonl'] = args.qwen_url
    if args.internvl_url:
        url_map['visulogic_train_internvl.jsonl'] = args.internvl_url
    if args.solution_url:
        url_map['visulogic_train_solution.jsonl'] = args.solution_url
    if args.images_url:
        url_map['images.zip'] = args.images_url
    result = {
        'bootstrap': bootstrap_vlm_suite_train_data_root(
            data_root=args.data_root.resolve(),
            url_map=url_map or None,
            keep_archive=not args.discard_archive,
        )
    }
    if args.link_into_vlm_root:
        if args.vlm_root is None:
            parser.error('--link-into-vlm-root requires --vlm-root')
        result['links'] = sync_vlm_suite_train_data_links(
            vlm_root=args.vlm_root.resolve(),
            data_root=args.data_root.resolve(),
            force=args.force_links,
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
