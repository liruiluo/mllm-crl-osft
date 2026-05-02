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

prepare_visulogic_verl_dataset = load_attr(
    'continual_reasoning_gym.integration.vlm_verl_dataset',
    'prepare_visulogic_verl_dataset',
)
run_visulogic_verl_dataset_self_test = load_attr(
    'continual_reasoning_gym.integration.vlm_verl_dataset',
    'run_visulogic_verl_dataset_self_test',
)
run_visulogic_verl_reward_self_test = load_attr(
    'continual_reasoning_gym.integration.vlm_verl_reward',
    'run_visulogic_verl_reward_self_test',
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            'Convert VisuLogic train JSONL/images into VERL VLM parquet '
            'schema for the canonical VLM vanilla-multitask runner.'
        )
    )
    parser.add_argument('--input-jsonl', type=Path, default=None)
    parser.add_argument('--image-root', type=Path, default=None)
    parser.add_argument('--out-dir', type=Path, default=None)
    parser.add_argument(
        '--image-uri-root',
        type=str,
        default=None,
        help=(
            'URI root used inside parquet, e.g. '
            'file:///workspace/external-data/VisuLogic-Train/images'
        ),
    )
    parser.add_argument('--val-ratio', type=float, default=0.02)
    parser.add_argument('--val-size', type=int, default=None)
    parser.add_argument('--seed', type=int, default=20260430)
    parser.add_argument('--max-rows', type=int, default=None)
    parser.add_argument(
        '--include-tag',
        action='append',
        default=[],
        help='keep only records with this VisuLogic tag/category; repeatable',
    )
    parser.add_argument(
        '--exclude-tag',
        action='append',
        default=[],
        help='drop records with this VisuLogic tag/category; repeatable',
    )
    parser.add_argument(
        '--taxonomy',
        type=str,
        default='VLM vanilla-multitask',
        help='taxonomy label written into manifest.json',
    )
    parser.add_argument(
        '--allow-missing-images',
        action='store_true',
        help='skip local image existence checks, useful for dry remote manifests',
    )
    parser.add_argument(
        '--self-test',
        action='store_true',
        help='run converter and reward self-tests without reading input files',
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.self_test:
        result = {
            'dataset': run_visulogic_verl_dataset_self_test(),
            'reward': run_visulogic_verl_reward_self_test(),
        }
        result['passed'] = bool(
            result['dataset']['passed'] and result['reward']['passed']
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result['passed'] else 1

    for name in ('input_jsonl', 'image_root', 'out_dir'):
        if getattr(args, name) is None:
            parser.error(f'--{name.replace("_", "-")} is required')

    result = prepare_visulogic_verl_dataset(
        input_jsonl=args.input_jsonl.resolve(),
        image_root=args.image_root.resolve(),
        out_dir=args.out_dir.resolve(),
        image_uri_root=args.image_uri_root,
        val_ratio=args.val_ratio,
        val_size=args.val_size,
        seed=args.seed,
        strict_images=not args.allow_missing_images,
        max_rows=args.max_rows,
        include_tags=args.include_tag,
        exclude_tags=args.exclude_tag,
        taxonomy=args.taxonomy,
    )
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
