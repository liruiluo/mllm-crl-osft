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

prepare_vlm_suite_stage_inputs = load_attr(
    'continual_reasoning_gym.integration.vlm_suite_lane',
    'prepare_vlm_suite_stage_inputs',
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            'Prepare benchmark-owned staged data.jsonl inputs for the '
            'selected VLM suite first-wave domains from an official '
            'VisuLogic benchmark data root.'
        )
    )
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--source-data', type=Path, required=True)
    parser.add_argument(
        '--source-images-dir',
        type=Path,
        default=None,
        help='optional explicit images dir; defaults to <source-data parent>/images',
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    result = prepare_vlm_suite_stage_inputs(
        manifest,
        source_data_path=args.source_data.resolve(),
        source_images_dir=(
            args.source_images_dir.resolve()
            if args.source_images_dir is not None
            else None
        ),
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
