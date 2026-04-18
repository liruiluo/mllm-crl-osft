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

run_vlm_suite_external_eval_stage = load_attr(
    'continual_reasoning_gym.integration.vlm_suite_lane',
    'run_vlm_suite_external_eval_stage',
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            'Run one external VisuLogic eval stage from a prepared VLM-suite '
            'lane manifest, writing canonical generation.log and eval_output.jsonl '
            'into the lane root.'
        )
    )
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--stage-id', required=True)
    parser.add_argument('--model-path', required=True)
    parser.add_argument('--api-key', default='')
    parser.add_argument('--judge-api-key', default='')
    parser.add_argument('--base-url', default='')
    parser.add_argument('--judge-base-url', default='')
    parser.add_argument('--user-prompt', default='')
    parser.add_argument('--judge-model-name', default='')
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    manifest = json.loads(args.manifest.resolve().read_text(encoding='utf-8'))
    result = run_vlm_suite_external_eval_stage(
        manifest,
        stage_id=args.stage_id,
        model_path=args.model_path,
        api_key=args.api_key,
        judge_api_key=args.judge_api_key,
        base_url=args.base_url,
        judge_base_url=args.judge_base_url,
        user_prompt=args.user_prompt,
        judge_model_name=args.judge_model_name,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
