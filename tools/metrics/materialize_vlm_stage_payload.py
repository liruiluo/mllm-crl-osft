from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

try:
    from tools.bootstrap_repo import ensure_repo_root, load_attr
except ModuleNotFoundError:  # pragma: no cover
    REPO_ROOT_FOR_BOOTSTRAP = Path(__file__).resolve().parents[2]
    repo_root_str = str(REPO_ROOT_FOR_BOOTSTRAP)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)
    from crg_repo_bootstrap_loader import load_bootstrap_attrs

    ensure_repo_root, load_attr = load_bootstrap_attrs(
        anchor_file=__file__,
        depth=2,
        names=('ensure_repo_root', 'load_attr'),
    )

REPO_ROOT = ensure_repo_root()
build_vlm_stage_end_eval_payload_from_eval_artifacts = load_attr(
    'continual_reasoning_gym.integration',
    'build_vlm_stage_end_eval_payload_from_eval_artifacts',
)


def parse_seen_task_scores(items: list[str]) -> dict[str, float]:
    scores: dict[str, float] = {}
    for item in items:
        if '=' not in item:
            raise ValueError(f'invalid --seen-task-score: {item!r}')
        task_name, score_str = item.split('=', 1)
        scores[task_name] = float(score_str)
    return scores


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            'Materialize a VLM-suite stage payload from a VisuLogic-Eval '
            'output jsonl artifact.'
        )
    )
    parser.add_argument('--stage-id', required=True)
    parser.add_argument('--eval-output', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seen-task-score', action='append', default=[])
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    payload = build_vlm_stage_end_eval_payload_from_eval_artifacts(
        stage_id=args.stage_id,
        eval_output_path=args.eval_output.resolve(),
        seen_task_scores=parse_seen_task_scores(args.seen_task_score),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
