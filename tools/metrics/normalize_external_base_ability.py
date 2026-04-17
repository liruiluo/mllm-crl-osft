from __future__ import annotations

import sys
import argparse
import json
from pathlib import Path

try:
    from tools.bootstrap_repo import (
        load_attr,
    )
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

summarize_base_ability = load_attr(
    'continual_reasoning_gym.base_ability',
    'summarize_base_ability',
)
ordered_score_vector = load_attr(
    'continual_reasoning_gym.base_ability',
    'ordered_score_vector',
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            'Normalize external base-ability suite scores into CRG '
            'payload format.'
        )
    )
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--suites', nargs='*', default=None)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    payload = json.loads(args.input.read_text(encoding='utf-8'))
    current_score_map = payload.get('current_scores', payload.get('scores'))
    if not isinstance(current_score_map, dict):
        raise ValueError(
            'input payload must contain a score map under current_scores '
            'or scores'
        )
    source_family = str(payload.get('source_family', 'external_generic'))
    probe_set = str(payload.get('probe_set', 'custom'))

    suite_ids, current_scores = ordered_score_vector(
        current_score_map,
        suite_ids=args.suites,
    )

    stage0_score_map = payload.get('stage0_scores')
    stage0_scores = None
    if stage0_score_map is not None:
        if not isinstance(stage0_score_map, dict):
            raise ValueError('stage0_scores must be a score map when provided')
        _, stage0_scores = ordered_score_vector(
            stage0_score_map,
            suite_ids=suite_ids,
        )

    forgetting_value = payload.get('forgetting')
    summary = summarize_base_ability(
        current_scores,
        stage0_scores=stage0_scores,
        forgetting_value=forgetting_value,
    ).as_dict()
    normalized = {
        'source_family': source_family,
        'probe_set': probe_set,
        'suite_ids': suite_ids,
        'task_names': suite_ids,
        'scores': current_scores,
        'stage0_scores': stage0_scores,
        'forgetting': forgetting_value,
        'summary': summary,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(normalized, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )
    print(json.dumps(normalized, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
