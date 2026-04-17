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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            'Compute base-ability retention metrics from a JSON payload.'
        )
    )
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    payload = json.loads(args.input.read_text(encoding='utf-8'))
    current_scores = list(payload['scores'])
    stage0_scores = payload.get('stage0_scores')
    forgetting_value = payload.get('forgetting')
    summary = summarize_base_ability(
        current_scores,
        stage0_scores=None if stage0_scores is None else list(stage0_scores),
        forgetting_value=forgetting_value,
    ).as_dict()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
