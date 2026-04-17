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

build_external_base_ability_payload = load_attr(
    'continual_reasoning_gym.base_ability',
    'build_external_base_ability_payload',
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            'Build unified external base-ability payload from '
            'per-checkpoint suite scores.'
        )
    )
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--final-checkpoint-label', type=str, default=None)
    parser.add_argument('--baseline-label', type=str, default='baseline')
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    payload = json.loads(args.input.read_text(encoding='utf-8'))
    normalized = build_external_base_ability_payload(
        source_family=str(payload.get('source_family', 'external_generic')),
        probe_set=str(payload.get('probe_set', 'custom')),
        suite_ids=list(payload['suite_ids']),
        checkpoint_scores=payload['checkpoint_scores'],
        final_checkpoint_label=args.final_checkpoint_label,
        baseline_label=args.baseline_label,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(normalized, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps(normalized, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
