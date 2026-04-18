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
write_agent_family_result_outputs = load_attr(
    'continual_reasoning_gym.integration',
    'write_agent_family_result_outputs',
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description='Materialize agent-suite family result payload from stage payload JSON files.'
    )
    parser.add_argument('--stage-payload', action='append', required=True, type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--summary-out', type=Path, required=True)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    stage_payloads = [
        json.loads(path.resolve().read_text(encoding='utf-8'))
        for path in args.stage_payload
    ]
    write_agent_family_result_outputs(
        stage_payloads,
        normalized_output_path=args.out.resolve(),
        summary_output_path=args.summary_out.resolve(),
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
