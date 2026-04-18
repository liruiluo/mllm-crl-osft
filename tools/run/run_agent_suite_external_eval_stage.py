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

run_agent_suite_external_eval_stage = load_attr(
    'continual_reasoning_gym.integration.agent_suite_lane',
    'run_agent_suite_external_eval_stage',
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            'Run one external AgentGym-RL eval stage from a prepared '
            'agent-suite lane manifest and sync staged artifacts back into '
            'the canonical lane root.'
        )
    )
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--stage-id', required=True)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    manifest = json.loads(args.manifest.resolve().read_text(encoding='utf-8'))
    result = run_agent_suite_external_eval_stage(
        manifest,
        stage_id=args.stage_id,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
