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

run_agent_suite_external_eval_lane = load_attr(
    'continual_reasoning_gym.integration.agent_suite_lane',
    'run_agent_suite_external_eval_lane',
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            'Run the full first-wave AgentGym-RL external eval lane from a '
            'prepared agent-suite lane manifest, then optionally materialize '
            'stage payloads and the family result.'
        )
    )
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument(
        '--skip-materialize',
        action='store_true',
        help='run all external eval stages but do not materialize stage/family outputs',
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    manifest = json.loads(args.manifest.resolve().read_text(encoding='utf-8'))
    result = run_agent_suite_external_eval_lane(
        manifest,
        materialize_after=not args.skip_materialize,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
