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

build_agent_suite_lane_manifest = load_attr(
    'continual_reasoning_gym.integration.agent_suite_lane',
    'build_agent_suite_lane_manifest',
)
write_agent_suite_lane_manifest = load_attr(
    'continual_reasoning_gym.integration.agent_suite_lane',
    'write_agent_suite_lane_manifest',
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            'Prepare the benchmark-owned lane manifest for the first-wave '
            'agent suite stages backed by AgentGym-RL.'
        )
    )
    parser.add_argument('--agent-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--manifest-out', type=Path, required=True)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    manifest = build_agent_suite_lane_manifest(
        agent_root=args.agent_root,
        output_root=args.output_root,
    )
    write_agent_suite_lane_manifest(manifest, args.manifest_out.resolve())
    print(json.dumps(manifest, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
