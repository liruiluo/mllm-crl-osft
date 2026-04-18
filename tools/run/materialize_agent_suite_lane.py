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

materialize_agent_suite_lane = load_attr(
    'continual_reasoning_gym.integration.agent_suite_lane',
    'materialize_agent_suite_lane',
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            'Materialize all first-wave agent suite stage payloads plus the '
            'family result from a prepared lane manifest.'
        )
    )
    parser.add_argument('--manifest', type=Path, required=True)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    manifest = json.loads(args.manifest.resolve().read_text(encoding='utf-8'))
    result = materialize_agent_suite_lane(manifest)
    print(
        json.dumps(
            result['family_result']['summary'],
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
