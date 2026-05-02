from __future__ import annotations

import argparse
import json
import shutil
import subprocess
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

audit_agent_suite_live_prereqs = load_attr(
    'continual_reasoning_gym.integration.agent_suite_live',
    'audit_agent_suite_live_prereqs',
)
DEFAULT_AGENT_ENV_ADDR_CANDIDATES = load_attr(
    'continual_reasoning_gym.integration.agent_suite_live',
    'DEFAULT_AGENT_ENV_ADDR_CANDIDATES',
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            'Audit whether the selected first-wave AgentGym-RL tasks are '
            'actually runnable as a live lane on this host by checking '
            'scripts, datasets, model/checkpoint paths, conda env, and env server reachability.'
        )
    )
    parser.add_argument('--agent-root', type=Path, required=True)
    parser.add_argument(
        '--candidate-env-addr',
        action='append',
        default=[],
        help='extra http://host:port candidate to probe in addition to the defaults',
    )
    return parser


def _read_conda_env_names() -> tuple[str, ...]:
    if shutil.which('conda') is None:
        return ()
    result = subprocess.run(
        ['conda', 'env', 'list'],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f'failed to list conda envs: {result.stderr}')
    env_names: list[str] = []
    for raw_line in result.stdout.splitlines():
        line = raw_line.strip()
        if not line or line.startswith('#'):
            continue
        env_names.append(line.split()[0])
    return tuple(env_names)


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    candidate_addrs = (
        *DEFAULT_AGENT_ENV_ADDR_CANDIDATES,
        *tuple(args.candidate_env_addr),
    )
    result = audit_agent_suite_live_prereqs(
        agent_root=args.agent_root.resolve(),
        available_conda_envs=_read_conda_env_names(),
        candidate_env_addrs=tuple(dict.fromkeys(candidate_addrs)),
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
