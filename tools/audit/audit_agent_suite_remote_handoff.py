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

audit_agent_suite_remote_handoff = load_attr(
    'continual_reasoning_gym.integration.agent_suite_remote_handoff',
    'audit_agent_suite_remote_handoff',
)
DEFAULT_AGENT_ENV_ADDR_CANDIDATES = load_attr(
    'continual_reasoning_gym.integration.agent_suite_live',
    'DEFAULT_AGENT_ENV_ADDR_CANDIDATES',
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            'Build an executable remote-handoff payload for the Agent suite so '
            'the current local CRG/AgentGym-RL roots can be handed to a future '
            'remote run host without launching the lane yet.'
        )
    )
    parser.add_argument('--repo-root', type=Path, default=None)
    parser.add_argument('--agent-root', type=Path, default=None)
    parser.add_argument('--target-host', default='')
    parser.add_argument(
        '--remote-workspace-root',
        type=Path,
        default=None,
        help=(
            'optional remote workspace root override; when omitted, the audit '
            'uses the target-host-specific default root'
        ),
    )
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
        return ()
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
    payload = audit_agent_suite_remote_handoff(
        repo_root=args.repo_root.resolve() if args.repo_root else None,
        agent_root=args.agent_root.resolve() if args.agent_root else None,
        target_host=args.target_host or None,
        remote_workspace_root=args.remote_workspace_root,
        available_conda_envs=_read_conda_env_names(),
        candidate_env_addrs=(
            *DEFAULT_AGENT_ENV_ADDR_CANDIDATES,
            *tuple(args.candidate_env_addr),
        ),
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
