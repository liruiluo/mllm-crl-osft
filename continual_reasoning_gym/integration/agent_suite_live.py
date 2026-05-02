from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import socket
from typing import Callable, Iterable

from continual_reasoning_gym.core.suites import resolve_suite_task_groups

ASSIGNMENT_PATTERN = re.compile(r'^(?P<name>[A-Za-z_][A-Za-z0-9_]*)=(?P<value>.*)$')
HYDRA_OVERRIDE_PATTERN = re.compile(
    r'^(?P<key>[A-Za-z0-9_\.]+)=(?P<value>.+?)\\?$'
)
VARIABLE_PATTERN = re.compile(r'\$\{(?P<name>[A-Za-z_][A-Za-z0-9_]*)\}')

TASK_ENV_ADDR_CANDIDATES = {
    'webarena': (
        'http://127.0.0.1:5000',
        'http://127.0.0.1:8000',
        'http://127.0.0.1:36004',
    ),
    'searchqa': (
        'http://127.0.0.1:5000',
        'http://127.0.0.1:36001',
        'http://127.0.0.1:36005',
    ),
    'sciworld': (
        'http://127.0.0.1:5000',
        'http://127.0.0.1:36001',
        'http://127.0.0.1:36003',
    ),
}

DEFAULT_AGENT_ENV_ADDR_CANDIDATES = tuple(
    dict.fromkeys(
        addr
        for addresses in TASK_ENV_ADDR_CANDIDATES.values()
        for addr in addresses
    )
)


@dataclass(frozen=True)
class AgentSuiteStageLiveContract:
    stage_id: str
    task_name: str
    train_script_path: Path
    eval_script_path: Path
    train_conda_env: str | None
    eval_conda_env: str | None
    train_env_addr: str | None
    eval_env_addr: str | None
    train_data_path: Path | None
    eval_data_path: Path | None
    train_model_path: Path | None
    eval_checkpoint_path: Path | None
    eval_model_path: Path | None


def build_agent_suite_live_contract(
    *,
    agent_root: Path,
) -> tuple[AgentSuiteStageLiveContract, ...]:
    agent_root = agent_root.resolve()
    contracts: list[AgentSuiteStageLiveContract] = []
    for group in resolve_suite_task_groups('agent', selected_only=True):
        if len(group.external_task_names) != 1:
            raise ValueError(
                'agent suite first-wave live contract expects exactly one '
                f'external task name, got {group.external_task_names!r}'
            )
        task_name = group.external_task_names[0]
        train_script_path = (
            agent_root / 'examples' / 'train' / 'AgentGym-RL' / f'{task_name}_train.sh'
        )
        eval_script_path = agent_root / 'examples' / 'eval' / f'{task_name}_eval.sh'
        train_contract = parse_agent_shell_contract(
            script_path=train_script_path,
            agent_root=agent_root,
            mode='train',
        )
        eval_contract = parse_agent_shell_contract(
            script_path=eval_script_path,
            agent_root=agent_root,
            mode='eval',
        )
        contracts.append(
            AgentSuiteStageLiveContract(
                stage_id=group.group_id,
                task_name=task_name,
                train_script_path=train_script_path,
                eval_script_path=eval_script_path,
                train_conda_env=train_contract['conda_env'],
                eval_conda_env=eval_contract['conda_env'],
                train_env_addr=train_contract['env_addr'],
                eval_env_addr=eval_contract['env_addr'],
                train_data_path=train_contract['data_path'],
                eval_data_path=eval_contract['data_path'],
                train_model_path=train_contract['model_path'],
                eval_checkpoint_path=eval_contract['checkpoint_path'],
                eval_model_path=eval_contract['model_path'],
            )
        )
    return tuple(contracts)


def parse_agent_shell_contract(
    *,
    script_path: Path,
    agent_root: Path,
    mode: str,
) -> dict[str, Path | str | None]:
    if mode not in {'train', 'eval'}:
        raise ValueError(f'unsupported mode: {mode!r}')
    if not script_path.is_file():
        raise FileNotFoundError(f'missing script: {script_path}')
    assignments: dict[str, str] = {}
    hydra_values: dict[str, str] = {}
    conda_env: str | None = None
    for raw_line in script_path.read_text(encoding='utf-8').splitlines():
        line = raw_line.strip()
        if not line or line.startswith('#'):
            continue
        if line.startswith('conda activate '):
            conda_env = line.removeprefix('conda activate ').strip()
            continue
        assignment_match = ASSIGNMENT_PATTERN.match(line)
        if assignment_match and ' ' not in assignment_match.group('name'):
            value = assignment_match.group('value').strip()
            if value.startswith('"') and value.endswith('"'):
                value = value[1:-1]
            assignments[assignment_match.group('name')] = _expand_shell_value(
                value,
                assignments,
            )
            continue
        hydra_match = HYDRA_OVERRIDE_PATTERN.match(line)
        if hydra_match is not None:
            hydra_values[hydra_match.group('key')] = _expand_shell_value(
                hydra_match.group('value').strip().strip('"'),
                assignments,
            )

    if mode == 'train':
        data_path = hydra_values.get('data.train_file')
        model_path = hydra_values.get('actor_rollout_ref.model.path')
        checkpoint_path = None
    else:
        data_path = hydra_values.get('data.path')
        model_path = hydra_values.get('model.path')
        checkpoint_path = assignments.get('ckpt_path')

    env_addr = hydra_values.get('agentgym.env_addr') or hydra_values.get(
        'actor_rollout_ref.agentgym.env_addr'
    )
    return {
        'conda_env': conda_env,
        'env_addr': env_addr,
        'data_path': _resolve_agent_relative_path(agent_root, data_path, mode=mode),
        'model_path': _resolve_agent_relative_path(
            agent_root,
            model_path,
            mode='eval_script_runtime' if mode == 'eval' else mode,
        ),
        'checkpoint_path': _resolve_agent_relative_path(
            agent_root,
            checkpoint_path,
            mode='eval_script_runtime',
        ),
    }


def audit_agent_suite_live_prereqs(
    *,
    agent_root: Path,
    available_conda_envs: Iterable[str] | None = None,
    candidate_env_addrs: tuple[str, ...] = DEFAULT_AGENT_ENV_ADDR_CANDIDATES,
    addr_probe: Callable[[str], bool] | None = None,
) -> dict[str, object]:
    contracts = build_agent_suite_live_contract(agent_root=agent_root)
    available_envs = set(available_conda_envs or ())
    probe = addr_probe or _default_addr_probe
    candidate_addr_status = {
        addr: probe(addr)
        for addr in candidate_env_addrs
    }
    stage_reports: list[dict[str, object]] = []
    blockers: list[str] = []
    for contract in contracts:
        train_script_exists = contract.train_script_path.is_file()
        eval_script_exists = contract.eval_script_path.is_file()
        train_data_exists = contract.train_data_path is not None and contract.train_data_path.exists()
        eval_data_exists = contract.eval_data_path is not None and contract.eval_data_path.exists()
        train_model_exists = contract.train_model_path is not None and contract.train_model_path.exists()
        eval_checkpoint_exists = contract.eval_checkpoint_path is not None and contract.eval_checkpoint_path.exists()
        eval_model_exists = contract.eval_model_path is not None and contract.eval_model_path.exists()
        train_conda_ready = contract.train_conda_env in available_envs if contract.train_conda_env else False
        eval_conda_ready = contract.eval_conda_env in available_envs if contract.eval_conda_env else False
        train_env_reachable = probe(contract.train_env_addr) if contract.train_env_addr else False
        eval_env_reachable = probe(contract.eval_env_addr) if contract.eval_env_addr else False
        documented_candidate_env_addrs = TASK_ENV_ADDR_CANDIDATES.get(
            contract.task_name,
            (),
        )
        documented_candidate_env_status = {
            addr: probe(addr)
            for addr in documented_candidate_env_addrs
        }
        train_env_contract_matches_documented = (
            contract.train_env_addr in documented_candidate_env_addrs
            if contract.train_env_addr
            else False
        )
        eval_env_contract_matches_documented = (
            contract.eval_env_addr in documented_candidate_env_addrs
            if contract.eval_env_addr
            else False
        )
        stage_ready = all(
            (
                train_script_exists,
                eval_script_exists,
                train_data_exists,
                eval_data_exists,
                train_model_exists,
                eval_checkpoint_exists,
                eval_model_exists,
                train_conda_ready,
                eval_conda_ready,
                train_env_reachable,
                eval_env_reachable,
                train_env_contract_matches_documented,
                eval_env_contract_matches_documented,
            )
        )
        if not stage_ready:
            if not train_data_exists:
                blockers.append(f'{contract.stage_id}:missing_train_data')
            if not eval_data_exists:
                blockers.append(f'{contract.stage_id}:missing_eval_data')
            if not train_model_exists:
                blockers.append(f'{contract.stage_id}:missing_train_model')
            if not eval_checkpoint_exists:
                blockers.append(f'{contract.stage_id}:missing_eval_checkpoint')
            if not eval_model_exists:
                blockers.append(f'{contract.stage_id}:missing_eval_model')
            if not train_conda_ready:
                blockers.append(f'{contract.stage_id}:missing_train_conda_env')
            if not eval_conda_ready:
                blockers.append(f'{contract.stage_id}:missing_eval_conda_env')
            if not train_env_reachable:
                blockers.append(f'{contract.stage_id}:train_env_unreachable')
            if not eval_env_reachable:
                blockers.append(f'{contract.stage_id}:eval_env_unreachable')
            if not train_env_contract_matches_documented:
                blockers.append(
                    f'{contract.stage_id}:train_env_contract_mismatch'
                )
            if not eval_env_contract_matches_documented:
                blockers.append(
                    f'{contract.stage_id}:eval_env_contract_mismatch'
                )
        stage_reports.append(
            {
                'stage_id': contract.stage_id,
                'task_name': contract.task_name,
                'train_script_path': str(contract.train_script_path),
                'eval_script_path': str(contract.eval_script_path),
                'train_conda_env': contract.train_conda_env,
                'eval_conda_env': contract.eval_conda_env,
                'train_env_addr': contract.train_env_addr,
                'eval_env_addr': contract.eval_env_addr,
                'documented_candidate_env_addrs': list(
                    documented_candidate_env_addrs
                ),
                'documented_candidate_env_status': (
                    documented_candidate_env_status
                ),
                'train_data_path': str(contract.train_data_path) if contract.train_data_path else None,
                'eval_data_path': str(contract.eval_data_path) if contract.eval_data_path else None,
                'train_model_path': str(contract.train_model_path) if contract.train_model_path else None,
                'eval_checkpoint_path': str(contract.eval_checkpoint_path) if contract.eval_checkpoint_path else None,
                'eval_model_path': str(contract.eval_model_path) if contract.eval_model_path else None,
                'train_data_exists': train_data_exists,
                'eval_data_exists': eval_data_exists,
                'train_model_exists': train_model_exists,
                'eval_checkpoint_exists': eval_checkpoint_exists,
                'eval_model_exists': eval_model_exists,
                'train_conda_ready': train_conda_ready,
                'eval_conda_ready': eval_conda_ready,
                'train_env_reachable': train_env_reachable,
                'eval_env_reachable': eval_env_reachable,
                'train_env_contract_matches_documented': (
                    train_env_contract_matches_documented
                ),
                'eval_env_contract_matches_documented': (
                    eval_env_contract_matches_documented
                ),
                'ready': stage_ready,
            }
        )
    return {
        'suite_id': 'agent',
        'first_wave_stage_order': [contract.stage_id for contract in contracts],
        'candidate_env_addrs': candidate_addr_status,
        'stages': stage_reports,
        'ready': all(bool(report['ready']) for report in stage_reports),
        'blockers': blockers,
    }


def _expand_shell_value(value: str, assignments: dict[str, str]) -> str:
    previous_value: str | None = None
    expanded_value = value
    while previous_value != expanded_value:
        previous_value = expanded_value
        expanded_value = VARIABLE_PATTERN.sub(
            lambda match: assignments.get(match.group('name'), match.group(0)),
            expanded_value,
        )
    return expanded_value


def _resolve_agent_relative_path(
    agent_root: Path,
    raw_path: str | None,
    *,
    mode: str,
) -> Path | None:
    if raw_path is None:
        return None
    if raw_path.startswith('~/'):
        return Path(raw_path).expanduser()
    relative_root = agent_root / 'AgentGym-RL'
    if mode == 'eval_script_runtime':
        relative_root = relative_root / 'scripts'
    return (relative_root / raw_path).resolve()


def _default_addr_probe(addr: str) -> bool:
    host, port = _parse_http_addr(addr)
    sock = socket.socket()
    sock.settimeout(1.0)
    try:
        sock.connect((host, port))
    except OSError:
        return False
    finally:
        sock.close()
    return True


def _parse_http_addr(addr: str) -> tuple[str, int]:
    if not addr.startswith('http://'):
        raise ValueError(f'expected http:// address, got {addr!r}')
    host_port = addr.removeprefix('http://')
    host, port_text = host_port.rsplit(':', 1)
    return host, int(port_text)
