from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import socket
from typing import Callable


@dataclass(frozen=True)
class VlmSuiteTrainProfileContract:
    profile_id: str
    title: str
    script_path: Path
    launch_wrapper_path: Path
    dataset_path: Path
    pretrain_model_id: str
    ray_address: str
    reward_url: str


def build_vlm_suite_live_contract(
    *,
    vlm_root: Path,
) -> tuple[VlmSuiteTrainProfileContract, ...]:
    vlm_root = vlm_root.resolve()
    examples_root = vlm_root / 'examples' / 'visulogic'
    return (
        VlmSuiteTrainProfileContract(
            profile_id='qwen2_5vl7b_rloo',
            title='Qwen2.5-VL-7B RLOO',
            script_path=examples_root / 'rloo_qwen2_5vl7b.sh',
            launch_wrapper_path=examples_root / 'srun_qwen2_5vl7b.sh',
            dataset_path=examples_root / 'visulogic_train_qwen.jsonl',
            pretrain_model_id='Qwen/Qwen2.5-VL-7B-Instruct',
            ray_address='http://127.0.0.1:8265',
            reward_url='http://127.0.0.1:5000/get_reward',
        ),
        VlmSuiteTrainProfileContract(
            profile_id='internvl2_5_38b_rloo',
            title='InternVL2.5-38B RLOO',
            script_path=examples_root / 'rloo_internvl2_5_38b.sh',
            launch_wrapper_path=examples_root / 'srun_internvl2_5_38b.sh',
            dataset_path=examples_root / 'visulogic_train_internvl.jsonl',
            pretrain_model_id='OpenGVLab/InternVL2_5-38B',
            ray_address='http://127.0.0.1:8265',
            reward_url='http://127.0.0.1:5000/get_reward',
        ),
    )


def audit_vlm_suite_live_prereqs(
    *,
    vlm_root: Path,
    eval_root: Path | None = None,
    addr_probe: Callable[[str], bool] | None = None,
) -> dict[str, object]:
    probe = addr_probe or _default_addr_probe
    contracts = build_vlm_suite_live_contract(vlm_root=vlm_root)
    resolved_eval_root = (
        eval_root.resolve()
        if eval_root is not None
        else (vlm_root.resolve().parent / 'VisuLogic-Eval')
    )
    eval_root_exists = resolved_eval_root.is_dir()
    profile_reports: list[dict[str, object]] = []
    blockers: list[str] = []
    for contract in contracts:
        script_exists = contract.script_path.is_file()
        launch_wrapper_exists = contract.launch_wrapper_path.is_file()
        dataset_exists = contract.dataset_path.is_file()
        ray_reachable = probe(contract.ray_address)
        reward_reachable = probe(contract.reward_url)
        profile_ready = all(
            (
                script_exists,
                launch_wrapper_exists,
                dataset_exists,
                ray_reachable,
                reward_reachable,
            )
        )
        if not profile_ready:
            if not script_exists:
                blockers.append(f'{contract.profile_id}:missing_train_script')
            if not launch_wrapper_exists:
                blockers.append(
                    f'{contract.profile_id}:missing_launch_wrapper'
                )
            if not dataset_exists:
                blockers.append(f'{contract.profile_id}:missing_dataset')
            if not ray_reachable:
                blockers.append(f'{contract.profile_id}:ray_unreachable')
            if not reward_reachable:
                blockers.append(f'{contract.profile_id}:reward_server_unreachable')
        profile_reports.append(
            {
                'profile_id': contract.profile_id,
                'title': contract.title,
                'script_path': str(contract.script_path),
                'launch_wrapper_path': str(contract.launch_wrapper_path),
                'dataset_path': str(contract.dataset_path),
                'pretrain_model_id': contract.pretrain_model_id,
                'ray_address': contract.ray_address,
                'reward_url': contract.reward_url,
                'script_exists': script_exists,
                'launch_wrapper_exists': launch_wrapper_exists,
                'dataset_exists': dataset_exists,
                'ray_reachable': ray_reachable,
                'reward_reachable': reward_reachable,
                'ready': profile_ready,
            }
        )
    if not eval_root_exists:
        blockers.append('missing_local_eval_reference_root')
    return {
        'suite_id': 'vlm',
        'selected_first_wave_stage_ids': [
            'quantitative_reasoning',
            'spatial_reasoning',
            'positional_reasoning',
        ],
        'deferred_stage_ids': [
            'attribute_reasoning',
            'stylistic_reasoning',
            'other',
        ],
        'eval_reference_root': str(resolved_eval_root),
        'eval_reference_root_exists': eval_root_exists,
        'profiles': profile_reports,
        'ready': eval_root_exists and all(
            bool(report['ready']) for report in profile_reports
        ),
        'blockers': blockers,
    }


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
    if '/' in host_port:
        host_port, _ = host_port.split('/', 1)
    host, port_text = host_port.rsplit(':', 1)
    return host, int(port_text)
