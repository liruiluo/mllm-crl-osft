from __future__ import annotations

from dataclasses import dataclass
import contextlib
import io
import importlib.util
import importlib
from pathlib import Path
import shutil
import socket
import subprocess
import sys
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
    images_path: Path


@dataclass(frozen=True)
class VlmSuiteRayHeadContract:
    host: str
    head_port: int
    dashboard_host: str
    dashboard_port: int
    resources_json: str


def build_vlm_suite_live_contract(
    *,
    vlm_root: Path,
    train_data_root: Path | None = None,
) -> tuple[VlmSuiteTrainProfileContract, ...]:
    vlm_root = vlm_root.resolve()
    workspace_root = vlm_root.parent.parent
    resolved_train_data_root = (
        train_data_root.resolve()
        if train_data_root is not None
        else workspace_root
        / '运行产物'
        / '实验产物'
        / 'continual-reasoning-gym'
        / 'external-data'
        / 'VisuLogic-Train'
    ).resolve()
    examples_root = vlm_root / 'examples' / 'visulogic'
    return (
        VlmSuiteTrainProfileContract(
            profile_id='qwen2_5vl7b_rloo',
            title='Qwen2.5-VL-7B RLOO',
            script_path=examples_root / 'rloo_qwen2_5vl7b.sh',
            launch_wrapper_path=examples_root / 'srun_qwen2_5vl7b.sh',
            dataset_path=resolved_train_data_root / 'visulogic_train_qwen.jsonl',
            images_path=resolved_train_data_root / 'images',
            pretrain_model_id='Qwen/Qwen2.5-VL-7B-Instruct',
            ray_address='http://127.0.0.1:8265',
            reward_url='http://127.0.0.1:5000/get_reward',
        ),
        VlmSuiteTrainProfileContract(
            profile_id='internvl2_5_38b_rloo',
            title='InternVL2.5-38B RLOO',
            script_path=examples_root / 'rloo_internvl2_5_38b.sh',
            launch_wrapper_path=examples_root / 'srun_internvl2_5_38b.sh',
            dataset_path=resolved_train_data_root / 'visulogic_train_internvl.jsonl',
            images_path=resolved_train_data_root / 'images',
            pretrain_model_id='OpenGVLab/InternVL2_5-38B',
            ray_address='http://127.0.0.1:8265',
            reward_url='http://127.0.0.1:5000/get_reward',
        ),
    )


def build_vlm_suite_local_ray_head_contract() -> VlmSuiteRayHeadContract:
    return VlmSuiteRayHeadContract(
        host='127.0.0.1',
        head_port=6379,
        dashboard_host='0.0.0.0',
        dashboard_port=8265,
        resources_json='{"COMPUTE": 100000000000000.0, "HEAD": 100000000000000.0}',
    )


def build_vlm_suite_local_ray_head_command() -> list[str]:
    contract = build_vlm_suite_local_ray_head_contract()
    return [
        'ray',
        'start',
        '--head',
        '--node-ip-address',
        contract.host,
        '--dashboard-host',
        contract.dashboard_host,
        '--port',
        str(contract.head_port),
        '--dashboard-port',
        str(contract.dashboard_port),
        '--resources',
        contract.resources_json,
    ]


def start_vlm_suite_local_ray_head(*, dry_run: bool = False) -> dict[str, object]:
    command = build_vlm_suite_local_ray_head_command()
    if dry_run:
        return {
            'status': 'dry_run',
            'command': command,
        }
    if shutil.which('ray') is None:
        raise FileNotFoundError('ray CLI is not available on PATH')
    completed = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
    )
    return {
        'status': 'started' if completed.returncode == 0 else 'failed',
        'command': command,
        'returncode': completed.returncode,
        'stdout': completed.stdout,
        'stderr': completed.stderr,
    }


def audit_vlm_suite_live_prereqs(
    *,
    vlm_root: Path,
    train_data_root: Path | None = None,
    eval_root: Path | None = None,
    addr_probe: Callable[[str], bool] | None = None,
    ray_cli_probe: Callable[[], bool] | None = None,
    ray_python_probe: Callable[[], bool] | None = None,
) -> dict[str, object]:
    probe = addr_probe or _default_addr_probe
    contracts = build_vlm_suite_live_contract(
        vlm_root=vlm_root,
        train_data_root=train_data_root,
    )
    resolved_eval_root = (
        eval_root.resolve()
        if eval_root is not None
        else (vlm_root.resolve().parent / 'VisuLogic-Eval')
    )
    eval_root_exists = resolved_eval_root.is_dir()
    eval_front_door_import_ok, eval_front_door_error = _probe_eval_front_door_import(
        resolved_eval_root
    )
    ray_cli_available = (
        ray_cli_probe() if ray_cli_probe is not None else shutil.which('ray') is not None
    )
    ray_python_available = (
        ray_python_probe()
        if ray_python_probe is not None
        else importlib.util.find_spec('ray') is not None
    )
    profile_reports: list[dict[str, object]] = []
    blockers: list[str] = []
    for contract in contracts:
        script_exists = contract.script_path.is_file()
        launch_wrapper_exists = contract.launch_wrapper_path.is_file()
        dataset_exists = contract.dataset_path.is_file()
        images_ready = contract.images_path.is_dir()
        ray_reachable = probe(contract.ray_address)
        reward_reachable = probe(contract.reward_url)
        profile_ready = all(
            (
                script_exists,
                launch_wrapper_exists,
                dataset_exists,
                images_ready,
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
            if not images_ready:
                blockers.append(f'{contract.profile_id}:missing_train_images')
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
                'images_path': str(contract.images_path),
                'pretrain_model_id': contract.pretrain_model_id,
                'ray_address': contract.ray_address,
                'reward_url': contract.reward_url,
                'script_exists': script_exists,
                'launch_wrapper_exists': launch_wrapper_exists,
                'dataset_exists': dataset_exists,
                'images_ready': images_ready,
                'ray_reachable': ray_reachable,
                'reward_reachable': reward_reachable,
                'ready': profile_ready,
            }
        )
    if not eval_root_exists:
        blockers.append('missing_local_eval_reference_root')
    elif not eval_front_door_import_ok:
        blockers.append('eval_front_door_import_failed')
    if not ray_cli_available:
        blockers.append('missing_ray_cli')
    if not ray_python_available:
        blockers.append('missing_ray_python_module')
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
        'train_data_root': str(contracts[0].dataset_path.parent),
        'eval_reference_root': str(resolved_eval_root),
        'eval_reference_root_exists': eval_root_exists,
        'eval_front_door_import_ok': eval_front_door_import_ok,
        'eval_front_door_error': eval_front_door_error,
        'ray_cli_available': ray_cli_available,
        'ray_python_available': ray_python_available,
        'profiles': profile_reports,
        'ready': eval_root_exists and all(
            bool(report['ready']) for report in profile_reports
        ),
        'blockers': blockers,
        'ray_start_command': build_vlm_suite_local_ray_head_command(),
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


def _probe_eval_front_door_import(eval_root: Path) -> tuple[bool, str | None]:
    if not eval_root.is_dir():
        return False, 'missing_eval_root'
    eval_root_str = str(eval_root)
    inserted = False
    if eval_root_str not in sys.path:
        sys.path.insert(0, eval_root_str)
        inserted = True
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            importlib.import_module('evaluation.eval_model')
    except Exception as exc:  # pragma: no cover - exercised via audit CLI
        return False, f'{type(exc).__name__}: {exc}'
    finally:
        if inserted:
            try:
                sys.path.remove(eval_root_str)
            except ValueError:
                pass
    return True, None


def _parse_http_addr(addr: str) -> tuple[str, int]:
    if not addr.startswith('http://'):
        raise ValueError(f'expected http:// address, got {addr!r}')
    host_port = addr.removeprefix('http://')
    if '/' in host_port:
        host_port, _ = host_port.split('/', 1)
    host, port_text = host_port.rsplit(':', 1)
    return host, int(port_text)
