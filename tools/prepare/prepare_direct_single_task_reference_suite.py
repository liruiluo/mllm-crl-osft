from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from importlib import import_module
from pathlib import Path

import yaml

try:
    from tools.bootstrap_repo import REPO_ROOT, ensure_repo_root, wants_help_flag
except ModuleNotFoundError:  # pragma: no cover
    import sys
    REPO_ROOT_FOR_BOOTSTRAP = Path(__file__).resolve().parents[2]
    repo_root_str = str(REPO_ROOT_FOR_BOOTSTRAP)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)
    from crg_repo_bootstrap_loader import load_bootstrap_attrs
    REPO_ROOT, ensure_repo_root, wants_help_flag = load_bootstrap_attrs(
        anchor_file=__file__,
        depth=2,
        names=('REPO_ROOT', 'ensure_repo_root', 'wants_help_flag'),
    )

METHOD_IDS = (
    'vanilla',
    'osft',
    'splitlora',
    'ewc',
    'fire',
    'redo',
    'muon',
    'prompt_replay',
)
RUNTIME_PROFILE_DEFAULT = 'default'
RUNTIME_PROFILE_ASCEND = 'ascend'
UTC_TZ = timezone(timedelta(0))
TODAY_LABEL = datetime.now(UTC_TZ).astimezone().strftime('%Y%m%d')
REFERENCE_TASK_CONFIG_ROOT = (
    REPO_ROOT / 'conf' / 'task_config' / 'direct_single_task_reference'
)
METHOD_CONFIG_ROOT = REPO_ROOT / 'conf' / 'method'
BASE_ABILITY_CONFIG_PATH = (
    REPO_ROOT / 'conf' / 'base_ability' / 'external_rls_razor.yaml'
)
ARTIFACTS_ROOT = REPO_ROOT.parents[1] / '运行产物' / '实验产物' / 'continual-reasoning-gym'


def load_yaml_mapping(path: Path) -> dict[str, object]:
    payload = yaml.safe_load(path.read_text(encoding='utf-8')) or {}
    if not isinstance(payload, dict):
        raise TypeError(f'expected mapping in {path}')
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Prepare direct-single-task reference runs for paper-facing FWT.'
    )
    parser.add_argument(
        '--task',
        dest='tasks',
        action='append',
        help='Single task id under conf/task_config/direct_single_task_reference/. Repeatable. Defaults to all tasks.',
    )
    parser.add_argument(
        '--method',
        choices=METHOD_IDS,
        default='vanilla',
        help='Training method for the direct-single-task reference. Defaults to vanilla.',
    )
    parser.add_argument(
        '--output-root',
        type=Path,
        default=ARTIFACTS_ROOT / f'fwt_direct_single_task_reference_{TODAY_LABEL}',
        help='Directory under which per-task run roots will be created.',
    )
    parser.add_argument(
        '--label',
        default=f'fwt_direct_single_task_reference_{TODAY_LABEL}',
        help='Experiment suffix appended after task id.',
    )
    parser.add_argument('--gpu-count', type=int, default=8)
    parser.add_argument('--cpu-count', type=int, default=128)
    parser.add_argument(
        '--base-ability-enabled',
        action='store_true',
        help='Optionally attach the external RLS-Razor base-ability axis.',
    )
    parser.add_argument(
        '--runtime-profile',
        choices=(RUNTIME_PROFILE_DEFAULT, RUNTIME_PROFILE_ASCEND),
        default=RUNTIME_PROFILE_DEFAULT,
    )
    parser.add_argument('--disable-wandb', action='store_true')
    return parser.parse_args(argv)


def build_base_ability_payload(*, enabled: bool) -> dict[str, object]:
    payload = load_yaml_mapping(BASE_ABILITY_CONFIG_PATH)
    payload['enabled'] = enabled
    return payload


def build_method_payload(method_id: str) -> dict[str, object]:
    config_path = METHOD_CONFIG_ROOT / f'{method_id}.yaml'
    config = load_yaml_mapping(config_path)
    payload = json.loads(json.dumps(config))
    payload['extra_overrides'] = list(payload.get('extra_overrides', []))
    return payload


def apply_runtime_profile(*, method_id: str, method_payload: dict[str, object], runtime_profile: str) -> None:
    if runtime_profile != RUNTIME_PROFILE_ASCEND:
        return
    if method_id == 'splitlora':
        extra_overrides = list(method_payload.get('extra_overrides', []))
        extra_overrides.extend([
            'actor_rollout_ref.rollout.gpu_memory_utilization=0.55',
            'actor_rollout_ref.rollout.max_num_seqs=32',
            'actor_rollout_ref.actor.fsdp_config.param_offload=false',
            'actor_rollout_ref.actor.fsdp_config.optimizer_offload=false',
            'actor_rollout_ref.ref.fsdp_config.param_offload=false',
        ])
        method_payload['extra_overrides'] = extra_overrides


def available_tasks() -> list[str]:
    return sorted(p.stem for p in REFERENCE_TASK_CONFIG_ROOT.glob('*.yaml'))


def main(argv: list[str] | None = None) -> int:
    if wants_help_flag(argv or []):
        parse_args(['--help'])
        return 0

    args = parse_args(argv)
    ensure_repo_root()
    prepare_experiment_from_payload = import_module(
        'continual_reasoning_gym.orchestration'
    ).prepare_experiment_from_payload
    resolve_default_model_path_context = import_module(
        'continual_reasoning_gym.integration.runtime_paths'
    ).resolve_default_model_path_context

    tasks = tuple(args.tasks or available_tasks())
    unknown = [task for task in tasks if not (REFERENCE_TASK_CONFIG_ROOT / f'{task}.yaml').exists()]
    if unknown:
        raise SystemExit(f'unknown direct-single-task config(s): {unknown}')

    method_payload = build_method_payload(str(args.method))
    apply_runtime_profile(
        method_id=str(args.method),
        method_payload=method_payload,
        runtime_profile=str(args.runtime_profile),
    )
    method_payload['extra_overrides'] = [
        *list(method_payload.get('extra_overrides', [])),
        f'trainer.n_gpus_per_node={int(args.gpu_count)}',
        f'ray_kwargs.ray_init.num_cpus={int(args.cpu_count)}',
    ]

    model_path_context = resolve_default_model_path_context()
    base_ability_payload = build_base_ability_payload(enabled=bool(args.base_ability_enabled))

    prepared = []
    for task in tasks:
        task_config = REFERENCE_TASK_CONFIG_ROOT / f'{task}.yaml'
        payload = {
            'experiment_name': f'{args.method}_{task}_{args.label}',
            'task_config': str(task_config),
            'model_path': model_path_context.model_path,
            'output_root': str(args.output_root),
            'base_ability': base_ability_payload,
            'method': method_payload,
        }
        if args.disable_wandb:
            payload['loggers'] = ['console']
        prepared.append(prepare_experiment_from_payload(payload))

    print(json.dumps(prepared, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
