from __future__ import annotations

import sys
import argparse
import json
import yaml
from datetime import datetime, timedelta, timezone
from importlib import import_module
from pathlib import Path

try:
    from tools.bootstrap_repo import (
        REPO_ROOT,
        ensure_repo_root,
        wants_help_flag,
    )
except ModuleNotFoundError:  # pragma: no cover
    REPO_ROOT_FOR_BOOTSTRAP = Path(__file__).resolve().parents[2]
    repo_root_str = str(REPO_ROOT_FOR_BOOTSTRAP)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)
    from crg_repo_bootstrap_loader import load_bootstrap_attrs

    REPO_ROOT, ensure_repo_root, wants_help_flag = load_bootstrap_attrs(
        anchor_file=__file__,
        depth=2,
        names=('REPO_ROOT', 'ensure_repo_root', 'wants_help_flag',),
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
TASK_CONFIG_PATH = (
    REPO_ROOT / 'conf' / 'task_config' / 'crl_tasks_algorithmic.yaml'
)
METHOD_CONFIG_ROOT = REPO_ROOT / 'conf' / 'method'
BASE_ABILITY_CONFIG_PATH = (
    REPO_ROOT / 'conf' / 'base_ability' / 'external_rls_razor.yaml'
)
UTC_TZ = timezone(timedelta(0))
TODAY_LABEL = datetime.now(UTC_TZ).astimezone().strftime('%Y%m%d')
ARTIFACTS_ROOT = REPO_ROOT.parents[1] / '运行产物' / '实验产物' / 'continual-reasoning-gym'


def load_yaml_mapping(path: Path) -> dict[str, object]:
    payload = yaml.safe_load(path.read_text(encoding='utf-8')) or {}
    if not isinstance(payload, dict):
        raise TypeError(f'expected mapping in {path}')
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Prepare the reasoning_gym algorithmic canonical 500-step matrix '
            'for all implemented methods.'
        )
    )
    parser.add_argument(
        '--output-root',
        type=Path,
        default=ARTIFACTS_ROOT / f'canonical500_{TODAY_LABEL}',
        help='Directory under which per-method run roots will be created.',
    )
    parser.add_argument(
        '--label',
        default=f'canonical500_{TODAY_LABEL}',
        help='Experiment suffix appended after each method id.',
    )
    parser.add_argument(
        '--gpu-count',
        type=int,
        default=8,
        help=(
            'Runtime GPU count override. This is runtime context, '
            'not protocol.'
        ),
    )
    parser.add_argument(
        '--cpu-count',
        type=int,
        default=128,
        help=(
            'Runtime CPU count override. This is runtime context, '
            'not protocol.'
        ),
    )
    parser.add_argument(
        '--method',
        dest='methods',
        action='append',
        choices=METHOD_IDS,
        help='Restrict preparation to one or more methods. Defaults to all.',
    )
    parser.add_argument(
        '--base-ability-enabled',
        action='store_true',
        help=(
            'Enable the external RLS-Razor base-ability axis in eval '
            'manifests.'
        ),
    )
    parser.add_argument(
        '--runtime-profile',
        choices=(RUNTIME_PROFILE_DEFAULT, RUNTIME_PROFILE_ASCEND),
        default=RUNTIME_PROFILE_DEFAULT,
        help=(
            'Runtime compatibility profile. This changes runtime-context '
            'overrides only, not the canonical 500-step protocol.'
        ),
    )
    parser.add_argument(
        '--disable-wandb',
        action='store_true',
        help=(
            'Use console-only logging in prepared manifests. This is a '
            'runtime-context override and does not change protocol defaults.'
        ),
    )
    return parser.parse_args(argv)


def build_base_ability_payload(*, enabled: bool) -> dict[str, object]:
    payload = load_yaml_mapping(BASE_ABILITY_CONFIG_PATH)
    payload['enabled'] = enabled
    return payload


def build_method_payload(method_id: str) -> dict[str, object]:
    config_path = METHOD_CONFIG_ROOT / f'{method_id}.yaml'
    config = load_yaml_mapping(config_path)
    payload = json.loads(json.dumps(config))
    extra_overrides = list(payload.get('extra_overrides', []))
    payload['extra_overrides'] = extra_overrides
    return payload


def apply_runtime_profile(
    *,
    method_id: str,
    method_payload: dict[str, object],
    runtime_profile: str,
) -> None:
    if runtime_profile != RUNTIME_PROFILE_ASCEND:
        return
    if method_id == 'splitlora':
        extra_overrides = list(method_payload.get('extra_overrides', []))
        extra_overrides.extend(
            [
                'actor_rollout_ref.rollout.gpu_memory_utilization=0.55',
                'actor_rollout_ref.rollout.max_num_seqs=32',
                'actor_rollout_ref.actor.fsdp_config.param_offload=false',
                'actor_rollout_ref.actor.fsdp_config.optimizer_offload=false',
                'actor_rollout_ref.ref.fsdp_config.param_offload=false',
            ]
        )
        method_payload['extra_overrides'] = extra_overrides
        return
    return


def prepare_matrix(
    *,
    output_root: Path,
    label: str,
    gpu_count: int,
    cpu_count: int,
    methods: tuple[str, ...],
    base_ability_enabled: bool,
    runtime_profile: str,
    disable_wandb: bool,
) -> list[dict[str, object]]:
    ensure_repo_root()
    prepare_experiment_from_payload = import_module(
        'continual_reasoning_gym.orchestration'
    ).prepare_experiment_from_payload
    resolve_default_model_path_context = import_module(
        'continual_reasoning_gym.integration.runtime_paths'
    ).resolve_default_model_path_context

    results: list[dict[str, object]] = []
    base_ability_payload = build_base_ability_payload(
        enabled=base_ability_enabled
    )
    model_path_context = resolve_default_model_path_context()

    for method_id in methods:
        method_payload = build_method_payload(method_id)
        apply_runtime_profile(
            method_id=method_id,
            method_payload=method_payload,
            runtime_profile=runtime_profile,
        )
        method_payload['extra_overrides'] = [
            *list(method_payload.get('extra_overrides', [])),
            f'trainer.n_gpus_per_node={gpu_count}',
            f'ray_kwargs.ray_init.num_cpus={cpu_count}',
        ]
        payload = {
            'experiment_name': f'{method_id}_{label}',
            'task_config': str(TASK_CONFIG_PATH),
            'model_path': model_path_context.model_path,
            'output_root': str(output_root),
            'base_ability': base_ability_payload,
            'method': method_payload,
        }
        if disable_wandb:
            payload['loggers'] = ['console']
        results.append(prepare_experiment_from_payload(payload))

    return results


def main(argv: list[str] | None = None) -> int:
    if wants_help_flag(argv or []):
        parse_args(['--help'])
        return 0

    args = parse_args(argv)
    methods = tuple(args.methods or METHOD_IDS)
    payload = prepare_matrix(
        output_root=args.output_root.resolve(),
        label=str(args.label),
        gpu_count=int(args.gpu_count),
        cpu_count=int(args.cpu_count),
        methods=methods,
        base_ability_enabled=bool(args.base_ability_enabled),
        runtime_profile=str(args.runtime_profile),
        disable_wandb=bool(args.disable_wandb),
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
