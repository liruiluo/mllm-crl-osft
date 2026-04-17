from __future__ import annotations

import sys
import argparse
import json
from pathlib import Path

try:
    from tools.bootstrap_repo import (
        ensure_repo_root,
        load_attr,
        wants_help_flag,
    )
except ModuleNotFoundError:  # pragma: no cover
    REPO_ROOT_FOR_BOOTSTRAP = Path(__file__).resolve().parents[2]
    repo_root_str = str(REPO_ROOT_FOR_BOOTSTRAP)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)
    from crg_repo_bootstrap_loader import load_bootstrap_attrs

    ensure_repo_root, load_attr, wants_help_flag = load_bootstrap_attrs(
        anchor_file=__file__,
        depth=2,
        names=('ensure_repo_root', 'load_attr', 'wants_help_flag',),
    )

DEFAULT_METHODS = (
    'vanilla',
    'osft',
    'splitlora',
    'ewc',
    'fire',
    'redo',
    'muon',
    'prompt_replay',
)
EXPECTED_REFERENCE_NAME = (
    'crl_tasks_algorithmic_qwen3_4b_grpo_fsdp_vllm_910b.sh'
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Audit that a prepared canonical500 matrix inherits the shared '
            '500-step no-algorithm baseline and only varies by '
            'method-specific overrides plus runtime context.'
        )
    )
    parser.add_argument(
        '--base-root',
        type=Path,
        required=True,
        help='Base directory containing per-method prepared run roots.',
    )
    parser.add_argument(
        '--label',
        help=(
            'Experiment suffix used to derive run-root names. Defaults to the '
            'base-root directory name.'
        ),
    )
    parser.add_argument(
        '--method',
        dest='methods',
        action='append',
        choices=DEFAULT_METHODS,
        help='Restrict the audit to one or more methods. Defaults to all.',
    )
    parser.add_argument(
        '--gpu-count',
        type=int,
        default=8,
        help='Expected effective runtime GPU count override.',
    )
    parser.add_argument(
        '--cpu-count',
        type=int,
        default=128,
        help='Expected effective runtime CPU count override.',
    )
    parser.add_argument(
        '--base-ability-enabled',
        action='store_true',
        help='Expect base-ability eval to be enabled in eval manifests.',
    )
    return parser.parse_args(argv)


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding='utf-8'))


def build_run_roots(
    *,
    base_root: Path,
    label: str,
    methods: tuple[str, ...],
) -> list[Path]:
    return [base_root / method / f'{method}_{label}' for method in methods]


def detect_available_methods(
    *,
    base_root: Path,
    label: str,
) -> tuple[str, ...]:
    methods: list[str] = []
    for method_id in DEFAULT_METHODS:
        run_root = base_root / method_id / f'{method_id}_{label}'
        manifests_root = run_root / 'manifests'
        if (
            manifests_root / 'launch.json'
        ).is_file() and (
            manifests_root / 'eval.json'
        ).is_file():
            methods.append(method_id)
    if methods:
        return tuple(methods)
    raise ValueError(
        f'{base_root}: no canonical500 prepared methods found for label '
        f'{label!r}'
    )


def require_equal(actual: object, expected: object, *, context: str) -> None:
    if actual != expected:
        raise ValueError(
            f'{context}: expected {expected!r}, got {actual!r}'
        )


def audit_launch_manifest(
    *,
    launch_manifest: dict[str, object],
    run_root: Path,
    method_id: str,
    expected_gpu_count: int,
    expected_cpu_count: int,
) -> None:
    extract_launch_override_value = load_attr(
        'continual_reasoning_gym.evaluation',
        'extract_launch_override_value',
    )

    protocol_reference = launch_manifest.get('protocol_reference')
    if not isinstance(protocol_reference, dict):
        raise ValueError(
            f'{run_root}: missing protocol_reference in launch manifest'
        )

    require_equal(
        protocol_reference.get('reference_name'),
        EXPECTED_REFERENCE_NAME,
        context=f'{run_root}: protocol reference name',
    )
    require_equal(
        protocol_reference.get('frozen'),
        expected=True,
        context=f'{run_root}: protocol frozen flag',
    )
    defaults = protocol_reference.get('defaults')
    if not isinstance(defaults, dict):
        raise ValueError(f'{run_root}: missing protocol defaults')
    require_equal(
        defaults.get('total_training_steps'),
        500,
        context=f'{run_root}: canonical total_training_steps',
    )
    require_equal(
        defaults.get('steps_per_task'),
        50,
        context=f'{run_root}: canonical steps_per_task',
    )
    require_equal(
        defaults.get('save_freq'),
        50,
        context=f'{run_root}: canonical save_freq',
    )
    require_equal(
        defaults.get('test_freq'),
        50,
        context=f'{run_root}: canonical test_freq',
    )
    require_equal(
        defaults.get('model_path'),
        '/models/zhangguoxi/Qwen3-4B',
        context=f'{run_root}: canonical model path',
    )
    require_equal(
        defaults.get('task_config_name'),
        'crl_tasks_algorithmic.yaml',
        context=f'{run_root}: canonical task_config',
    )

    runtime_context = launch_manifest.get('runtime_context')
    if not isinstance(runtime_context, dict):
        raise ValueError(
            f'{run_root}: missing runtime_context in launch manifest'
        )
    require_equal(
        runtime_context.get('hydra_searchpath_source'),
        'workspace_root_verl',
        context=f'{run_root}: hydra runtime source',
    )
    model_path = extract_launch_override_value(
        launch_manifest,
        'actor_rollout_ref.model.path',
    )
    if model_path is None:
        raise ValueError(f'{run_root}: missing effective model path override')
    require_equal(
        runtime_context.get('model_path'),
        model_path,
        context=f'{run_root}: runtime model path',
    )

    require_equal(
        launch_manifest.get('method_id'),
        method_id,
        context=f'{run_root}: launch method_id',
    )
    effective_gpu_count = extract_launch_override_value(
        launch_manifest,
        'trainer.n_gpus_per_node',
    )
    effective_cpu_count = extract_launch_override_value(
        launch_manifest,
        'ray_kwargs.ray_init.num_cpus',
    )
    effective_steps = extract_launch_override_value(
        launch_manifest,
        'trainer.total_training_steps',
    )
    effective_steps_per_task = extract_launch_override_value(
        launch_manifest,
        '+crl.steps_per_task',
    )
    require_equal(
        effective_gpu_count,
        str(expected_gpu_count),
        context=f'{run_root}: effective GPU count',
    )
    require_equal(
        effective_cpu_count,
        str(expected_cpu_count),
        context=f'{run_root}: effective CPU count',
    )
    require_equal(
        effective_steps,
        '500',
        context=f'{run_root}: effective total_training_steps',
    )
    require_equal(
        effective_steps_per_task,
        '50',
        context=f'{run_root}: effective steps_per_task',
    )
    if runtime_context.get('model_path_source') not in {
        'workspace_root_models',
        'workspace_models',
        'legacy_root_models_zhangguoxi',
        'legacy_root_models_plain',
        'canonical_default',
    }:
        raise ValueError(
            f'{run_root}: unexpected runtime model path source '
            f"{runtime_context.get('model_path_source')!r}"
        )


def audit_eval_manifest(
    *,
    eval_manifest: dict[str, object],
    run_root: Path,
    method_id: str,
    base_ability_enabled: bool,
) -> None:
    require_equal(
        eval_manifest.get('method_id'),
        method_id,
        context=f'{run_root}: eval method_id',
    )
    protocol_reference = eval_manifest.get('protocol_reference')
    if not isinstance(protocol_reference, dict):
        raise ValueError(
            f'{run_root}: missing protocol_reference in eval manifest'
        )
    require_equal(
        protocol_reference.get('reference_name'),
        EXPECTED_REFERENCE_NAME,
        context=f'{run_root}: eval protocol reference name',
    )
    runtime_context = eval_manifest.get('runtime_context')
    if not isinstance(runtime_context, dict):
        raise ValueError(
            f'{run_root}: missing runtime_context in eval manifest'
        )
    require_equal(
        runtime_context.get('hydra_searchpath_source'),
        'workspace_root_verl',
        context=f'{run_root}: eval hydra runtime source',
    )
    base_ability = eval_manifest.get('base_ability')
    if base_ability_enabled:
        if not isinstance(base_ability, dict):
            raise ValueError(
                f'{run_root}: expected enabled base_ability payload'
            )
        require_equal(
            bool(base_ability.get('enabled', False)),
            expected=True,
            context=f'{run_root}: eval base_ability enabled',
        )
        return
    if base_ability is None:
        return
    if not isinstance(base_ability, dict):
        raise ValueError(
            f'{run_root}: unexpected disabled base_ability payload '
            f'{type(base_ability).__name__}'
        )
    require_equal(
        bool(base_ability.get('enabled', False)),
        expected=False,
        context=f'{run_root}: eval base_ability disabled payload',
    )


def audit_matrix(
    *,
    base_root: Path,
    label: str,
    methods: tuple[str, ...],
    gpu_count: int,
    cpu_count: int,
    base_ability_enabled: bool,
) -> list[dict[str, object]]:
    ensure_repo_root()
    results: list[dict[str, object]] = []
    for run_root in build_run_roots(
        base_root=base_root,
        label=label,
        methods=methods,
    ):
        method_id = run_root.parent.name
        launch_manifest = load_json(run_root / 'manifests' / 'launch.json')
        eval_manifest = load_json(run_root / 'manifests' / 'eval.json')
        audit_launch_manifest(
            launch_manifest=launch_manifest,
            run_root=run_root,
            method_id=method_id,
            expected_gpu_count=gpu_count,
            expected_cpu_count=cpu_count,
        )
        audit_eval_manifest(
            eval_manifest=eval_manifest,
            run_root=run_root,
            method_id=method_id,
            base_ability_enabled=base_ability_enabled,
        )
        results.append(
            {
                'method_id': method_id,
                'run_root': str(run_root),
                'effective_gpu_count': gpu_count,
                'effective_cpu_count': cpu_count,
                'effective_total_training_steps': 500,
                'effective_steps_per_task': 50,
                'reference_name': EXPECTED_REFERENCE_NAME,
                'base_ability_enabled': base_ability_enabled,
            }
        )
    return results


def main(argv: list[str] | None = None) -> int:
    if wants_help_flag(argv or []):
        parse_args(['--help'])
        return 0

    args = parse_args(argv)
    base_root = args.base_root.resolve()
    label = str(args.label or base_root.name)
    methods = (
        tuple(args.methods)
        if args.methods
        else detect_available_methods(base_root=base_root, label=label)
    )
    results = audit_matrix(
        base_root=base_root,
        label=label,
        methods=methods,
        gpu_count=int(args.gpu_count),
        cpu_count=int(args.cpu_count),
        base_ability_enabled=bool(args.base_ability_enabled),
    )
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
