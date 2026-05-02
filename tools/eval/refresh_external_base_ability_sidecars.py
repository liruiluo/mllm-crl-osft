from __future__ import annotations

import sys
import argparse
import json
from pathlib import Path

try:
    from tools.bootstrap_repo import (
        load_attr,
    )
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

build_external_base_ability_run_spec = load_attr(
    'continual_reasoning_gym.base_ability',
    'build_external_base_ability_run_spec',
)
write_external_base_ability_run_spec = load_attr(
    'continual_reasoning_gym.base_ability',
    'write_external_base_ability_run_spec',
)
build_lm_eval_harness_plan = load_attr(
    'continual_reasoning_gym.external_backends.lm_eval_harness',
    'build_lm_eval_harness_plan',
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            'Refresh external base-ability sidecars for a prepared run root: '
            'external_base_ability_run_spec.json plus '
            'lm_eval_harness_plan.json.'
        )
    )
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--probe-set', type=str, default=None)
    parser.add_argument('--source-family', type=str, default=None)
    parser.add_argument(
        '--suite-id',
        dest='suite_ids',
        action='append',
        default=None,
    )
    parser.add_argument(
        '--enable-manifest-base-ability',
        action='store_true',
        help=(
            'If eval.json already contains a base_ability block but it is '
            'disabled, reuse that block and flip enabled=true.'
        ),
    )
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--batch-size', type=str, default='auto')
    parser.add_argument(
        '--env',
        dest='env_items',
        action='append',
        default=None,
        help='backend environment item in KEY=VALUE form',
    )
    parser.add_argument('--run-spec-output', type=Path, default=None)
    parser.add_argument('--plan-output', type=Path, default=None)
    return parser


def parse_env_items(env_items: list[str] | None) -> dict[str, str]:
    if env_items is None:
        return {}
    environment: dict[str, str] = {}
    for item in env_items:
        if '=' not in item:
            raise ValueError(f'invalid --env item: {item!r}')
        key, value = item.split('=', 1)
        if not key:
            raise ValueError(f'invalid --env item: {item!r}')
        environment[key] = value
    return environment


def resolve_lm_eval_batch_size(
    *,
    device: str,
    batch_size: str,
) -> str:
    resolved_device = str(device).strip().lower()
    resolved_batch_size = str(batch_size).strip()
    if resolved_batch_size != 'auto':
        return resolved_batch_size
    if resolved_device == 'npu' or resolved_device.startswith('npu:'):
        return '1'
    return resolved_batch_size


def build_base_ability_override(
    *,
    probe_set: str | None,
    source_family: str | None,
    suite_ids: list[str] | None,
) -> dict[str, object] | None:
    if probe_set is None and source_family is None and not suite_ids:
        return None
    if not suite_ids:
        raise ValueError(
            'suite_ids must be provided when overriding base ability'
        )
    return {
        'enabled': True,
        'probe_set': probe_set or 'custom',
        'source_family': source_family or 'external_generic',
        'suite_ids': list(suite_ids),
    }


def maybe_enable_manifest_base_ability(
    *,
    eval_manifest: dict[str, object],
    force_enable: bool,
    base_ability_override: dict[str, object] | None,
) -> dict[str, object] | None:
    if not force_enable or base_ability_override is not None:
        return base_ability_override
    base_ability = eval_manifest.get('base_ability')
    if not isinstance(base_ability, dict):
        raise ValueError(
            '--enable-manifest-base-ability requires eval.json to contain '
            'a base_ability object'
        )
    enabled_base_ability = dict(base_ability)
    enabled_base_ability['enabled'] = True
    return enabled_base_ability


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    run_root = args.run_root.resolve()
    launch_manifest = json.loads(
        (run_root / 'manifests' / 'launch.json').read_text(encoding='utf-8')
    )
    eval_manifest = json.loads(
        (run_root / 'manifests' / 'eval.json').read_text(encoding='utf-8')
    )
    base_ability_override = build_base_ability_override(
        probe_set=args.probe_set,
        source_family=args.source_family,
        suite_ids=args.suite_ids,
    )
    base_ability_override = maybe_enable_manifest_base_ability(
        eval_manifest=eval_manifest,
        force_enable=bool(args.enable_manifest_base_ability),
        base_ability_override=base_ability_override,
    )
    spec = build_external_base_ability_run_spec(
        launch_manifest=launch_manifest,
        eval_manifest=eval_manifest,
        base_ability_override=base_ability_override,
    )
    run_spec_output = (
        args.run_spec_output.resolve()
        if args.run_spec_output is not None
        else run_root / 'eval' / 'external_base_ability_run_spec.json'
    )
    write_external_base_ability_run_spec(spec, run_spec_output)

    plan = build_lm_eval_harness_plan(
        spec,
        device=args.device,
        batch_size=resolve_lm_eval_batch_size(
            device=args.device,
            batch_size=args.batch_size,
        ),
        environment=parse_env_items(args.env_items),
    )
    plan_output = (
        args.plan_output.resolve()
        if args.plan_output is not None
        else run_root / 'eval' / 'lm_eval_harness_plan.json'
    )
    plan_output.parent.mkdir(parents=True, exist_ok=True)
    plan_output.write_text(
        json.dumps(plan, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(
        json.dumps(
            {
                'run_root': str(run_root),
                'run_spec_output': str(run_spec_output),
                'plan_output': str(plan_output),
                'checkpoint_labels': [
                    checkpoint.label for checkpoint in spec.checkpoints
                ],
                'runnable_checkpoint_labels': [
                    item['checkpoint_label']
                    for item in plan['checkpoint_plans']
                    if bool(item['runnable'])
                ],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
