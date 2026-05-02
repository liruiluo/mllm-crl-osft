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

build_lm_eval_harness_plan = load_attr(
    'continual_reasoning_gym.external_backends.lm_eval_harness',
    'build_lm_eval_harness_plan',
)
ExternalBaseAbilityRunSpec = load_attr(
    'continual_reasoning_gym.base_ability',
    'ExternalBaseAbilityRunSpec',
)
ExternalCheckpointSpec = load_attr(
    'continual_reasoning_gym.base_ability',
    'ExternalCheckpointSpec',
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            'Prepare an lm-eval-harness command plan for external '
            'base-ability evaluation.'
        )
    )
    parser.add_argument('--run-spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--batch-size', type=str, default='auto')
    parser.add_argument(
        '--env',
        dest='env_items',
        action='append',
        default=None,
        help='backend environment item in KEY=VALUE form',
    )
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


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    payload = json.loads(args.run_spec.read_text(encoding='utf-8'))
    spec = ExternalBaseAbilityRunSpec(
        method_id=str(payload['method_id']),
        experiment_name=str(payload['experiment_name']),
        probe_set=str(payload['probe_set']),
        source_family=str(payload['source_family']),
        suite_ids=[str(item) for item in payload['suite_ids']],
        repo_root=Path(str(payload['repo_root'])).resolve(),
        run_root=Path(str(payload['run_root'])).resolve(),
        exp_dir=Path(str(payload['exp_dir'])).resolve(),
        model_path=payload.get('model_path'),
        checkpoints=[],
        template_input_path=Path(str(payload['template_input_path'])).resolve(),
        merged_input_path=Path(str(payload['merged_input_path'])).resolve(),
    )
    spec = ExternalBaseAbilityRunSpec(
        **{
            **spec.__dict__,
            'checkpoints': [
                ExternalCheckpointSpec(
                    label=str(item['label']),
                    checkpoint_dir=item.get('checkpoint_dir'),
                    global_step=item.get('global_step'),
                    checkpoint_format=str(item['checkpoint_format']),
                    export_required=bool(item.get('export_required', False)),
                    model_path_hint=item.get('model_path_hint'),
                    export_output_dir=item.get('export_output_dir'),
                )
                for item in payload['checkpoints']
            ],
        }
    )

    plan = build_lm_eval_harness_plan(
        spec,
        device=args.device,
        batch_size=resolve_lm_eval_batch_size(
            device=args.device,
            batch_size=args.batch_size,
        ),
        environment=parse_env_items(args.env_items),
    )
    output_path = (
        args.output.resolve()
        if args.output is not None
        else spec.run_root / 'eval' / 'lm_eval_harness_plan.json'
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(plan, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps(plan, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
