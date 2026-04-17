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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description='Prepare a per-checkpoint external base-ability run spec.'
    )
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--probe-set', type=str, default=None)
    parser.add_argument('--source-family', type=str, default=None)
    parser.add_argument(
        '--suite-id',
        dest='suite_ids',
        action='append',
        default=None,
    )
    return parser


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
    base_ability_override = _build_base_ability_override(args)
    spec = build_external_base_ability_run_spec(
        launch_manifest=launch_manifest,
        eval_manifest=eval_manifest,
        base_ability_override=base_ability_override,
    )
    output_path = (
        args.output.resolve()
        if args.output is not None
        else run_root / 'eval' / 'external_base_ability_run_spec.json'
    )
    write_external_base_ability_run_spec(spec, output_path)
    print(json.dumps(spec.as_dict(), ensure_ascii=False))
    return 0


def _build_base_ability_override(
    args: argparse.Namespace,
) -> dict[str, object] | None:
    if (
        args.probe_set is None
        and args.source_family is None
        and not args.suite_ids
    ):
        return None
    if not args.suite_ids:
        raise ValueError(
            'suite_ids must be provided when overriding base ability'
        )
    return {
        'enabled': True,
        'probe_set': args.probe_set or 'custom',
        'source_family': args.source_family or 'external_generic',
        'suite_ids': list(args.suite_ids),
    }


if __name__ == '__main__':
    raise SystemExit(main())
