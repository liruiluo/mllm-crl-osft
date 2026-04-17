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

ExternalBaseAbilityRunSpec = load_attr(
    'continual_reasoning_gym.base_ability',
    'ExternalBaseAbilityRunSpec',
)
ExternalCheckpointSpec = load_attr(
    'continual_reasoning_gym.base_ability',
    'ExternalCheckpointSpec',
)
materialize_external_base_ability_from_lm_eval_harness = load_attr(
    'continual_reasoning_gym.base_ability',
    'materialize_external_base_ability_from_lm_eval_harness',
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            'Materialize external_base_ability.json from lm-eval-harness '
            'checkpoint result directories.'
        )
    )
    parser.add_argument('--run-spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--results-root', type=Path, default=None)
    parser.add_argument(
        '--checkpoint-scores-output',
        type=Path,
        default=None,
    )
    parser.add_argument('--final-checkpoint-label', type=str, default=None)
    return parser


def load_run_spec(run_spec_path: Path) -> object:
    payload = json.loads(run_spec_path.read_text(encoding='utf-8'))
    return ExternalBaseAbilityRunSpec(
        method_id=str(payload['method_id']),
        experiment_name=str(payload['experiment_name']),
        probe_set=str(payload['probe_set']),
        source_family=str(payload['source_family']),
        suite_ids=[str(item) for item in payload['suite_ids']],
        repo_root=Path(str(payload['repo_root'])).resolve(),
        run_root=Path(str(payload['run_root'])).resolve(),
        exp_dir=Path(str(payload['exp_dir'])).resolve(),
        model_path=payload.get('model_path'),
        checkpoints=[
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
        template_input_path=Path(str(payload['template_input_path'])).resolve(),
        merged_input_path=Path(str(payload['merged_input_path'])).resolve(),
    )


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    run_spec = load_run_spec(args.run_spec.resolve())
    payload = materialize_external_base_ability_from_lm_eval_harness(
        run_spec,
        results_root=(
            None if args.results_root is None else args.results_root.resolve()
        ),
        checkpoint_scores_output_path=(
            None
            if args.checkpoint_scores_output is None
            else args.checkpoint_scores_output.resolve()
        ),
        output_path=(
            None if args.output is None else args.output.resolve()
        ),
        final_checkpoint_label=args.final_checkpoint_label,
    )
    print(json.dumps(payload, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
