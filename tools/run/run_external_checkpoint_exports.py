from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description='Run export commands for external-eval checkpoints.'
    )
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument(
        '--checkpoint-label',
        dest='checkpoint_labels',
        action='append',
        default=None,
    )
    parser.add_argument('--dry-run', action='store_true')
    return parser


def load_plan(plan_path: Path) -> dict[str, object]:
    return json.loads(plan_path.read_text(encoding='utf-8'))


def select_checkpoint_plans(
    plan: dict[str, object],
    checkpoint_labels: list[str] | None,
) -> list[dict[str, object]]:
    checkpoint_plans = list(plan.get('checkpoint_plans', []))
    if checkpoint_labels is None:
        return checkpoint_plans
    checkpoint_index = {
        str(checkpoint_plan.get('checkpoint_label')): checkpoint_plan
        for checkpoint_plan in checkpoint_plans
    }
    missing = [
        checkpoint_label
        for checkpoint_label in checkpoint_labels
        if checkpoint_label not in checkpoint_index
    ]
    if missing:
        raise ValueError(f'unknown checkpoint labels requested: {missing}')
    return [
        checkpoint_index[checkpoint_label]
        for checkpoint_label in checkpoint_labels
    ]


def export_already_present(export_output_dir: str | None) -> bool:
    if export_output_dir is None:
        return False
    return (Path(export_output_dir) / 'config.json').is_file()


def run_exports(
    *,
    plan: dict[str, object],
    checkpoint_labels: list[str] | None,
    dry_run: bool,
) -> dict[str, object]:
    statuses: list[dict[str, object]] = []
    for checkpoint_plan in select_checkpoint_plans(plan, checkpoint_labels):
        checkpoint_label = str(checkpoint_plan['checkpoint_label'])
        export_required = bool(checkpoint_plan.get('export_required', False))
        export_output_dir = checkpoint_plan.get('export_output_dir')
        export_command = checkpoint_plan.get('export_command')
        if not export_required:
            statuses.append(
                {
                    'checkpoint_label': checkpoint_label,
                    'status': 'not_needed',
                    'export_output_dir': export_output_dir,
                }
            )
            continue
        if export_already_present(export_output_dir):
            statuses.append(
                {
                    'checkpoint_label': checkpoint_label,
                    'status': 'already_exported',
                    'export_output_dir': export_output_dir,
                }
            )
            continue
        if not isinstance(export_command, list) or not export_command:
            raise ValueError(
                f'missing export command for checkpoint {checkpoint_label!r}'
            )
        resolved_command = [str(item) for item in export_command]
        if dry_run:
            statuses.append(
                {
                    'checkpoint_label': checkpoint_label,
                    'status': 'dry_run',
                    'command': resolved_command,
                    'export_output_dir': export_output_dir,
                }
            )
            continue
        completed = subprocess.run(
            resolved_command,
            check=False,
            text=True,
            capture_output=True,
        )
        statuses.append(
            {
                'checkpoint_label': checkpoint_label,
                'status': (
                    'succeeded' if completed.returncode == 0 else 'failed'
                ),
                'returncode': completed.returncode,
                'command': resolved_command,
                'stdout': completed.stdout,
                'stderr': completed.stderr,
                'export_output_dir': export_output_dir,
            }
        )
        if completed.returncode != 0:
            break
    return {
        'backend': plan.get('backend'),
        'checkpoint_statuses': statuses,
    }


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    plan_path = args.plan.resolve()
    plan = load_plan(plan_path)
    status = run_exports(
        plan=plan,
        checkpoint_labels=args.checkpoint_labels,
        dry_run=bool(args.dry_run),
    )
    output_path = (
        args.output.resolve()
        if args.output is not None
        else plan_path.parent / 'external_checkpoint_export_status.json'
    )
    output_path.write_text(
        json.dumps(status, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps(status, ensure_ascii=False))
    failed = next(
        (
            item
            for item in status['checkpoint_statuses']
            if item['status'] == 'failed'
        ),
        None,
    )
    return 1 if failed is not None else 0


if __name__ == '__main__':
    raise SystemExit(main())
