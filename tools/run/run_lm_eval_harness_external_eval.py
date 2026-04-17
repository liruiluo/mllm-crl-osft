from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_VENV_PYTHON = REPO_ROOT / '.venv' / 'bin' / 'python'


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description='Run an lm-eval-harness external-eval plan.'
    )
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--site-dir', type=Path, default=None)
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


def rewrite_command_for_site_dir(
    command: list[str],
    *,
    site_dir: Path | None,
) -> list[str]:
    _ = site_dir
    if not command:
        return command
    if command[0] != 'lm_eval':
        return command
    python_executable = (
        str(REPO_VENV_PYTHON)
        if REPO_VENV_PYTHON.exists()
        else sys.executable
    )
    return [python_executable, '-m', 'lm_eval', *command[1:]]


def build_env(
    site_dir: Path | None,
    *,
    extra_env: dict[str, str] | None = None,
) -> dict[str, str]:
    env = os.environ.copy()
    if site_dir is not None:
        existing = env.get('PYTHONPATH')
        env['PYTHONPATH'] = (
            f'{site_dir}:{existing}' if existing else str(site_dir)
        )
    for key, value in (extra_env or {}).items():
        env[key] = value
    return env


def parse_plan_environment(plan: dict[str, object]) -> dict[str, str]:
    raw_env = plan.get('environment', {})
    if raw_env in (None, {}):
        return {}
    if not isinstance(raw_env, dict):
        raise ValueError('plan environment must be a dict')
    environment: dict[str, str] = {}
    for key, value in raw_env.items():
        environment[str(key)] = str(value)
    return environment


def write_status(output_path: Path, status: dict[str, object]) -> None:
    output_path.write_text(
        json.dumps(status, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )


def run_plan(
    *,
    plan: dict[str, object],
    site_dir: Path | None,
    checkpoint_labels: list[str] | None,
    dry_run: bool,
    output_path: Path,
) -> dict[str, object]:
    checkpoint_plans = select_checkpoint_plans(plan, checkpoint_labels)
    env = build_env(site_dir, extra_env=parse_plan_environment(plan))
    statuses: list[dict[str, object]] = []
    status: dict[str, object] = {
        'backend': plan.get('backend'),
        'site_dir': None if site_dir is None else str(site_dir),
        'checkpoint_statuses': statuses,
    }
    write_status(output_path, status)
    for checkpoint_plan in checkpoint_plans:
        checkpoint_label = str(checkpoint_plan['checkpoint_label'])
        runnable = bool(checkpoint_plan.get('runnable', False))
        command = checkpoint_plan.get('command')
        if not runnable:
            statuses.append(
                {
                    'checkpoint_label': checkpoint_label,
                    'status': 'blocked',
                    'blocked_reason': checkpoint_plan.get('blocked_reason'),
                    'export_required': bool(
                        checkpoint_plan.get('export_required', False)
                    ),
                    'export_command': checkpoint_plan.get('export_command'),
                }
            )
            write_status(output_path, status)
            continue

        if not isinstance(command, list) or not command:
            raise ValueError(
                f'missing runnable command for checkpoint {checkpoint_label!r}'
            )

        resolved_command = rewrite_command_for_site_dir(
            [str(item) for item in command],
            site_dir=site_dir,
        )
        if dry_run:
            statuses.append(
                {
                    'checkpoint_label': checkpoint_label,
                    'status': 'dry_run',
                    'command': resolved_command,
                }
            )
            write_status(output_path, status)
            continue

        statuses.append(
            {
                'checkpoint_label': checkpoint_label,
                'status': 'running',
                'command': resolved_command,
            }
        )
        write_status(output_path, status)

        completed = subprocess.run(
            resolved_command,
            env=env,
            check=False,
            text=True,
            capture_output=True,
        )
        statuses[-1] = (
            {
                'checkpoint_label': checkpoint_label,
                'status': (
                    'succeeded' if completed.returncode == 0 else 'failed'
                ),
                'returncode': completed.returncode,
                'command': resolved_command,
                'stdout': completed.stdout,
                'stderr': completed.stderr,
            }
        )
        write_status(output_path, status)
        if completed.returncode != 0:
            break

    return status


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    plan_path = args.plan.resolve()
    plan = load_plan(plan_path)
    output_path = (
        args.output.resolve()
        if args.output is not None
        else plan_path.parent / 'lm_eval_harness_run_status.json'
    )
    status = run_plan(
        plan=plan,
        site_dir=None if args.site_dir is None else args.site_dir.resolve(),
        checkpoint_labels=args.checkpoint_labels,
        dry_run=bool(args.dry_run),
        output_path=output_path,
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
