from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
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


def extract_flag_value(command: list[str], flag: str) -> str | None:
    for index, item in enumerate(command[:-1]):
        if item == flag:
            return str(command[index + 1])
    return None


def replace_flag_value(
    command: list[str],
    flag: str,
    value: str,
) -> list[str]:
    updated = list(command)
    for index, item in enumerate(updated[:-1]):
        if item == flag:
            updated[index + 1] = value
            return updated
    raise ValueError(f'missing flag in lm-eval command: {flag}')


def split_lm_eval_command_by_task(
    command: list[str],
) -> list[tuple[str, list[str], Path]]:
    tasks_value = extract_flag_value(command, '--tasks')
    output_path = extract_flag_value(command, '--output_path')
    if tasks_value is None or output_path is None:
        return [('all', command, Path(output_path or '.'))]
    task_names = [task.strip() for task in tasks_value.split(',') if task.strip()]
    if len(task_names) <= 1:
        return [(task_names[0] if task_names else 'all', command, Path(output_path))]
    base_output_path = Path(output_path)
    split_commands: list[tuple[str, list[str], Path]] = []
    for task_name in task_names:
        task_output_path = base_output_path / task_name
        task_command = replace_flag_value(command, '--tasks', task_name)
        task_command = replace_flag_value(
            task_command,
            '--output_path',
            str(task_output_path),
        )
        split_commands.append((task_name, task_command, task_output_path))
    return sort_split_commands_by_expected_cost(split_commands)


def task_expected_cost_key(task_name: str) -> tuple[int, int, str]:
    normalized = task_name.strip().lower()
    explicit_order = {
        'hellaswag': (0, 0),
        'winogrande': (0, 1),
        'truthfulqa_mc2': (0, 2),
        'mmlu': (0, 3),
        'ifeval': (1, 0),
        'humaneval': (1, 1),
    }
    if normalized in explicit_order:
        phase, order = explicit_order[normalized]
        return (phase, order, normalized)
    generation_like = {
        'ifeval',
        'humaneval',
    }
    return (1 if normalized in generation_like else 0, 99, normalized)


def sort_split_commands_by_expected_cost(
    split_commands: list[tuple[str, list[str], Path]],
) -> list[tuple[str, list[str], Path]]:
    return sorted(
        split_commands,
        key=lambda item: task_expected_cost_key(item[0]),
    )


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
                    'task_commands': [
                        {
                            'task': task_name,
                            'command': task_command,
                            'output_path': str(task_output_path),
                        }
                        for task_name, task_command, task_output_path in split_lm_eval_command_by_task(
                            resolved_command
                        )
                    ],
                }
            )
            write_status(output_path, status)
            continue

        statuses.append(
            {
                'checkpoint_label': checkpoint_label,
                'status': 'running',
                'command': resolved_command,
                'task_statuses': [],
            }
        )
        write_status(output_path, status)
        task_statuses: list[dict[str, object]] = []
        completed: subprocess.CompletedProcess[str] | None = None
        failed_task: dict[str, object] | None = None
        split_commands = split_lm_eval_command_by_task(resolved_command)
        for task_name, task_command, task_output_path in split_commands:
            if (task_output_path / 'results.json').is_file():
                task_statuses.append(
                    {
                        'task': task_name,
                        'status': 'already_exists',
                        'command': task_command,
                        'output_path': str(task_output_path),
                    }
                )
                statuses[-1]['task_statuses'] = task_statuses
                write_status(output_path, status)
                continue
            task_output_path.parent.mkdir(parents=True, exist_ok=True)
            active_task_state = {
                'task': task_name,
                'status': 'running',
                'command': task_command,
                'output_path': str(task_output_path),
                'started_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
            }
            task_statuses.append(active_task_state)
            statuses[-1]['task_statuses'] = task_statuses
            statuses[-1]['active_task'] = task_name
            write_status(output_path, status)
            started_at = time.monotonic()
            completed = subprocess.run(
                task_command,
                env=env,
                check=False,
                text=True,
                capture_output=True,
            )
            task_state = {
                'task': task_name,
                'status': (
                    'succeeded' if completed.returncode == 0 else 'failed'
                ),
                'returncode': completed.returncode,
                'command': task_command,
                'output_path': str(task_output_path),
                'started_at': active_task_state['started_at'],
                'finished_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
                'elapsed_seconds': round(time.monotonic() - started_at, 3),
                'stdout': completed.stdout,
                'stderr': completed.stderr,
            }
            task_statuses[-1] = task_state
            statuses[-1]['task_statuses'] = task_statuses
            statuses[-1].pop('active_task', None)
            write_status(output_path, status)
            if completed.returncode != 0:
                failed_task = task_state
                break

        final_returncode = (
            failed_task['returncode']
            if failed_task is not None
            else 0
        )
        final_stdout = (
            failed_task['stdout']
            if failed_task is not None
            else (
                completed.stdout
                if completed is not None
                else ''
            )
        )
        final_stderr = (
            failed_task['stderr']
            if failed_task is not None
            else (
                completed.stderr
                if completed is not None
                else ''
            )
        )
        statuses[-1] = {
            'checkpoint_label': checkpoint_label,
            'status': 'failed' if failed_task is not None else 'succeeded',
            'returncode': final_returncode,
            'command': resolved_command,
            'task_statuses': task_statuses,
            'stdout': final_stdout,
            'stderr': final_stderr,
        }
        write_status(output_path, status)
        if failed_task is not None:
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
