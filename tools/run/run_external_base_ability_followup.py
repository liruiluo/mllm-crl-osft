from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

UTC_TZ = timezone(timedelta(0))

try:
    from tools.bootstrap_repo import (
        REPO_ROOT,
        load_attr,
    )
except ModuleNotFoundError:  # pragma: no cover
    REPO_ROOT_FOR_BOOTSTRAP = Path(__file__).resolve().parents[2]
    repo_root_str = str(REPO_ROOT_FOR_BOOTSTRAP)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)
    from crg_repo_bootstrap_loader import load_bootstrap_attrs

    REPO_ROOT, load_attr = load_bootstrap_attrs(
        anchor_file=__file__,
        depth=2,
        names=('REPO_ROOT', 'load_attr',),
    )

finalize_eval_outputs = load_attr(
    'continual_reasoning_gym.orchestration.run_execution',
    'finalize_eval_outputs',
)
load_eval_manifest = load_attr(
    'continual_reasoning_gym.orchestration.run_execution',
    'load_eval_manifest',
)
remap_path_into_repo = load_attr(
    'continual_reasoning_gym.integration.runtime_paths',
    'remap_path_into_repo',
)
find_lm_eval_results_payload = load_attr(
    'continual_reasoning_gym.external_backends.lm_eval_harness',
    'find_lm_eval_results_payload',
)


@dataclass(frozen=True)
class FollowupStep:
    name: str
    status: str
    command: list[str] | None = None
    returncode: int | None = None
    details: dict[str, object] | None = None


@dataclass(frozen=True)
class FollowupPrereqs:
    eval_status_path: Path
    eval_manifest: dict[str, object]
    run_spec_path: Path
    plan_path: Path


def utc_now() -> str:
    return datetime.now(UTC_TZ).isoformat(timespec='seconds')


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Run the post-eval external base-ability followup for one '
            'prepared CRG run root.'
        )
    )
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument(
        '--wait-run-root',
        dest='wait_run_roots',
        type=Path,
        action='append',
        default=None,
        help=(
            'Require these sibling run roots to have succeeded eval-status '
            'before running the followup. Useful for host-level queue '
            'completion gates.'
        ),
    )
    parser.add_argument('--site-dir', type=Path, default=None)
    parser.add_argument(
        '--lm-eval-device',
        type=str,
        default=None,
        help='Override device passed to lm-eval plan refresh.',
    )
    parser.add_argument(
        '--lm-eval-env',
        dest='lm_eval_env_items',
        action='append',
        default=None,
        help='Extra env item for lm-eval plan refresh in KEY=VALUE form.',
    )
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--output', type=Path, default=None)
    return parser.parse_args(argv)


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )


def lock_path_for(run_root: Path) -> Path:
    return run_root / 'eval' / 'external_base_ability_followup.lock.json'


def pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def acquire_followup_lock(
    *,
    run_root: Path,
) -> tuple[dict[str, object] | None, dict[str, object] | None, Path]:
    lock_path = lock_path_for(run_root)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        'pid': os.getpid(),
        'hostname': socket.gethostname(),
        'started_at': utc_now(),
        'run_root': str(run_root),
    }
    while True:
        try:
            fd = os.open(
                lock_path,
                os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                0o644,
            )
        except FileExistsError:
            try:
                existing = load_json(lock_path)
            except (FileNotFoundError, json.JSONDecodeError):
                existing = {}
            existing_pid = existing.get('pid')
            if isinstance(existing_pid, int) and pid_is_alive(existing_pid):
                return None, existing, lock_path
            try:
                lock_path.unlink()
            except FileNotFoundError:
                pass
            continue
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            handle.write(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n')
        return metadata, None, lock_path


def release_followup_lock(
    *,
    lock_path: Path,
    metadata: dict[str, object] | None,
) -> None:
    if metadata is None or not lock_path.exists():
        return
    try:
        current = load_json(lock_path)
    except (FileNotFoundError, json.JSONDecodeError):
        current = {}
    if current.get('pid') != metadata.get('pid'):
        return
    try:
        lock_path.unlink()
    except FileNotFoundError:
        pass


def resolve_run_root(path: Path) -> Path:
    return remap_path_into_repo(path, repo_root=REPO_ROOT).resolve()


def status_path_for(run_root: Path, name: str) -> Path:
    return run_root / 'manifests' / name


def eval_status_succeeded(run_root: Path) -> bool:
    status_path = status_path_for(run_root, 'eval-status.json')
    if not status_path.is_file():
        return False
    payload = load_json(status_path)
    return payload.get('status') == 'succeeded'


def waiting_queue_roots(wait_run_roots: tuple[Path, ...]) -> list[str]:
    waiting = []
    for run_root in wait_run_roots:
        if eval_status_succeeded(run_root):
            continue
        waiting.append(str(run_root))
    return waiting


def extract_flag_value(
    command: list[str],
    flag: str,
) -> str | None:
    for index, item in enumerate(command[:-1]):
        if item == flag:
            return str(command[index + 1])
    return None


def build_checkpoint_eval_command(
    eval_manifest: dict[str, object],
    *,
    run_root: Path,
) -> list[str]:
    raw_command = [str(item) for item in eval_manifest['command']]
    method_id = str(eval_manifest['method_id'])
    repo_root = resolve_run_root(Path(str(eval_manifest['repo_root'])))
    exp_dir = resolve_run_root(Path(str(eval_manifest['exp_dir'])))
    raw_output_path = resolve_run_root(
        Path(str(eval_manifest['raw_output_path']))
    )
    base_ability_input = run_root / 'eval' / 'external_base_ability.json'
    command = [
        sys.executable,
        str(REPO_ROOT / 'tools' / 'eval' / 'evaluate_checkpoint_cl.py'),
        '--method',
        method_id,
        '--repo-root',
        str(repo_root),
        '--exp-dir',
        str(exp_dir),
        '--out',
        str(raw_output_path),
        '--base-ability-input',
        str(base_ability_input),
    ]
    rollout_utilization = extract_flag_value(
        raw_command,
        '--rollout-gpu-memory-utilization',
    )
    if rollout_utilization is not None:
        command.extend(
            [
                '--rollout-gpu-memory-utilization',
                rollout_utilization,
            ]
        )
    return command


def build_refresh_plan_command(
    prereqs: FollowupPrereqs,
    *,
    lm_eval_device: str | None,
    lm_eval_env_items: tuple[str, ...],
) -> list[str]:
    command = [
        sys.executable,
        str(
            REPO_ROOT
            / 'tools'
            / 'prepare'
            / 'prepare_lm_eval_harness_external_eval.py'
        ),
        '--run-spec',
        str(prereqs.run_spec_path),
    ]
    if lm_eval_device is not None:
        command.extend(['--device', lm_eval_device])
    for item in lm_eval_env_items:
        command.extend(['--env', item])
    return command


def followup_already_materialized(
    *,
    run_root: Path,
    eval_manifest: dict[str, object],
) -> bool:
    merged_input_path = run_root / 'eval' / 'external_base_ability.json'
    normalized_output_path = resolve_run_root(
        Path(str(eval_manifest['normalized_output_path']))
    )
    if not merged_input_path.is_file() or not normalized_output_path.is_file():
        return False
    normalized = load_json(normalized_output_path)
    return isinstance(normalized.get('base_ability'), dict)


def determine_missing_lm_eval_labels(
    plan: dict[str, object],
) -> list[str]:
    missing = []
    for checkpoint_plan in list(plan.get('checkpoint_plans', [])):
        if not bool(checkpoint_plan.get('runnable', False)):
            continue
        results_dir = checkpoint_plan.get('results_dir')
        if not isinstance(results_dir, str):
            raise ValueError('lm-eval checkpoint plan missing results_dir')
        try:
            find_lm_eval_results_payload(Path(results_dir))
        except (FileNotFoundError, ValueError):
            missing.append(str(checkpoint_plan['checkpoint_label']))
    return missing


def completed_step(
    name: str,
    *,
    command: list[str] | None = None,
    returncode: int | None = None,
    details: dict[str, object] | None = None,
) -> dict[str, object]:
    return asdict(
        FollowupStep(
            name=name,
            status='succeeded',
            command=command,
            returncode=returncode,
            details=details,
        )
    )


def skipped_step(
    name: str,
    *,
    details: dict[str, object] | None = None,
) -> dict[str, object]:
    return asdict(
        FollowupStep(
            name=name,
            status='skipped',
            details=details,
        )
    )


def failed_step(
    name: str,
    *,
    command: list[str],
    returncode: int,
    details: dict[str, object] | None = None,
) -> dict[str, object]:
    return asdict(
        FollowupStep(
            name=name,
            status='failed',
            command=command,
            returncode=returncode,
            details=details,
        )
    )


def dry_run_step(
    name: str,
    *,
    command: list[str],
    details: dict[str, object] | None = None,
) -> dict[str, object]:
    return asdict(
        FollowupStep(
            name=name,
            status='dry_run',
            command=command,
            returncode=0,
            details=details,
        )
    )


def run_command(
    *,
    name: str,
    command: list[str],
    cwd: Path,
    dry_run: bool,
) -> dict[str, object]:
    if dry_run:
        return dry_run_step(name, command=command)
    completed = subprocess.run(
        command,
        cwd=cwd,
        check=False,
        text=True,
        capture_output=True,
    )
    details = {
        'stdout': completed.stdout,
        'stderr': completed.stderr,
    }
    if completed.returncode != 0:
        return failed_step(
            name,
            command=command,
            returncode=completed.returncode,
            details=details,
        )
    return completed_step(
        name,
        command=command,
        returncode=completed.returncode,
        details=details,
    )


def build_followup_status(
    *,
    run_root: Path,
    output_path: Path,
    wait_run_roots: tuple[Path, ...],
    site_dir: Path | None,
    dry_run: bool,
) -> dict[str, object]:
    return {
        'run_root': str(run_root),
        'wait_run_roots': [str(path) for path in wait_run_roots],
        'site_dir': None if site_dir is None else str(site_dir),
        'started_at': utc_now(),
        'status': 'running',
        'dry_run': dry_run,
        'steps': [],
        'output_path': str(output_path),
    }


def finish_status(
    status: dict[str, object],
    *,
    output_path: Path,
    status_name: str,
    **extra: object,
) -> dict[str, object]:
    status.update(
        {
            'status': status_name,
            'finished_at': utc_now(),
            **extra,
        }
    )
    write_json(output_path, status)
    return status


def record_step(
    status: dict[str, object],
    *,
    output_path: Path,
    step: dict[str, object],
) -> dict[str, object]:
    status['steps'].append(step)
    write_json(output_path, status)
    return step


def resolve_followup_prereqs(
    *,
    run_root: Path,
    wait_run_roots: tuple[Path, ...],
    output_path: Path,
    status: dict[str, object],
) -> FollowupPrereqs | None:
    waiting = waiting_queue_roots(wait_run_roots)
    if waiting:
        finish_status(
            status,
            output_path=output_path,
            status_name='waiting_group',
            waiting_for_run_roots=waiting,
        )
        return None

    eval_status_path = status_path_for(run_root, 'eval-status.json')
    if not eval_status_path.is_file():
        finish_status(
            status,
            output_path=output_path,
            status_name='waiting_eval',
            reason=f'missing eval status: {eval_status_path}',
        )
        return None

    eval_status = load_json(eval_status_path)
    if eval_status.get('status') != 'succeeded':
        finish_status(
            status,
            output_path=output_path,
            status_name='waiting_eval',
            reason=(
                'eval not succeeded: '
                f"{eval_status.get('status')}"
            ),
        )
        return None

    eval_manifest_path = run_root / 'manifests' / 'eval.json'
    eval_manifest = load_eval_manifest(eval_manifest_path)
    if followup_already_materialized(
        run_root=run_root,
        eval_manifest=eval_manifest,
    ):
        finish_status(
            status,
            output_path=output_path,
            status_name='already_done',
        )
        return None

    run_spec_path = run_root / 'eval' / 'external_base_ability_run_spec.json'
    plan_path = run_root / 'eval' / 'lm_eval_harness_plan.json'
    if not run_spec_path.is_file() or not plan_path.is_file():
        finish_status(
            status,
            output_path=output_path,
            status_name='waiting_sidecars',
            reason=(
                'missing external base-ability sidecars: '
                f'run_spec={run_spec_path.is_file()} '
                f'plan={plan_path.is_file()}'
            ),
        )
        return None

    return FollowupPrereqs(
        eval_status_path=eval_status_path,
        eval_manifest=eval_manifest,
        run_spec_path=run_spec_path,
        plan_path=plan_path,
    )


def run_or_stop(
    *,
    status: dict[str, object],
    output_path: Path,
    name: str,
    command: list[str],
    cwd: Path,
    dry_run: bool,
) -> bool:
    step = record_step(
        status,
        output_path=output_path,
        step=run_command(
            name=name,
            command=command,
            cwd=cwd,
            dry_run=dry_run,
        ),
    )
    if step['status'] != 'failed':
        return True
    finish_status(
        status,
        output_path=output_path,
        status_name='failed',
    )
    return False


def run_followup(
    *,
    run_root: Path,
    wait_run_roots: tuple[Path, ...],
    site_dir: Path | None,
    lm_eval_device: str | None,
    lm_eval_env_items: tuple[str, ...],
    dry_run: bool,
    output_path: Path,
) -> dict[str, object]:
    run_root = resolve_run_root(run_root)
    wait_run_roots = tuple(resolve_run_root(path) for path in wait_run_roots)
    lock_metadata, existing_lock, lock_path = acquire_followup_lock(
        run_root=run_root,
    )
    if existing_lock is not None:
        return {
            'run_root': str(run_root),
            'status': 'already_running',
            'lock_path': str(lock_path),
            'existing_lock': existing_lock,
        }

    try:
        status = build_followup_status(
            run_root=run_root,
            output_path=output_path,
            wait_run_roots=wait_run_roots,
            site_dir=site_dir,
            dry_run=dry_run,
        )
        write_json(output_path, status)
        prereqs = resolve_followup_prereqs(
            run_root=run_root,
            wait_run_roots=wait_run_roots,
            output_path=output_path,
            status=status,
        )
        if prereqs is None:
            return status

        cwd = REPO_ROOT
        proceed = True
        exports_command = [
            sys.executable,
            str(
                REPO_ROOT
                / 'tools'
                / 'run'
                / 'run_external_checkpoint_exports.py'
            ),
            '--plan',
            str(prereqs.plan_path),
        ]
        proceed = run_or_stop(
            status=status,
            output_path=output_path,
            name='exports',
            command=exports_command,
            cwd=cwd,
            dry_run=dry_run,
        )

        if proceed:
            refresh_plan_command = build_refresh_plan_command(
                prereqs,
                lm_eval_device=lm_eval_device,
                lm_eval_env_items=lm_eval_env_items,
            )
            proceed = run_or_stop(
                status=status,
                output_path=output_path,
                name='refresh_plan',
                command=refresh_plan_command,
                cwd=cwd,
                dry_run=dry_run,
            )

        if proceed:
            current_plan = load_json(prereqs.plan_path)
            missing_labels = determine_missing_lm_eval_labels(current_plan)
            if missing_labels:
                lm_eval_command = [
                    sys.executable,
                    str(
                        REPO_ROOT
                        / 'tools'
                        / 'run'
                        / 'run_lm_eval_harness_external_eval.py'
                    ),
                    '--plan',
                    str(prereqs.plan_path),
                ]
                if site_dir is not None:
                    lm_eval_command.extend(['--site-dir', str(site_dir)])
                for checkpoint_label in missing_labels:
                    lm_eval_command.extend(
                        ['--checkpoint-label', checkpoint_label]
                    )
                proceed = run_or_stop(
                    status=status,
                    output_path=output_path,
                    name='lm_eval',
                    command=lm_eval_command,
                    cwd=cwd,
                    dry_run=dry_run,
                )
            else:
                record_step(
                    status,
                    output_path=output_path,
                    step=skipped_step(
                        'lm_eval',
                        details={
                            'reason': (
                                'all runnable checkpoint results already exist'
                            )
                        },
                    ),
                )

        if proceed:
            checkpoint_scores_output = (
                run_root / 'eval' / 'external_checkpoint_scores.json'
            )
            materialize_command = [
                sys.executable,
                str(
                    REPO_ROOT
                    / 'tools'
                    / 'metrics'
                    / 'materialize_lm_eval_harness_external_base_ability.py'
                ),
                '--run-spec',
                str(prereqs.run_spec_path),
                '--checkpoint-scores-output',
                str(checkpoint_scores_output),
            ]
            proceed = run_or_stop(
                status=status,
                output_path=output_path,
                name='materialize',
                command=materialize_command,
                cwd=cwd,
                dry_run=dry_run,
            )

        if proceed:
            checkpoint_eval_command = build_checkpoint_eval_command(
                prereqs.eval_manifest,
                run_root=run_root,
            )
            proceed = run_or_stop(
                status=status,
                output_path=output_path,
                name='checkpoint_eval_with_base_ability',
                command=checkpoint_eval_command,
                cwd=cwd,
                dry_run=dry_run,
            )

        if proceed:
            if dry_run:
                finalize_step = dry_run_step(
                    'finalize_eval_outputs',
                    command=['python', '-c', 'finalize_eval_outputs(...)'],
                )
            else:
                finalize_eval_outputs(
                    prereqs.eval_manifest,
                    prereqs.eval_status_path,
                )
                finalize_step = completed_step('finalize_eval_outputs')
            record_step(status, output_path=output_path, step=finalize_step)
            return finish_status(
                status,
                output_path=output_path,
                status_name='succeeded',
            )
        return finish_status(
            status,
            output_path=output_path,
            status_name='failed',
        )
    finally:
        release_followup_lock(
            lock_path=lock_path,
            metadata=lock_metadata,
        )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_root = args.run_root.resolve()
    output_path = (
        args.output.resolve()
        if args.output is not None
        else run_root / 'eval' / 'external_base_ability_followup_status.json'
    )
    status = run_followup(
        run_root=run_root,
        wait_run_roots=tuple(args.wait_run_roots or []),
        site_dir=None if args.site_dir is None else args.site_dir.resolve(),
        lm_eval_device=args.lm_eval_device,
        lm_eval_env_items=tuple(args.lm_eval_env_items or ()),
        dry_run=bool(args.dry_run),
        output_path=output_path,
    )
    print(json.dumps(status, ensure_ascii=False))
    return 1 if status['status'] == 'failed' else 0


if __name__ == '__main__':
    raise SystemExit(main())
