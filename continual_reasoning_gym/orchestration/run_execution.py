from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from continual_reasoning_gym.evaluation import write_normalized_outputs
from continual_reasoning_gym.integration.runtime_paths import remap_path_into_repo

if TYPE_CHECKING:
    import argparse

UTC_TZ = timezone(timedelta(0))


def utc_now() -> str:
    return datetime.now(UTC_TZ).isoformat()


def current_benchmark_root() -> Path:
    return Path(__file__).resolve().parents[2]


def build_runtime_pythonpath(repo_root: Path) -> str:
    workspace_root = repo_root.parent
    entries: list[str] = []
    for candidate in (
        repo_root,
        workspace_root / 'mllm-crl',
        workspace_root / 'verl',
        workspace_root / 'mllm-crl' / 'verl',
        workspace_root / 'mini_trainer' / 'src',
        Path('/workspace/verl'),
        Path('/verl'),
    ):
        if not candidate.exists():
            continue
        candidate_text = str(candidate.resolve())
        if candidate_text not in entries:
            entries.append(candidate_text)

    existing_pythonpath = os.environ.get('PYTHONPATH')
    if existing_pythonpath:
        for entry in existing_pythonpath.split(os.pathsep):
            if entry and entry not in entries:
                entries.append(entry)
    return os.pathsep.join(entries)


def deterministic_master_port(
    *,
    run_root: Path,
    stage: str,
) -> str:
    seed = f'{run_root.resolve()}::{stage}'
    digest = hashlib.sha1(seed.encode('utf-8')).hexdigest()
    return str(20000 + (int(digest[:8], 16) % 20000))


def build_stage_env(
    *,
    manifest: dict[str, object],
    repo_root: Path,
    run_root: Path,
    stage: str,
) -> dict[str, str]:
    env = os.environ.copy()
    env['PYTHONPATH'] = build_runtime_pythonpath(repo_root)
    env.setdefault(
        'MASTER_PORT',
        deterministic_master_port(run_root=run_root, stage=stage),
    )

    workspace_root = repo_root.parent
    candidate_env_paths = {
        'MLLM_CRL_UPSTREAM_ROOT': (
            workspace_root / 'mllm-crl',
            repo_root,
            current_benchmark_root(),
        ),
        'VERL_UPSTREAM_ROOT': (
            workspace_root / 'verl',
            Path('/workspace/verl'),
            workspace_root / 'mllm-crl' / 'verl',
            Path('/verl'),
        ),
        'MINI_TRAINER_SRC_ROOT': (
            workspace_root / 'mini_trainer' / 'src',
        ),
    }
    for env_name, candidates in candidate_env_paths.items():
        if env.get(env_name):
            continue
        for candidate in candidates:
            if candidate.exists():
                env[env_name] = str(candidate.resolve())
                break

    eval_kind = manifest.get('eval_kind')
    if (
        stage == 'eval'
        and eval_kind == 'checkpoint_cl_local'
        and 'RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO' not in env
    ):
        env['RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO'] = '0'
    return env


def resolve_manifest_path(args: argparse.Namespace, stage: str) -> Path:
    if stage == 'all':
        raise ValueError(
            'stage=all must resolve a train/eval manifest pair, not a '
            'single manifest path'
        )
    benchmark_root = current_benchmark_root()
    if bool(args.run_root) == bool(args.manifest):
        raise ValueError('exactly one of --run-root or --manifest is required')
    if args.manifest is not None:
        manifest_path = remap_path_into_repo(
            Path(args.manifest),
            repo_root=benchmark_root,
        )
        expected_name = 'launch.json' if stage == 'train' else 'eval.json'
        opposite_name = 'eval.json' if stage == 'train' else 'launch.json'
        if manifest_path.name == opposite_name:
            raise ValueError(
                f'stage={stage!r} expects {expected_name}, got '
                f'{manifest_path.name}'
            )
        return manifest_path
    manifest_name = 'launch.json' if stage == 'train' else 'eval.json'
    run_root = remap_path_into_repo(
        Path(args.run_root),
        repo_root=benchmark_root,
    )
    return (run_root / 'manifests' / manifest_name).resolve()


def resolve_manifest_pair(args: argparse.Namespace) -> tuple[Path, Path]:
    benchmark_root = current_benchmark_root()
    if bool(args.run_root) == bool(args.manifest):
        raise ValueError('exactly one of --run-root or --manifest is required')
    if args.manifest is not None:
        manifest_path = remap_path_into_repo(
            Path(args.manifest),
            repo_root=benchmark_root,
        )
        manifest_dir = manifest_path.parent
    else:
        run_root = remap_path_into_repo(
            Path(args.run_root),
            repo_root=benchmark_root,
        )
        manifest_dir = run_root / 'manifests'
    return (
        (manifest_dir / 'launch.json').resolve(),
        (manifest_dir / 'eval.json').resolve(),
    )


def load_manifest(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(f'missing manifest: {path}')
    payload = json.loads(path.read_text(encoding='utf-8'))
    required_keys = {
        'method_id',
        'experiment_name',
        'repo_root',
        'run_root',
        'command',
        'shell_command',
    }
    missing = sorted(required_keys.difference(payload))
    if missing:
        raise ValueError(f'manifest missing keys: {missing}')
    return payload


def load_train_manifest(path: Path) -> dict[str, object]:
    payload = load_manifest(path)
    if 'eval_kind' in payload and 'python_module' not in payload:
        raise ValueError(
            f'train stage received an eval manifest: {path}'
        )
    return payload


def load_eval_manifest(path: Path) -> dict[str, object]:
    payload = load_manifest(path)
    required_keys = {
        'eval_kind',
        'exp_dir',
        'raw_output_path',
        'normalized_output_path',
        'summary_output_path',
    }
    missing = sorted(required_keys.difference(payload))
    if missing:
        raise ValueError(
            f'eval manifest missing keys: {missing}'
        )
    return payload


def validate_manifest_pair(
    train_manifest: dict[str, object],
    eval_manifest: dict[str, object],
) -> None:
    for key in ('method_id', 'experiment_name'):
        if train_manifest[key] != eval_manifest[key]:
            raise ValueError(
                'train/eval manifest mismatch for '
                f'{key}: {train_manifest[key]!r} != {eval_manifest[key]!r}'
            )
    for key in ('repo_root', 'run_root'):
        train_path = Path(str(train_manifest[key])).resolve()
        eval_path = Path(str(eval_manifest[key])).resolve()
        if train_path != eval_path:
            raise ValueError(
                'train/eval manifest mismatch for '
                f'{key}: {train_path} != {eval_path}'
            )


def write_status(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )


def stream_process(
    command: list[str],
    *,
    cwd: Path,
    combined_log_path: Path,
    env: dict[str, str] | None = None,
) -> int:
    combined_log_path.parent.mkdir(parents=True, exist_ok=True)
    with combined_log_path.open('w', encoding='utf-8') as log_file:
        process = subprocess.Popen(
            command,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            log_file.write(line)
        return process.wait()


def ensure_symlink(link_path: Path, target: Path) -> None:
    if link_path.is_symlink():
        if link_path.resolve() == target.resolve():
            return
        link_path.unlink()
    elif link_path.exists():
        raise FileExistsError(
            'path already exists and is not a symlink: '
            f'{link_path}'
        )
    link_path.symlink_to(target, target_is_directory=target.is_dir())


def prepare_eval_exp_dir(run_root: Path, exp_dir: Path) -> None:
    checkpoints_dir = run_root / 'checkpoints'
    hydra_dir = run_root / 'hydra' / '.hydra'
    if not checkpoints_dir.is_dir():
        raise FileNotFoundError(
            f'missing checkpoints dir for eval: {checkpoints_dir}'
        )
    if not hydra_dir.is_dir():
        raise FileNotFoundError(f'missing hydra dir for eval: {hydra_dir}')

    if exp_dir.resolve() == checkpoints_dir.resolve():
        return

    exp_dir.mkdir(parents=True, exist_ok=True)
    ensure_symlink(exp_dir / '.hydra', hydra_dir)

    checkpoint_names = {
        path.name
        for path in checkpoints_dir.glob('global_step_*')
        if path.is_dir()
    }
    if not checkpoint_names:
        raise FileNotFoundError(
            f'no global_step_* checkpoints found for eval: {checkpoints_dir}'
        )
    for stale_path in exp_dir.glob('global_step_*'):
        if stale_path.name in checkpoint_names:
            continue
        if not stale_path.is_symlink():
            raise FileExistsError(
                'unexpected non-symlink checkpoint path in eval exp dir: '
                f'{stale_path}'
            )
        stale_path.unlink()

    for checkpoint_name in sorted(checkpoint_names):
        ensure_symlink(
            exp_dir / checkpoint_name,
            checkpoints_dir / checkpoint_name,
        )

    latest_checkpoint = checkpoints_dir / 'latest_checkpointed_iteration.txt'
    latest_link = exp_dir / 'latest_checkpointed_iteration.txt'
    if latest_checkpoint.is_file():
        ensure_symlink(latest_link, latest_checkpoint)
    elif latest_link.is_symlink():
        latest_link.unlink()


def print_command(payload: dict[str, object]) -> None:
    print(payload['shell_command'])


def run_stage(
    manifest: dict[str, object],
    *,
    repo_root: Path,
    run_root: Path,
    status_path: Path,
    log_path: Path,
    dry_run: bool,
    stage: str,
) -> int:
    command = [str(part) for part in manifest['command']]
    env = build_stage_env(
        manifest=manifest,
        repo_root=repo_root,
        run_root=run_root,
        stage=stage,
    )
    base_status = {
        'method_id': manifest['method_id'],
        'experiment_name': manifest['experiment_name'],
        'repo_root': str(repo_root),
        'run_root': str(run_root),
        'command': command,
        'shell_command': manifest['shell_command'],
        'master_port': env.get('MASTER_PORT'),
    }

    if dry_run:
        payload = {
            **base_status,
            'status': 'dry_run',
            'checked_at': utc_now(),
        }
        write_status(status_path, payload)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    running_status = {
        **base_status,
        'status': 'running',
        'started_at': utc_now(),
        'combined_log': str(log_path),
    }
    write_status(status_path, running_status)

    return_code = stream_process(
        command,
        cwd=repo_root,
        combined_log_path=log_path,
        env=env,
    )
    final_status = {
        **base_status,
        'status': 'succeeded' if return_code == 0 else 'failed',
        'started_at': running_status['started_at'],
        'finished_at': utc_now(),
        'returncode': return_code,
        'combined_log': str(log_path),
    }
    write_status(status_path, final_status)
    print(json.dumps(final_status, ensure_ascii=False, indent=2))
    return return_code


def finalize_eval_outputs(
    manifest: dict[str, object],
    status_path: Path,
) -> None:
    raw_payload = json.loads(
        Path(str(manifest['raw_output_path'])).read_text(encoding='utf-8')
    )
    normalized = write_normalized_outputs(
        str(manifest['method_id']),
        raw_payload,
        normalized_output_path=Path(
            str(manifest['normalized_output_path'])
        ).resolve(),
        summary_output_path=Path(str(manifest['summary_output_path'])).resolve(),
    )
    status_payload = load_manifest(status_path)
    status_payload.update(
        {
            'normalized_output_path': str(
                Path(str(manifest['normalized_output_path'])).resolve()
            ),
            'summary_output_path': str(
                Path(str(manifest['summary_output_path'])).resolve()
            ),
            'summary': normalized['summary'],
        }
    )
    write_status(status_path, status_payload)


def validate_repo_root_exists(repo_root: Path, *, stage: str) -> None:
    if repo_root.is_dir():
        return
    raise FileNotFoundError(
        f'missing repo_root from {stage} manifest: {repo_root}'
    )


def run_all_stages(args: argparse.Namespace) -> int:
    train_manifest_path, eval_manifest_path = resolve_manifest_pair(args)
    train_manifest = load_train_manifest(train_manifest_path)
    eval_manifest = load_eval_manifest(eval_manifest_path)
    validate_manifest_pair(train_manifest, eval_manifest)
    if args.print_command_only:
        print_command(train_manifest)
        print_command(eval_manifest)
        return 0

    train_repo_root = Path(str(train_manifest['repo_root'])).resolve()
    train_run_root = Path(str(train_manifest['run_root'])).resolve()
    validate_repo_root_exists(train_repo_root, stage='train')

    train_return_code = run_stage(
        train_manifest,
        repo_root=train_repo_root,
        run_root=train_run_root,
        status_path=train_run_root / 'manifests' / 'run-status.json',
        log_path=train_run_root / 'logs' / 'run.log',
        dry_run=args.dry_run,
        stage='train',
    )
    if train_return_code != 0:
        return train_return_code

    eval_repo_root = Path(str(eval_manifest['repo_root'])).resolve()
    eval_run_root = Path(str(eval_manifest['run_root'])).resolve()
    validate_repo_root_exists(eval_repo_root, stage='eval')
    if not args.dry_run:
        prepare_eval_exp_dir(
            eval_run_root,
            Path(str(eval_manifest['exp_dir'])).resolve(),
        )
    eval_status_path = eval_run_root / 'manifests' / 'eval-status.json'
    eval_return_code = run_stage(
        eval_manifest,
        repo_root=eval_repo_root,
        run_root=eval_run_root,
        status_path=eval_status_path,
        log_path=eval_run_root / 'logs' / 'eval.log',
        dry_run=args.dry_run,
        stage='eval',
    )
    if eval_return_code == 0 and not args.dry_run:
        finalize_eval_outputs(eval_manifest, eval_status_path)
    return eval_return_code


def run_single_stage(args: argparse.Namespace) -> int:
    if args.stage == 'train':
        manifest = load_train_manifest(resolve_manifest_path(args, 'train'))
    else:
        manifest = load_eval_manifest(resolve_manifest_path(args, 'eval'))
    repo_root = Path(str(manifest['repo_root'])).resolve()
    run_root = Path(str(manifest['run_root'])).resolve()
    validate_repo_root_exists(repo_root, stage=args.stage)

    if args.print_command_only:
        print_command(manifest)
        return 0

    if args.stage == 'eval' and not args.dry_run:
        prepare_eval_exp_dir(
            run_root,
            Path(str(manifest['exp_dir'])).resolve(),
        )

    status_name = (
        'run-status.json'
        if args.stage == 'train'
        else 'eval-status.json'
    )
    log_name = 'run.log' if args.stage == 'train' else 'eval.log'
    status_path = run_root / 'manifests' / status_name
    return_code = run_stage(
        manifest,
        repo_root=repo_root,
        run_root=run_root,
        status_path=status_path,
        log_path=run_root / 'logs' / log_name,
        dry_run=args.dry_run,
        stage=args.stage,
    )
    if args.stage == 'eval' and return_code == 0 and not args.dry_run:
        finalize_eval_outputs(manifest, status_path)
    return return_code


def run_prepared_experiment(args: argparse.Namespace) -> int:
    if args.stage == 'all':
        return run_all_stages(args)
    return run_single_stage(args)
