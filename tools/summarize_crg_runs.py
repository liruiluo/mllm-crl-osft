from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_RUNS_ROOT = (
    REPO_ROOT.parents[1] / '运行产物' / '实验产物' / 'continual-reasoning-gym' / 'runs'
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description='Summarize prepared Continual Reasoning Gym runs.'
    )
    parser.add_argument(
        '--runs-root',
        type=Path,
        default=ARTIFACTS_RUNS_ROOT,
    )
    parser.add_argument(
        '--format',
        choices=['json', 'markdown'],
        default='json',
    )
    return parser


def load_json(path: Path) -> dict[str, object] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding='utf-8'))


def resolve_status(
    payload: dict[str, object] | None,
    *,
    default: str = 'prepared',
) -> str:
    if payload is None:
        return default
    return str(payload.get('status', default))


def resolve_eval_state(
    eval_manifest: dict[str, object] | None,
    eval_status: dict[str, object] | None,
) -> str:
    if eval_manifest is None:
        return 'not_configured'
    return resolve_status(eval_status)


def summarize_benchmark_fields(
    benchmark_summary: dict[str, object] | None,
) -> dict[str, object]:
    if benchmark_summary is None:
        return {}
    keys = (
        'R_ii',
        'ACC',
        'BWT',
        'FWT',
        'F_base',
        'BaseAvg',
        'BaseStage0Avg',
        'BaseRetention',
    )
    return {key: benchmark_summary.get(key) for key in keys}


def build_markdown_row(row: dict[str, object]) -> str:
    return (
        '| {method_id} | {experiment_name} | {source} | {train_status} | '
        '{eval_status} | {status} | {run_root} |'
    ).format(**row)


def summarize_run(manifest_path: Path) -> dict[str, object]:
    manifest = load_json(manifest_path)
    if manifest is None:
        raise FileNotFoundError(f'missing manifest: {manifest_path}')

    run_root = Path(str(manifest['run_root']))
    train_status = load_json(run_root / 'manifests' / 'run-status.json')
    eval_manifest = load_json(run_root / 'manifests' / 'eval.json')
    eval_status = load_json(run_root / 'manifests' / 'eval-status.json')
    benchmark_summary = load_json(
        run_root / 'metrics' / 'benchmark_summary.json'
    )
    train_state = resolve_status(train_status)
    eval_state = resolve_eval_state(eval_manifest, eval_status)
    overall_status = train_state
    if eval_manifest is not None:
        if eval_state in {'dry_run', 'running', 'failed', 'succeeded'}:
            overall_status = eval_state
        elif train_state == 'succeeded' and eval_state == 'prepared':
            overall_status = 'train_succeeded'
    summary = {
        'method_id': manifest['method_id'],
        'experiment_name': manifest['experiment_name'],
        'source': manifest.get('source', 'unknown'),
        'status': overall_status,
        'train_status': train_state,
        'eval_status': eval_state,
        'repo_root': manifest['repo_root'],
        'run_root': manifest['run_root'],
    }
    if train_status:
        for key in ('started_at', 'finished_at', 'returncode'):
            if key in train_status:
                summary[f'train_{key}'] = train_status[key]
    if eval_status:
        for key in ('started_at', 'finished_at', 'returncode'):
            if key in eval_status:
                summary[f'eval_{key}'] = eval_status[key]
    summary.update(summarize_benchmark_fields(benchmark_summary))
    return summary


def collect_runs(runs_root: Path) -> list[dict[str, object]]:
    manifests = sorted(runs_root.glob('*/*/manifests/launch.json'))
    return [summarize_run(path) for path in manifests]


def render_markdown(rows: list[dict[str, object]]) -> str:
    lines = [
        '| method | experiment | source | train | eval | overall | run_root |',
        '|---|---|---|---|---|---|---|',
    ]
    for row in rows:
        lines.append(build_markdown_row(row))
    return '\n'.join(lines)


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    rows = collect_runs(args.runs_root.resolve())
    if args.format == 'markdown':
        print(render_markdown(rows))
    else:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
