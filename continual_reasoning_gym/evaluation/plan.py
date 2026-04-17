from __future__ import annotations

import json
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path

from continual_reasoning_gym.base_ability import (
    build_external_base_ability_template,
)
from continual_reasoning_gym.core.methods import method_spec_map


def extract_launch_override_value(
    launch_manifest: dict[str, object],
    key: str,
) -> str | None:
    prefix = f'{key}='
    hydra_overrides = launch_manifest.get('hydra_overrides', [])
    if isinstance(hydra_overrides, list):
        for item in reversed(hydra_overrides):
            if isinstance(item, str) and item.startswith(prefix):
                return item.removeprefix(prefix)

    command = launch_manifest.get('command', [])
    if isinstance(command, list):
        for item in reversed(command):
            if isinstance(item, str) and item.startswith(prefix):
                return item.removeprefix(prefix)
    return None


def load_launch_manifest_context(
    run_root: Path,
) -> tuple[
    dict[str, object] | None,
    dict[str, object] | None,
    dict[str, object] | None,
    str | None,
]:
    launch_manifest_path = run_root / 'manifests' / 'launch.json'
    if not launch_manifest_path.is_file():
        return None, None, None, None

    launch_manifest = json.loads(
        launch_manifest_path.read_text(encoding='utf-8')
    )
    base_ability = (
        launch_manifest['base_ability']
        if isinstance(launch_manifest.get('base_ability'), dict)
        else None
    )
    protocol_reference = (
        launch_manifest['protocol_reference']
        if isinstance(launch_manifest.get('protocol_reference'), dict)
        else None
    )
    runtime_context = (
        launch_manifest['runtime_context']
        if isinstance(launch_manifest.get('runtime_context'), dict)
        else None
    )
    rollout_gpu_memory_utilization = extract_launch_override_value(
        launch_manifest,
        'actor_rollout_ref.rollout.gpu_memory_utilization',
    )
    return (
        base_ability,
        protocol_reference,
        runtime_context,
        rollout_gpu_memory_utilization,
    )


def build_osft_eval_command(
    *,
    repo_root: Path,
    exp_dir: Path,
    run_root: Path,
) -> list[str]:
    benchmark_root = Path(__file__).resolve().parents[2]
    return [
        sys.executable,
        str(
            benchmark_root
            / 'tools'
            / 'eval'
            / 'evaluate_osft_offline.py'
        ),
        '--repo-root',
        str(repo_root),
        '--exp-dir',
        str(exp_dir),
        '--output',
        str(run_root / 'eval' / 'osft_raw_cl_eval.json'),
        '--final-row-output',
        str(run_root / 'eval' / 'osft_final_row.json'),
        '--train-log',
        str(run_root / 'logs' / 'run.log'),
    ]


def build_checkpoint_eval_command(
    *,
    method_id: str,
    repo_root: Path,
    exp_dir: Path,
    raw_output_path: Path,
    base_ability: dict[str, object] | None,
    rollout_gpu_memory_utilization: str | None,
) -> tuple[list[str], Path | None, Path | None]:
    benchmark_root = Path(__file__).resolve().parents[2]
    command = [
        sys.executable,
        str(
            benchmark_root
            / 'tools'
            / 'eval'
            / 'evaluate_checkpoint_cl.py'
        ),
        '--method',
        method_id,
        '--repo-root',
        str(repo_root),
        '--exp-dir',
        str(exp_dir),
        '--out',
        str(raw_output_path),
    ]
    base_ability_input_path = None
    base_ability_template_path = None
    if isinstance(base_ability, dict) and bool(
        base_ability.get('enabled', False)
    ):
        base_ability_input_path = (
            raw_output_path.parent / 'external_base_ability.json'
        )
        base_ability_template_path = (
            raw_output_path.parent / 'external_base_ability.template.json'
        )
        if base_ability_input_path.exists():
            command.extend(
                [
                    '--base-ability-input',
                    str(base_ability_input_path),
                ]
            )
    if rollout_gpu_memory_utilization is not None:
        command.extend(
            [
                '--rollout-gpu-memory-utilization',
                str(rollout_gpu_memory_utilization),
            ]
        )
    elif method_id == 'splitlora':
        command.extend(
            [
                '--rollout-gpu-memory-utilization',
                '0.35',
            ]
        )
    return command, base_ability_input_path, base_ability_template_path


@dataclass(frozen=True)
class EvalPlan:
    method_id: str
    experiment_name: str
    repo_root: Path
    run_root: Path
    exp_dir: Path
    raw_output_path: Path
    normalized_output_path: Path
    summary_output_path: Path
    command: list[str]
    eval_kind: str
    source: str
    base_ability: dict[str, object] | None = None
    protocol_reference: dict[str, object] | None = None
    runtime_context: dict[str, object] | None = None
    base_ability_input_path: Path | None = None
    base_ability_template_path: Path | None = None

    def shell_command(self) -> str:
        return shlex.join(self.command)

    def manifest(self) -> dict[str, object]:
        return {
            'method_id': self.method_id,
            'experiment_name': self.experiment_name,
            'repo_root': str(self.repo_root),
            'run_root': str(self.run_root),
            'exp_dir': str(self.exp_dir),
            'raw_output_path': str(self.raw_output_path),
            'normalized_output_path': str(self.normalized_output_path),
            'summary_output_path': str(self.summary_output_path),
            'eval_kind': self.eval_kind,
            'source': self.source,
            'base_ability': self.base_ability,
            'protocol_reference': self.protocol_reference,
            'runtime_context': self.runtime_context,
            'base_ability_input_path': (
                None
                if self.base_ability_input_path is None
                else str(self.base_ability_input_path)
            ),
            'base_ability_template_path': (
                None
                if self.base_ability_template_path is None
                else str(self.base_ability_template_path)
            ),
            'command': self.command,
            'shell_command': self.shell_command(),
        }


def plan_eval(
    method_id: str,
    experiment_name: str,
    *,
    repo_root: Path,
    run_root: Path,
    source: str,
) -> EvalPlan | None:
    spec = method_spec_map()[method_id]
    if spec.eval_kind is None:
        return None

    if spec.eval_kind == 'osft_offline_hf':
        exp_dir = run_root / 'checkpoints'
    else:
        exp_dir = run_root / 'eval' / 'upstream_exp'
    raw_output_path = run_root / 'eval' / f'{method_id}_raw_cl_eval.json'
    normalized_output_path = run_root / 'metrics' / 'benchmark_result.json'
    summary_output_path = run_root / 'metrics' / 'benchmark_summary.json'
    (
        base_ability,
        protocol_reference,
        runtime_context,
        rollout_gpu_memory_utilization,
    ) = load_launch_manifest_context(run_root)
    base_ability_input_path = None
    base_ability_template_path = None

    if spec.eval_kind == 'osft_offline_hf':
        command = build_osft_eval_command(
            repo_root=repo_root,
            exp_dir=exp_dir,
            run_root=run_root,
        )
    elif spec.eval_kind == 'checkpoint_cl_local':
        (
            command,
            base_ability_input_path,
            base_ability_template_path,
        ) = build_checkpoint_eval_command(
            method_id=method_id,
            repo_root=repo_root,
            exp_dir=exp_dir,
            raw_output_path=raw_output_path,
            base_ability=base_ability,
            rollout_gpu_memory_utilization=rollout_gpu_memory_utilization,
        )
    else:
        raise ValueError(
            f'unknown eval_kind for {method_id}: {spec.eval_kind!r}'
        )

    return EvalPlan(
        method_id=method_id,
        experiment_name=experiment_name,
        repo_root=repo_root,
        run_root=run_root,
        exp_dir=exp_dir,
        raw_output_path=raw_output_path,
        normalized_output_path=normalized_output_path,
        summary_output_path=summary_output_path,
        command=command,
        eval_kind=spec.eval_kind,
        source=source,
        base_ability=base_ability,
        protocol_reference=protocol_reference,
        runtime_context=runtime_context,
        base_ability_input_path=base_ability_input_path,
        base_ability_template_path=base_ability_template_path,
    )


def write_eval_plan(plan: EvalPlan) -> None:
    manifest_dir = plan.run_root / 'manifests'
    manifest_dir.mkdir(parents=True, exist_ok=True)
    if (
        isinstance(plan.base_ability, dict)
        and bool(plan.base_ability.get('enabled', False))
        and plan.base_ability_template_path is not None
    ):
        plan.base_ability_template_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )
        suite_ids = list(plan.base_ability.get('suite_ids', []))
        template = build_external_base_ability_template(
            suite_ids=suite_ids,
            source_family=str(
                plan.base_ability.get('source_family', 'external_generic')
            ),
            probe_set=str(plan.base_ability.get('probe_set', 'custom')),
        )
        plan.base_ability_template_path.write_text(
            json.dumps(template, ensure_ascii=False, indent=2) + '\n',
            encoding='utf-8',
        )
    eval_json = manifest_dir / 'eval.json'
    eval_json.write_text(
        json.dumps(plan.manifest(), ensure_ascii=False, indent=2),
        encoding='utf-8',
    )
    command_sh = manifest_dir / 'eval-command.sh'
    command_sh.write_text(
        '#!/usr/bin/env bash\n'
        'set -euo pipefail\n'
        f'cd {shlex.quote(str(plan.repo_root))}\n'
        f'exec {plan.shell_command()}\n',
        encoding='utf-8',
    )
    command_sh.chmod(0o755)
