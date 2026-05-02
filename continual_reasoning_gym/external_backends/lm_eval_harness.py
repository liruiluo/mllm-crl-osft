from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

try:
    from continual_reasoning_gym.base_ability import (
        resolve_lm_eval_metric_keys,
        resolve_lm_eval_task_name,
    )
except ImportError:  # compatibility for older flat-repo runtimes
    from continual_reasoning_gym.base_ability_suites import (
        resolve_lm_eval_metric_keys,
        resolve_lm_eval_task_name,
    )

if TYPE_CHECKING:
    from collections.abc import Mapping

    from continual_reasoning_gym.base_ability import (
        ExternalBaseAbilityRunSpec,
        ExternalCheckpointSpec,
    )


@dataclass(frozen=True)
class LMEvalCheckpointPlan:
    checkpoint_label: str
    runnable: bool
    model_ref: str | None
    results_dir: str
    tasks: list[str]
    command: list[str] | None
    blocked_reason: str | None = None
    export_required: bool = False
    export_output_dir: str | None = None
    export_command: list[str] | None = None

    def as_dict(self) -> dict[str, object]:
        return {
            'checkpoint_label': self.checkpoint_label,
            'runnable': self.runnable,
            'model_ref': self.model_ref,
            'results_dir': self.results_dir,
            'tasks': self.tasks,
            'command': self.command,
            'blocked_reason': self.blocked_reason,
            'export_required': self.export_required,
            'export_output_dir': self.export_output_dir,
            'export_command': self.export_command,
        }


UNSAFE_CODE_TASKS = frozenset({'humaneval'})


def resolve_lm_eval_tasks(suite_ids: list[str]) -> list[str]:
    return [resolve_lm_eval_task_name(suite_id) for suite_id in suite_ids]


def requires_confirm_run_unsafe_code(tasks: list[str]) -> bool:
    return any(task in UNSAFE_CODE_TASKS for task in tasks)


def normalize_lm_eval_device(device: str) -> str:
    resolved_device = str(device).strip()
    lowered_device = resolved_device.lower()
    if lowered_device == 'npu':
        return 'npu:0'
    if lowered_device == 'xpu':
        return 'xpu:0'
    return resolved_device


def find_lm_eval_results_payload(results_dir: Path) -> dict[str, object]:
    if not results_dir.is_dir():
        raise FileNotFoundError(
            f'lm-eval results directory does not exist: {results_dir}'
        )
    candidates: list[Path] = []
    exact_results = results_dir / 'results.json'
    if exact_results.is_file():
        candidates.append(exact_results)
    for json_path in sorted(results_dir.rglob('*.json')):
        if json_path == exact_results:
            continue
        try:
            payload = json.loads(json_path.read_text(encoding='utf-8'))
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and isinstance(
            payload.get('results'),
            dict,
        ):
            candidates.append(json_path)
    if not candidates:
        raise FileNotFoundError(
            f'no lm-eval summary JSON with a results payload found under: '
            f'{results_dir}'
        )
    if len(candidates) == 1:
        return json.loads(candidates[0].read_text(encoding='utf-8'))

    merged_results: dict[str, object] = {}
    merged_payload: dict[str, object] | None = None
    merged_sources: list[str] = []
    for candidate in candidates:
        payload = json.loads(candidate.read_text(encoding='utf-8'))
        results = payload.get('results')
        if not isinstance(results, dict):
            raise ValueError(
                'lm-eval summary JSON missing dict `results`: '
                f'{candidate}'
            )
        overlap = set(merged_results).intersection(results)
        if overlap:
            raise ValueError(
                'multiple lm-eval summary JSON files contain overlapping '
                f'task payloads {sorted(overlap)} under: {results_dir}'
            )
        if merged_payload is None:
            merged_payload = payload
            merged_payload['results'] = {}
        merged_results.update(results)
        merged_sources.append(str(candidate))

    if merged_payload is None:
        raise FileNotFoundError(
            f'no lm-eval summary JSON with a results payload found under: '
            f'{results_dir}'
        )
    merged_payload['results'] = merged_results
    merged_payload['_merged_from'] = merged_sources
    return merged_payload


def extract_lm_eval_suite_scores(
    results_payload: Mapping[str, object],
    *,
    suite_ids: list[str],
) -> dict[str, float]:
    raw_results = results_payload.get('results')
    if not isinstance(raw_results, dict):
        raise ValueError(
            'lm-eval results payload must contain a dict under '
            "'results'"
        )
    score_map: dict[str, float] = {}
    for suite_id in suite_ids:
        task_name = resolve_lm_eval_task_name(suite_id)
        task_payload = raw_results.get(task_name, raw_results.get(suite_id))
        if not isinstance(task_payload, dict):
            raise ValueError(
                f'missing lm-eval task payload for suite {suite_id!r} '
                f'(task {task_name!r})'
            )
        metric_keys = resolve_lm_eval_metric_keys(suite_id)
        # First key is the official primary metric; later keys are
        # compatibility fallbacks for nearby lm-eval result variants.
        metric_key = next(
            (
                key
                for key in metric_keys
                if key in task_payload
                and isinstance(
                    task_payload[key],
                    int | float,
                )
            ),
            None,
        )
        if metric_key is None:
            raise ValueError(
                f'missing expected lm-eval metric for suite {suite_id!r}; '
                f'looked for {metric_keys}, available={sorted(task_payload)}'
            )
        score_map[suite_id] = float(task_payload[metric_key])
    return score_map


def load_lm_eval_suite_scores(
    results_dir: Path,
    *,
    suite_ids: list[str],
) -> dict[str, float]:
    return extract_lm_eval_suite_scores(
        find_lm_eval_results_payload(results_dir),
        suite_ids=suite_ids,
    )


def build_lm_eval_harness_command(
    *,
    model_ref: str,
    tasks: list[str],
    output_path: Path,
    device: str = 'cuda',
    batch_size: str = 'auto',
) -> list[str]:
    resolved_device = normalize_lm_eval_device(device)
    command = [
        'lm_eval',
        '--model',
        'hf',
        '--model_args',
        f'pretrained={model_ref},trust_remote_code=True',
        '--tasks',
        ','.join(tasks),
        '--device',
        resolved_device,
        '--batch_size',
        batch_size,
        '--output_path',
        str(output_path),
        '--log_samples',
    ]
    if requires_confirm_run_unsafe_code(tasks):
        command.append('--confirm_run_unsafe_code')
    return command


def build_verl_fsdp_export_command(
    *,
    checkpoint_dir: str,
    export_output_dir: str,
) -> list[str]:
    return [
        'python',
        '-m',
        'verl.model_merger',
        'merge',
        '--backend',
        'fsdp',
        '--local_dir',
        checkpoint_dir,
        '--target_dir',
        export_output_dir,
    ]


def build_lm_eval_harness_checkpoint_plan(
    *,
    checkpoint: ExternalCheckpointSpec,
    tasks: list[str],
    output_root: Path,
    base_model_ref: str | None,
    device: str,
    batch_size: str,
) -> LMEvalCheckpointPlan:
    results_dir = output_root / checkpoint.label
    if checkpoint.label == 'baseline':
        if not base_model_ref:
            return LMEvalCheckpointPlan(
                checkpoint_label=checkpoint.label,
                runnable=False,
                model_ref=None,
                results_dir=str(results_dir),
                tasks=tasks,
                command=None,
                blocked_reason='missing_base_model_reference',
            )
        model_ref = base_model_ref
        return LMEvalCheckpointPlan(
            checkpoint_label=checkpoint.label,
            runnable=True,
            model_ref=model_ref,
            results_dir=str(results_dir),
            tasks=tasks,
            command=build_lm_eval_harness_command(
                model_ref=model_ref,
                tasks=tasks,
                output_path=results_dir,
                device=device,
                batch_size=batch_size,
            ),
        )

    if checkpoint.export_required:
        exported_model_ref = resolve_exported_model_ref(checkpoint)
        if exported_model_ref is not None:
            return LMEvalCheckpointPlan(
                checkpoint_label=checkpoint.label,
                runnable=True,
                model_ref=exported_model_ref,
                results_dir=str(results_dir),
                tasks=tasks,
                command=build_lm_eval_harness_command(
                    model_ref=exported_model_ref,
                    tasks=tasks,
                    output_path=results_dir,
                    device=device,
                    batch_size=batch_size,
                ),
                export_required=False,
                export_output_dir=checkpoint.export_output_dir,
            )
        return LMEvalCheckpointPlan(
            checkpoint_label=checkpoint.label,
            runnable=False,
            model_ref=None,
            results_dir=str(results_dir),
            tasks=tasks,
            command=None,
            blocked_reason='export_required',
            export_required=True,
            export_output_dir=checkpoint.export_output_dir,
            export_command=build_verl_fsdp_export_command(
                checkpoint_dir=str(checkpoint.checkpoint_dir),
                export_output_dir=str(checkpoint.export_output_dir),
            ),
        )

    model_ref = checkpoint.model_path_hint or checkpoint.checkpoint_dir
    if model_ref is None:
        return LMEvalCheckpointPlan(
            checkpoint_label=checkpoint.label,
            runnable=False,
            model_ref=None,
            results_dir=str(results_dir),
            tasks=tasks,
            command=None,
            blocked_reason='missing_model_ref',
        )

    return LMEvalCheckpointPlan(
        checkpoint_label=checkpoint.label,
        runnable=True,
        model_ref=model_ref,
        results_dir=str(results_dir),
        tasks=tasks,
        command=build_lm_eval_harness_command(
            model_ref=model_ref,
            tasks=tasks,
            output_path=results_dir,
            device=device,
            batch_size=batch_size,
        ),
    )


def resolve_exported_model_ref(
    checkpoint: ExternalCheckpointSpec,
) -> str | None:
    export_output_dir = checkpoint.export_output_dir
    if export_output_dir is None:
        return None
    export_path = Path(export_output_dir)
    config_path = export_path / 'config.json'
    if not config_path.is_file():
        return None
    return str(export_path)


def build_lm_eval_harness_plan(
    spec: ExternalBaseAbilityRunSpec,
    *,
    device: str = 'cuda',
    batch_size: str = 'auto',
    environment: dict[str, str] | None = None,
) -> dict[str, object]:
    tasks = resolve_lm_eval_tasks(spec.suite_ids)
    output_root = spec.run_root / 'eval' / 'external_runs' / 'lm_eval_harness'
    resolved_environment = dict(environment or {})
    if requires_confirm_run_unsafe_code(tasks):
        resolved_environment.setdefault('HF_ALLOW_CODE_EVAL', '1')
    checkpoint_plans = [
        build_lm_eval_harness_checkpoint_plan(
            checkpoint=checkpoint,
            tasks=tasks,
            output_root=output_root,
            base_model_ref=spec.model_path,
            device=device,
            batch_size=batch_size,
        )
        for checkpoint in spec.checkpoints
    ]
    return {
        'backend': 'lm_eval_harness',
        'probe_set': spec.probe_set,
        'suite_ids': spec.suite_ids,
        'lm_eval_tasks': tasks,
        'device': device,
        'batch_size': batch_size,
        'environment': resolved_environment,
        'checkpoint_plans': [
            checkpoint_plan.as_dict() for checkpoint_plan in checkpoint_plans
        ],
    }
