from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from statistics import fmean
from typing import Any, Mapping

from continual_reasoning_gym.core.suites import (
    SuiteTaskGroupSpec,
    resolve_suite_spec,
    resolve_suite_task_groups,
)
from continual_reasoning_gym.evaluation.results import BenchmarkResultBundle


@dataclass(frozen=True)
class VlmSuiteStageSpec:
    stage_id: str
    title: str
    external_task_names: tuple[str, ...]
    stage_end_eval_contract: str
    result_translation_contract: str
    note: str


@dataclass(frozen=True)
class VlmEvalRecord:
    tag: str
    answer: str
    extracted_answer: str
    raw_payload: Mapping[str, Any]


def build_vlm_suite_stage_specs(
    *,
    selected_only: bool = True,
) -> tuple[VlmSuiteStageSpec, ...]:
    task_groups = resolve_suite_task_groups(
        'vlm',
        selected_only=selected_only,
    )
    return tuple(_task_group_to_stage_spec(group) for group in task_groups)


def _task_group_to_stage_spec(group: SuiteTaskGroupSpec) -> VlmSuiteStageSpec:
    return VlmSuiteStageSpec(
        stage_id=group.group_id,
        title=group.title,
        external_task_names=group.external_task_names,
        stage_end_eval_contract='vlm_stage_end_v1',
        result_translation_contract='vlm_family_result_v1',
        note=group.note,
    )


def build_vlm_suite_stage_stream_payload() -> dict[str, object]:
    stages = build_vlm_suite_stage_specs()
    return {
        'suite_id': 'vlm',
        'source_format': 'vlm_stage_stream_v1',
        'stage_order': [stage.stage_id for stage in stages],
        'stages': [
            {
                'stage_id': stage.stage_id,
                'title': stage.title,
                'external_task_names': list(stage.external_task_names),
                'stage_end_eval_contract': stage.stage_end_eval_contract,
                'result_translation_contract': stage.result_translation_contract,
                'note': stage.note,
            }
            for stage in stages
        ],
    }


def build_vlm_stage_end_eval_payload(
    *,
    stage_id: str,
    seen_task_scores: Mapping[str, float],
    eval_overall_accuracy: float,
    category_scores: Mapping[str, float],
    sample_count: int | None = None,
) -> dict[str, object]:
    stage_specs = {
        stage.stage_id: stage
        for stage in build_vlm_suite_stage_specs(selected_only=False)
    }
    if stage_id not in stage_specs:
        raise ValueError(f'unknown vlm suite stage_id: {stage_id!r}')
    stage_spec = stage_specs[stage_id]
    normalized_category_scores = {
        str(name): float(score)
        for name, score in category_scores.items()
    }
    current_stage_score = normalized_category_scores.get(stage_spec.title)
    if current_stage_score is None:
        raise ValueError(
            'category_scores must contain the current stage title '
            f'{stage_spec.title!r}'
        )
    normalized_scores = {
        str(task_name): float(score)
        for task_name, score in seen_task_scores.items()
    }
    normalized_scores.setdefault(stage_id, current_stage_score)
    selected_stage_ids = [
        stage.stage_id
        for stage in build_vlm_suite_stage_specs()
    ]
    seen_stage_ids = [
        task_name
        for task_name in selected_stage_ids
        if task_name in normalized_scores
    ]
    seen_scores = [normalized_scores[task_name] for task_name in seen_stage_ids]
    payload = {
        'suite_id': 'vlm',
        'source_format': 'vlm_stage_end_v1',
        'stage_id': stage_spec.stage_id,
        'title': stage_spec.title,
        'external_task_names': list(stage_spec.external_task_names),
        'stage_end_eval_contract': stage_spec.stage_end_eval_contract,
        'result_translation_contract': stage_spec.result_translation_contract,
        'current_task_success': current_stage_score,
        'seen_task_retention': fmean(seen_scores),
        'eval_overall_accuracy': float(eval_overall_accuracy),
        'seen_task_scores': normalized_scores,
        'category_scores': normalized_category_scores,
        'note': stage_spec.note,
    }
    if sample_count is not None:
        payload['sample_count'] = int(sample_count)
    return payload


def load_vlm_eval_records(
    eval_output_path: Path,
) -> tuple[VlmEvalRecord, ...]:
    records: list[VlmEvalRecord] = []
    for raw_line in eval_output_path.read_text(encoding='utf-8').splitlines():
        line = raw_line.strip()
        if not line:
            continue
        payload = json.loads(line)
        if not isinstance(payload, dict):
            raise ValueError(
                f'expected dict payload in {eval_output_path}, got {type(payload)!r}'
            )
        records.append(
            VlmEvalRecord(
                tag=str(payload['tag']),
                answer=str(payload['answer']),
                extracted_answer=str(payload['extracted_answer']),
                raw_payload=payload,
            )
        )
    if not records:
        raise ValueError(f'no eval records found in {eval_output_path}')
    return tuple(records)


def summarize_vlm_eval_records(
    records: tuple[VlmEvalRecord, ...],
) -> dict[str, object]:
    if not records:
        raise ValueError('records must not be empty')
    all_groups = resolve_suite_task_groups('vlm', selected_only=False)
    known_titles = [group.title for group in all_groups]
    scores_by_tag: dict[str, list[float]] = {
        title: []
        for title in known_titles
    }
    correctness_values: list[float] = []
    for record in records:
        score = (
            1.0
            if record.answer.strip().lower()
            == record.extracted_answer.strip().lower()
            else 0.0
        )
        correctness_values.append(score)
        if record.tag in scores_by_tag:
            scores_by_tag[record.tag].append(score)
    category_scores = {
        title: (
            fmean(tag_scores)
            if tag_scores
            else 0.0
        )
        for title, tag_scores in scores_by_tag.items()
    }
    category_counts = {
        title: len(tag_scores)
        for title, tag_scores in scores_by_tag.items()
    }
    return {
        'sample_count': len(records),
        'eval_overall_accuracy': fmean(correctness_values),
        'category_scores': category_scores,
        'category_counts': category_counts,
    }


def build_vlm_stage_end_eval_payload_from_eval_artifacts(
    *,
    stage_id: str,
    eval_output_path: Path,
    seen_task_scores: Mapping[str, float] | None = None,
) -> dict[str, object]:
    records = load_vlm_eval_records(eval_output_path)
    summary = summarize_vlm_eval_records(records)
    selected_stage_specs = build_vlm_suite_stage_specs()
    selected_stage_ids = [stage.stage_id for stage in selected_stage_specs]
    try:
        current_stage_index = selected_stage_ids.index(stage_id)
    except ValueError as exc:
        raise ValueError(f'unknown selected VLM stage_id: {stage_id!r}') from exc
    resolved_seen_task_scores = {
        str(task_name): float(score)
        for task_name, score in dict(seen_task_scores or {}).items()
    }
    for stage in selected_stage_specs[: current_stage_index + 1]:
        stage_score = summary['category_scores'][stage.title]
        resolved_seen_task_scores[stage.stage_id] = float(stage_score)
    payload = build_vlm_stage_end_eval_payload(
        stage_id=stage_id,
        seen_task_scores=resolved_seen_task_scores,
        eval_overall_accuracy=float(summary['eval_overall_accuracy']),
        category_scores={
            str(name): float(score)
            for name, score in dict(summary['category_scores']).items()
        },
        sample_count=int(summary['sample_count']),
    )
    payload['eval_output_path'] = str(eval_output_path)
    payload['category_counts'] = {
        str(name): int(count)
        for name, count in dict(summary['category_counts']).items()
    }
    return payload


def build_vlm_suite_bridge_payload() -> dict[str, object]:
    spec = resolve_suite_spec('vlm')
    selected_groups = resolve_suite_task_groups(
        'vlm',
        selected_only=True,
    )
    deferred_groups = tuple(
        group
        for group in spec.task_groups
        if not group.selected_for_initial_crl_wave
    )
    return {
        'suite_id': spec.suite_id,
        'suite_title': spec.title,
        'implementation_state': spec.implementation_state,
        'external_code_root': spec.external_code_root,
        'external_code_root_kind': spec.external_code_root_kind,
        'bridge_module': spec.bridge_module,
        'eval_reference_root': spec.eval_reference_root,
        'selected_task_group_ids': [
            group.group_id for group in selected_groups
        ],
        'deferred_task_group_ids': [
            group.group_id for group in deferred_groups
        ],
        'stage_stream': build_vlm_suite_stage_stream_payload(),
        'primary_metrics': [
            'current_task_success',
            'seen_task_retention',
            'eval_overall_accuracy',
        ],
        'note': spec.note,
    }


def build_vlm_family_result_payload(
    stage_payloads: list[dict[str, object]] | tuple[dict[str, object], ...],
) -> dict[str, object]:
    if not stage_payloads:
        raise ValueError('stage_payloads must not be empty')
    stage_order = [stage.stage_id for stage in build_vlm_suite_stage_specs()]
    ordered_task_names: list[str] = []
    ordered_stage_payloads: list[dict[str, object]] = []
    for expected_stage_id in stage_order:
        payload = next(
            (
                item
                for item in stage_payloads
                if item.get('stage_id') == expected_stage_id
            ),
            None,
        )
        if payload is None:
            break
        ordered_task_names.append(expected_stage_id)
        ordered_stage_payloads.append(payload)
    if not ordered_stage_payloads:
        raise ValueError('no recognized vlm stage payloads found')

    performance_matrix: list[list[float | None]] = [
        [None for _ in ordered_task_names]
        for _ in ordered_task_names
    ]
    for row_index, payload in enumerate(ordered_stage_payloads):
        seen_scores = payload.get('seen_task_scores', {})
        if not isinstance(seen_scores, dict):
            raise TypeError(
                f'expected seen_task_scores mapping, got {type(seen_scores)!r}'
            )
        for column_index, task_name in enumerate(ordered_task_names):
            if task_name in seen_scores:
                performance_matrix[row_index][column_index] = float(
                    seen_scores[task_name]
                )

    bundle = BenchmarkResultBundle(
        method_id='vlm_suite',
        task_names=ordered_task_names,
        performance_matrix=performance_matrix,
    )
    summary = bundle.summarize()
    summary.update(
        {
            'CurrentTaskSuccessAvg': fmean(
                float(payload['current_task_success'])
                for payload in ordered_stage_payloads
            ),
            'SeenTaskRetentionAvg': fmean(
                float(payload['seen_task_retention'])
                for payload in ordered_stage_payloads
            ),
            'EvalOverallAccuracyAvg': fmean(
                float(payload['eval_overall_accuracy'])
                for payload in ordered_stage_payloads
            ),
        }
    )
    return {
        'suite_id': 'vlm',
        'source_format': 'vlm_family_result_v1',
        'task_names': ordered_task_names,
        'performance_matrix': performance_matrix,
        'stage_payloads': ordered_stage_payloads,
        'summary': summary,
    }


def write_vlm_family_result_outputs(
    stage_payloads: list[dict[str, object]] | tuple[dict[str, object], ...],
    *,
    normalized_output_path: Path,
    summary_output_path: Path,
) -> dict[str, object]:
    payload = build_vlm_family_result_payload(stage_payloads)
    normalized_output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_output_path.parent.mkdir(parents=True, exist_ok=True)
    normalized_output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )
    summary_output_path.write_text(
        json.dumps(payload['summary'], ensure_ascii=False, indent=2),
        encoding='utf-8',
    )
    return payload
