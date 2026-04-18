from __future__ import annotations

from dataclasses import dataclass
import json
import re
from pathlib import Path
from statistics import fmean
from typing import Any, Mapping

from continual_reasoning_gym.core.suites import (
    SuiteTaskGroupSpec,
    resolve_suite_spec,
    resolve_suite_task_groups,
)
from continual_reasoning_gym.evaluation.results import BenchmarkResultBundle
from continual_reasoning_gym.integration.agent_suite_extractors import (
    extract_agent_stage_metrics,
)


@dataclass(frozen=True)
class AgentSuiteStageSpec:
    stage_id: str
    title: str
    external_task_names: tuple[str, ...]
    stage_end_eval_contract: str
    result_translation_contract: str
    note: str


@dataclass(frozen=True)
class AgentRolloutRecord:
    item_id: str
    conversations: tuple[dict[str, Any], ...]
    reward: float


@dataclass(frozen=True)
class AgentEvalSummary:
    sample_count: int
    overall: Mapping[str, float]
    by_category: Mapping[str, Mapping[str, float]]


AGENT_EVAL_SCORE_PATTERN = re.compile(
    r'^(?P<metric>Avg|Pass)@(?P<sample_count>\d+):\s*(?P<value>[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)$'
)


def parse_agent_generation_eval_log(eval_log_path: Path) -> AgentEvalSummary:
    lines = eval_log_path.read_text(encoding='utf-8').splitlines()
    overall: dict[str, float] = {}
    by_category: dict[str, dict[str, float]] = {}
    current_category: str | None = None
    sample_count: int | None = None
    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith('Category:'):
            current_category = line.split(':', 1)[1].strip()
            by_category.setdefault(current_category, {})
            continue
        match = AGENT_EVAL_SCORE_PATTERN.match(line)
        if match is None:
            continue
        metric_name = 'avg_at_n' if match.group('metric') == 'Avg' else 'pass_at_n'
        metric_sample_count = int(match.group('sample_count'))
        metric_value = float(match.group('value'))
        if sample_count is None:
            sample_count = metric_sample_count
        elif sample_count != metric_sample_count:
            raise ValueError(
                f'inconsistent sample_count in {eval_log_path}: '
                f'{sample_count} vs {metric_sample_count}'
            )
        target = overall if current_category is None else by_category[current_category]
        target[metric_name] = metric_value
    if sample_count is None or 'avg_at_n' not in overall or 'pass_at_n' not in overall:
        raise ValueError(
            'could not parse overall Avg@N / Pass@N metrics from '
            f'{eval_log_path}'
        )
    return AgentEvalSummary(
        sample_count=sample_count,
        overall=overall,
        by_category=by_category,
    )


def resolve_agent_rollout_step_dirs(rollout_log_dir: Path) -> tuple[Path, ...]:
    step_dirs = []
    for candidate in rollout_log_dir.iterdir():
        if not candidate.is_dir() or not candidate.name.startswith('step'):
            continue
        suffix = candidate.name.removeprefix('step')
        if not suffix.isdigit():
            continue
        step_dirs.append((int(suffix), candidate))
    step_dirs.sort(key=lambda item: item[0])
    return tuple(path for _, path in step_dirs)


def load_agent_rollout_records(
    rollout_log_dir: Path,
    *,
    step_id: str | None = None,
) -> tuple[AgentRolloutRecord, ...]:
    step_dirs = resolve_agent_rollout_step_dirs(rollout_log_dir)
    if not step_dirs:
        raise ValueError(f'no step directories found under {rollout_log_dir}')
    if step_id is None:
        target_dir = step_dirs[-1]
    else:
        target_dir = rollout_log_dir / step_id
        if target_dir not in step_dirs:
            raise ValueError(f'unknown rollout step_id: {step_id!r}')
    records: list[AgentRolloutRecord] = []
    for payload_path in sorted(target_dir.glob('*.json')):
        payload = json.loads(payload_path.read_text(encoding='utf-8'))
        if not isinstance(payload, list):
            raise ValueError(
                f'expected list payload in {payload_path}, got {type(payload)!r}'
            )
        for item in payload:
            if not isinstance(item, dict):
                raise ValueError(
                    f'expected dict rollout record in {payload_path}, got {type(item)!r}'
                )
            conversations = item.get('conversations')
            if not isinstance(conversations, list):
                raise ValueError(
                    f'missing conversations list in {payload_path}: {item!r}'
                )
            records.append(
                AgentRolloutRecord(
                    item_id=str(item.get('item_id', '')),
                    conversations=tuple(conversations),
                    reward=float(item['reward']),
                )
            )
    if not records:
        raise ValueError(f'no rollout records found under {target_dir}')
    return tuple(records)


def summarize_agent_rollout_records(
    records: tuple[AgentRolloutRecord, ...],
) -> dict[str, float]:
    if not records:
        raise ValueError('records must not be empty')
    rewards = [record.reward for record in records]
    turn_counts = [len(record.conversations) for record in records]
    return {
        'num_records': float(len(records)),
        'mean_reward': fmean(rewards),
        'max_reward': max(rewards),
        'min_reward': min(rewards),
        'mean_conversation_turns': fmean(turn_counts),
    }


def build_agent_stage_end_eval_payload_from_rollout_logs(
    *,
    stage_id: str,
    seen_task_scores: Mapping[str, float],
    rollout_log_dir: Path,
    workflow_quality: float,
    step_id: str | None = None,
) -> dict[str, object]:
    records = load_agent_rollout_records(rollout_log_dir, step_id=step_id)
    summary = summarize_agent_rollout_records(records)
    payload = build_agent_stage_end_eval_payload(
        stage_id=stage_id,
        seen_task_scores=seen_task_scores,
        trajectory_reward=summary['mean_reward'],
        workflow_quality=workflow_quality,
    )
    payload['rollout_summary'] = summary
    payload['rollout_log_dir'] = str(rollout_log_dir)
    if step_id is not None:
        payload['rollout_step_id'] = step_id
    return payload


def build_agent_stage_end_eval_payload_from_artifacts(
    *,
    stage_id: str,
    rollout_log_dir: Path,
    eval_log_path: Path,
    seen_task_scores: Mapping[str, float] | None = None,
    step_id: str | None = None,
    current_stage_metric: str = 'pass_at_n',
    workflow_quality_metric: str = 'avg_at_n',
) -> dict[str, object]:
    eval_summary = parse_agent_generation_eval_log(eval_log_path)
    records = load_agent_rollout_records(rollout_log_dir, step_id=step_id)
    rollout_summary = summarize_agent_rollout_records(records)
    stage_metrics = extract_agent_stage_metrics(
        stage_id=stage_id,
        eval_summary=eval_summary,
        rollout_summary=rollout_summary,
        current_task_metric=current_stage_metric,
        workflow_quality_metric=workflow_quality_metric,
    )
    normalized_scores = dict(seen_task_scores or {})
    normalized_scores[stage_id] = float(stage_metrics['current_task_success'])
    payload = build_agent_stage_end_eval_payload(
        stage_id=stage_id,
        seen_task_scores=normalized_scores,
        trajectory_reward=rollout_summary['mean_reward'],
        workflow_quality=stage_metrics['workflow_quality'],
    )
    payload['rollout_summary'] = rollout_summary
    payload['rollout_log_dir'] = str(rollout_log_dir)
    if step_id is not None:
        payload['rollout_step_id'] = step_id
    payload['eval_summary'] = {
        'sample_count': eval_summary.sample_count,
        'overall': dict(eval_summary.overall),
        'by_category': {
            key: dict(value)
            for key, value in eval_summary.by_category.items()
        },
    }
    payload['extractor_id'] = str(stage_metrics['extractor_id'])
    payload['task_specific_metrics'] = stage_metrics['task_specific_metrics']
    payload['current_stage_metric'] = str(stage_metrics['current_task_metric'])
    payload['workflow_quality_metric'] = str(
        stage_metrics['workflow_quality_metric']
    )
    return payload


def build_agent_suite_stage_specs(
    *,
    selected_only: bool = True,
) -> tuple[AgentSuiteStageSpec, ...]:
    task_groups = resolve_suite_task_groups(
        'agent',
        selected_only=selected_only,
    )
    return tuple(
        _task_group_to_stage_spec(group)
        for group in task_groups
    )


def _task_group_to_stage_spec(
    group: SuiteTaskGroupSpec,
) -> AgentSuiteStageSpec:
    return AgentSuiteStageSpec(
        stage_id=group.group_id,
        title=group.title,
        external_task_names=group.external_task_names,
        stage_end_eval_contract='agent_stage_end_v1',
        result_translation_contract='agent_family_result_v1',
        note=group.note,
    )


def build_agent_suite_stage_stream_payload() -> dict[str, object]:
    stages = build_agent_suite_stage_specs()
    return {
        'suite_id': 'agent',
        'source_format': 'agent_stage_stream_v1',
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


def build_agent_stage_end_eval_payload(
    *,
    stage_id: str,
    seen_task_scores: Mapping[str, float],
    trajectory_reward: float,
    workflow_quality: float,
) -> dict[str, object]:
    stage_specs = {
        stage.stage_id: stage
        for stage in build_agent_suite_stage_specs(selected_only=False)
    }
    if stage_id not in stage_specs:
        raise ValueError(f'unknown agent suite stage_id: {stage_id!r}')
    stage_spec = stage_specs[stage_id]
    normalized_scores = {
        str(task_name): float(score)
        for task_name, score in seen_task_scores.items()
    }
    if stage_id not in normalized_scores:
        raise ValueError(
            'agent stage-end payload must contain the current stage score '
            f'for stage_id={stage_id!r}'
        )
    selected_stage_ids = [
        stage.stage_id for stage in build_agent_suite_stage_specs()
    ]
    seen_stage_ids = [
        task_name
        for task_name in selected_stage_ids
        if task_name in normalized_scores
    ]
    seen_scores = [normalized_scores[task_name] for task_name in seen_stage_ids]
    return {
        'suite_id': 'agent',
        'source_format': 'agent_stage_end_v1',
        'stage_id': stage_spec.stage_id,
        'title': stage_spec.title,
        'external_task_names': list(stage_spec.external_task_names),
        'stage_end_eval_contract': stage_spec.stage_end_eval_contract,
        'result_translation_contract': stage_spec.result_translation_contract,
        'current_task_success': normalized_scores[stage_id],
        'seen_task_retention': fmean(seen_scores),
        'trajectory_reward': float(trajectory_reward),
        'workflow_quality': float(workflow_quality),
        'seen_task_scores': normalized_scores,
        'note': stage_spec.note,
    }


def build_agent_suite_bridge_payload() -> dict[str, object]:
    spec = resolve_suite_spec('agent')
    selected_groups = resolve_suite_task_groups(
        'agent',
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
        'selected_task_group_ids': [
            group.group_id for group in selected_groups
        ],
        'deferred_task_group_ids': [
            group.group_id for group in deferred_groups
        ],
        'stage_stream': build_agent_suite_stage_stream_payload(),
        'primary_metrics': [
            'current_task_success',
            'seen_task_retention',
            'trajectory_reward',
            'workflow_quality',
        ],
        'note': spec.note,
    }


def build_agent_family_result_payload(
    stage_payloads: list[dict[str, object]] | tuple[dict[str, object], ...],
) -> dict[str, object]:
    if not stage_payloads:
        raise ValueError('stage_payloads must not be empty')
    stage_order = [stage.stage_id for stage in build_agent_suite_stage_specs()]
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
        raise ValueError('no recognized agent stage payloads found')

    performance_matrix: list[list[float | None]] = [
        [None for _ in ordered_task_names]
        for _ in ordered_task_names
    ]
    for row_index, payload in enumerate(ordered_stage_payloads):
        seen_scores = payload.get('seen_task_scores', {})
        assert isinstance(seen_scores, dict)
        for column_index, task_name in enumerate(ordered_task_names):
            if task_name in seen_scores:
                performance_matrix[row_index][column_index] = float(
                    seen_scores[task_name]
                )

    bundle = BenchmarkResultBundle(
        method_id='agent_suite',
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
            'TrajectoryRewardAvg': fmean(
                float(payload['trajectory_reward'])
                for payload in ordered_stage_payloads
            ),
            'WorkflowQualityAvg': fmean(
                float(payload['workflow_quality'])
                for payload in ordered_stage_payloads
            ),
        }
    )
    return {
        'suite_id': 'agent',
        'source_format': 'agent_family_result_v1',
        'task_names': ordered_task_names,
        'performance_matrix': performance_matrix,
        'stage_payloads': ordered_stage_payloads,
        'summary': summary,
    }


def write_agent_family_result_outputs(
    stage_payloads: list[dict[str, object]] | tuple[dict[str, object], ...],
    *,
    normalized_output_path: Path,
    summary_output_path: Path,
) -> dict[str, object]:
    payload = build_agent_family_result_payload(stage_payloads)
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
