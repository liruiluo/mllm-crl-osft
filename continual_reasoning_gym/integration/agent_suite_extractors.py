from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from continual_reasoning_gym.integration.agent_suite_bridge import (
        AgentEvalSummary,
    )


@dataclass(frozen=True)
class AgentStageExtractorSpec:
    stage_id: str
    extractor_id: str
    category_axis: str
    mean_turns_signal: str
    current_task_metric: str = 'pass_at_n'
    workflow_quality_metric: str = 'avg_at_n'


AGENT_STAGE_EXTRACTOR_SPECS = (
    AgentStageExtractorSpec(
        stage_id='web_navigation',
        extractor_id='webarena_stage_metrics_v1',
        category_axis='navigation_subtasks',
        mean_turns_signal='mean_navigation_turns',
    ),
    AgentStageExtractorSpec(
        stage_id='deep_search',
        extractor_id='searchqa_stage_metrics_v1',
        category_axis='search_subtasks',
        mean_turns_signal='mean_search_turns',
    ),
    AgentStageExtractorSpec(
        stage_id='scientific_tasks',
        extractor_id='sciworld_stage_metrics_v1',
        category_axis='science_subtasks',
        mean_turns_signal='mean_science_turns',
    ),
)


def build_agent_stage_extractor_index(
    specs: tuple[AgentStageExtractorSpec, ...],
) -> MappingProxyType[str, AgentStageExtractorSpec]:
    spec_map: dict[str, AgentStageExtractorSpec] = {}
    for spec in specs:
        if spec.stage_id in spec_map:
            raise ValueError(f'duplicate agent stage extractor: {spec.stage_id!r}')
        spec_map[spec.stage_id] = spec
    return MappingProxyType(spec_map)


AGENT_STAGE_EXTRACTOR_INDEX = build_agent_stage_extractor_index(
    AGENT_STAGE_EXTRACTOR_SPECS
)


def resolve_agent_stage_extractor_spec(stage_id: str) -> AgentStageExtractorSpec:
    return AGENT_STAGE_EXTRACTOR_INDEX[stage_id]


def extract_agent_stage_metrics(
    *,
    stage_id: str,
    eval_summary: AgentEvalSummary,
    rollout_summary: dict[str, float],
    current_task_metric: str | None = None,
    workflow_quality_metric: str | None = None,
) -> dict[str, Any]:
    spec = resolve_agent_stage_extractor_spec(stage_id)
    current_metric_name = current_task_metric or spec.current_task_metric
    workflow_metric_name = (
        workflow_quality_metric or spec.workflow_quality_metric
    )
    if current_metric_name not in eval_summary.overall:
        raise ValueError(
            f'unknown current_task_metric={current_metric_name!r} for '
            f'stage_id={stage_id!r}'
        )
    if workflow_metric_name not in eval_summary.overall:
        raise ValueError(
            f'unknown workflow_quality_metric={workflow_metric_name!r} for '
            f'stage_id={stage_id!r}'
        )

    task_specific_metrics = {
        'category_axis': spec.category_axis,
        'category_metrics': {
            category_name: dict(metrics)
            for category_name, metrics in eval_summary.by_category.items()
        },
        'workflow_signals': {
            spec.mean_turns_signal: float(
                rollout_summary['mean_conversation_turns']
            ),
            'mean_reward': float(rollout_summary['mean_reward']),
            'num_records': float(rollout_summary['num_records']),
            'eval_sample_count': float(eval_summary.sample_count),
        },
    }
    return {
        'extractor_id': spec.extractor_id,
        'current_task_success': float(eval_summary.overall[current_metric_name]),
        'workflow_quality': float(eval_summary.overall[workflow_metric_name]),
        'task_specific_metrics': task_specific_metrics,
        'current_task_metric': current_metric_name,
        'workflow_quality_metric': workflow_metric_name,
    }
