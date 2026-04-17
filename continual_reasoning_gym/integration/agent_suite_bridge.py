from __future__ import annotations

from dataclasses import dataclass

from continual_reasoning_gym.core.suites import (
    SuiteTaskGroupSpec,
    resolve_suite_spec,
    resolve_suite_task_groups,
)


@dataclass(frozen=True)
class AgentSuiteStageSpec:
    stage_id: str
    title: str
    external_task_names: tuple[str, ...]
    stage_end_eval_contract: str
    result_translation_contract: str
    note: str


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
        'stages': [
            {
                'stage_id': stage.stage_id,
                'title': stage.title,
                'external_task_names': list(stage.external_task_names),
                'stage_end_eval_contract': stage.stage_end_eval_contract,
                'result_translation_contract': (
                    stage.result_translation_contract
                ),
                'note': stage.note,
            }
            for stage in build_agent_suite_stage_specs()
        ],
        'primary_metrics': [
            'current_task_success',
            'seen_task_retention',
            'trajectory_reward',
            'workflow_quality',
        ],
        'note': spec.note,
    }
