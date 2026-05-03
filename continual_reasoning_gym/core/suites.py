from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True)
class SuiteTaskGroupSpec:
    group_id: str
    title: str
    external_task_names: tuple[str, ...]
    note: str
    selected_for_initial_crl_wave: bool = False


@dataclass(frozen=True)
class SuiteSpec:
    suite_id: str
    title: str
    implementation_state: str
    external_code_root: str | None
    external_code_root_kind: str
    bridge_module: str | None
    note: str
    task_groups: tuple[SuiteTaskGroupSpec, ...] = ()
    eval_reference_root: str | None = None


SUITE_SPECS = (
    SuiteSpec(
        suite_id='llm',
        title='LLM suite',
        implementation_state='continualized_in_crg',
        external_code_root='continual-reasoning-gym',
        external_code_root_kind='family_owned_core',
        bridge_module=None,
        note='当前已 continual-benchmark 化到 CRG 主线。',
    ),
    SuiteSpec(
        suite_id='vlm',
        title='VLM suite',
        implementation_state='external_training_root_only',
        external_code_root='VisuLogic-Train',
        external_code_root_kind='external_vendor_training_root_readonly',
        bridge_module='continual_reasoning_gym.integration.vlm_suite_bridge',
        eval_reference_root='VisuLogic-Eval',
        note=(
            'VisuLogic-Train / VisuLogic-Eval 是只读上游 sibling repos；训练/评测数据 '
            '放在 benchmark-owned external-data root。first-wave 先冻结为 Quantitative / '
            'Spatial / Positional 三组 domain，Attribute / Stylistic / Other 显式 deferred。'
        ),
        task_groups=(
            SuiteTaskGroupSpec(
                group_id='quantitative_reasoning',
                title='Quantitative Reasoning',
                external_task_names=('Quantitative Reasoning',),
                note='VisuLogic first-wave 保留官方 domain，不做 benchmark-owned regroup。',
                selected_for_initial_crl_wave=True,
            ),
            SuiteTaskGroupSpec(
                group_id='spatial_reasoning',
                title='Spatial Reasoning',
                external_task_names=('Spatial Reasoning',),
                note='VisuLogic first-wave 保留官方 domain，不做 benchmark-owned regroup。',
                selected_for_initial_crl_wave=True,
            ),
            SuiteTaskGroupSpec(
                group_id='positional_reasoning',
                title='Positional Reasoning',
                external_task_names=('Positional Reasoning',),
                note='若 first-wave 可承受 3 个 domain，则优先把 Positional 作为第三个 domain。',
                selected_for_initial_crl_wave=True,
            ),
            SuiteTaskGroupSpec(
                group_id='attribute_reasoning',
                title='Attribute Reasoning',
                external_task_names=('Attribute Reasoning',),
                note='官方 domain 保留可见，但当前不纳入 VLM first-wave continual 化。',
                selected_for_initial_crl_wave=False,
            ),
            SuiteTaskGroupSpec(
                group_id='stylistic_reasoning',
                title='Stylistic Reasoning',
                external_task_names=('Stylistic Reasoning',),
                note='官方 domain 保留可见，但当前不纳入 VLM first-wave continual 化。',
                selected_for_initial_crl_wave=False,
            ),
            SuiteTaskGroupSpec(
                group_id='other',
                title='Other',
                external_task_names=('Other',),
                note='官方 domain 保留可见，但当前作为 deferred residual/stress group。',
                selected_for_initial_crl_wave=False,
            ),
        ),
    ),
    SuiteSpec(
        suite_id='agent',
        title='Agent suite',
        implementation_state='external_env_training_root_only',
        external_code_root='AgentGym-RL',
        external_code_root_kind='external_env_training_root',
        bridge_module='continual_reasoning_gym.integration.agent_suite_bridge',
        note=(
            '当前已本地落地环境+训练联合 root；首批 continual wave '
            '冻结为 Web Navigation / Deep Search / Scientific Tasks 三组任务。'
        ),
        task_groups=(
            SuiteTaskGroupSpec(
                group_id='web_navigation',
                title='Web Navigation',
                external_task_names=('webarena',),
                note='以 WebArena 作为首批 web navigation continual group。',
                selected_for_initial_crl_wave=True,
            ),
            SuiteTaskGroupSpec(
                group_id='deep_search',
                title='Deep Search',
                external_task_names=('searchqa',),
                note='以 SearchQA / Search-R1 系深搜任务作为首批 continual group。',
                selected_for_initial_crl_wave=True,
            ),
            SuiteTaskGroupSpec(
                group_id='scientific_tasks',
                title='Scientific Tasks',
                external_task_names=('sciworld',),
                note='以 SciWorld 作为首批科学探索 continual group。',
                selected_for_initial_crl_wave=True,
            ),
            SuiteTaskGroupSpec(
                group_id='digital_games',
                title='Digital Games',
                external_task_names=('textcraft',),
                note='当前 external root 已支持，但不纳入 agent suite 第一波 continual 化。',
                selected_for_initial_crl_wave=False,
            ),
            SuiteTaskGroupSpec(
                group_id='embodied_tasks',
                title='Embodied Tasks',
                external_task_names=('babyai',),
                note='当前 external root 已支持，但不纳入 agent suite 第一波 continual 化。',
                selected_for_initial_crl_wave=False,
            ),
        ),
    ),
)


def build_suite_indexes(
    suite_specs: tuple[SuiteSpec, ...],
) -> MappingProxyType[str, SuiteSpec]:
    suite_specs_by_id: dict[str, SuiteSpec] = {}
    for spec in suite_specs:
        if spec.suite_id in suite_specs_by_id:
            raise ValueError(f'duplicate suite_id detected: {spec.suite_id!r}')
        suite_specs_by_id[spec.suite_id] = spec
    return MappingProxyType(suite_specs_by_id)


SUITE_SPECS_BY_ID = build_suite_indexes(SUITE_SPECS)


def suite_spec_map() -> dict[str, SuiteSpec]:
    return dict(SUITE_SPECS_BY_ID)


def resolve_suite_spec(suite_id: str) -> SuiteSpec:
    return SUITE_SPECS_BY_ID[suite_id]


def resolve_suite_task_groups(
    suite_id: str,
    *,
    selected_only: bool = False,
) -> tuple[SuiteTaskGroupSpec, ...]:
    groups = resolve_suite_spec(suite_id).task_groups
    if not selected_only:
        return groups
    return tuple(
        group
        for group in groups
        if group.selected_for_initial_crl_wave
    )
