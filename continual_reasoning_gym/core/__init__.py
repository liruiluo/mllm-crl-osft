from __future__ import annotations

from continual_reasoning_gym._lazy_exports import build_lazy_exports

EXPORT_MAP = {
    'CANONICAL_BASELINE_TASK_CONFIG_NAME': (
        'continual_reasoning_gym.core.protocol',
        'CANONICAL_BASELINE_TASK_CONFIG_NAME',
    ),
    'METHOD_SPECS': ('continual_reasoning_gym.core.methods', 'METHOD_SPECS'),
    'MethodSpec': ('continual_reasoning_gym.core.methods', 'MethodSpec'),
    'SCRIPT_BACKED_BASELINE_METHOD_IDS': (
        'continual_reasoning_gym.core.protocol',
        'SCRIPT_BACKED_BASELINE_METHOD_IDS',
    ),
    'StageIncrementalProtocol': (
        'continual_reasoning_gym.core.protocol',
        'StageIncrementalProtocol',
    ),
    'build_canonical_baseline_defaults': (
        'continual_reasoning_gym.core.protocol',
        'build_canonical_baseline_defaults',
    ),
    'build_canonical_baseline_runtime_defaults': (
        'continual_reasoning_gym.core.protocol',
        'build_canonical_baseline_runtime_defaults',
    ),
    'build_canonical_common_defaults': (
        'continual_reasoning_gym.core.protocol',
        'build_canonical_common_defaults',
    ),
    'build_canonical_protocol_reference': (
        'continual_reasoning_gym.core.protocol',
        'build_canonical_protocol_reference',
    ),
    'current_task_name': (
        'continual_reasoning_gym.core.task_lifecycle',
        'current_task_name',
    ),
    'install_task_switch_hook': (
        'continual_reasoning_gym.core.task_lifecycle',
        'install_task_switch_hook',
    ),
    'load_and_merge_task_config': (
        'continual_reasoning_gym.core.task_config',
        'load_and_merge_task_config',
    ),
    'method_ids_by_family': (
        'continual_reasoning_gym.core.methods',
        'method_ids_by_family',
    ),
    'method_spec_map': (
        'continual_reasoning_gym.core.methods',
        'method_spec_map',
    ),
    'SUITE_SPECS': ('continual_reasoning_gym.core.suites', 'SUITE_SPECS'),
    'SuiteSpec': ('continual_reasoning_gym.core.suites', 'SuiteSpec'),
    'SuiteTaskGroupSpec': (
        'continual_reasoning_gym.core.suites',
        'SuiteTaskGroupSpec',
    ),
    'resolve_suite_spec': (
        'continual_reasoning_gym.core.suites',
        'resolve_suite_spec',
    ),
    'resolve_suite_task_groups': (
        'continual_reasoning_gym.core.suites',
        'resolve_suite_task_groups',
    ),
    'suite_spec_map': (
        'continual_reasoning_gym.core.suites',
        'suite_spec_map',
    ),
    'resolve_initial_task_name': (
        'continual_reasoning_gym.core.task_lifecycle',
        'resolve_initial_task_name',
    ),
}

__all__, __getattr__, __dir__ = build_lazy_exports(
    __name__,
    globals(),
    EXPORT_MAP,
)
