"""Continual Reasoning Gym unified benchmark layer."""

from __future__ import annotations

from continual_reasoning_gym._lazy_exports import build_lazy_exports

EXPORT_MAP = {
    'BASE_PROBE_TASKS': (
        'continual_reasoning_gym.base_ability',
        'BASE_PROBE_TASKS',
    ),
    'BaseProbeTask': ('continual_reasoning_gym.base_ability', 'BaseProbeTask'),
    'BenchmarkResultBundle': (
        'continual_reasoning_gym.evaluation',
        'BenchmarkResultBundle',
    ),
    'EvalPlan': ('continual_reasoning_gym.evaluation', 'EvalPlan'),
    'GenericLaunchConfig': (
        'continual_reasoning_gym.orchestration.launch',
        'GenericLaunchConfig',
    ),
    'LaunchPlan': ('continual_reasoning_gym.orchestration.launch', 'LaunchPlan'),
    'METHOD_SPECS': ('continual_reasoning_gym.core.methods', 'METHOD_SPECS'),
    'MethodSpec': ('continual_reasoning_gym.core.methods', 'MethodSpec'),
    'OSFTConfig': ('continual_reasoning_gym.core.adapters.osft.config', 'OSFTConfig'),
    'OSFTLaunchConfig': ('continual_reasoning_gym.orchestration.launch', 'OSFTLaunchConfig'),
    'SplitLoRAConfig': (
        'continual_reasoning_gym.core.adapters.splitlora',
        'SplitLoRAConfig',
    ),
    'StageIncrementalProtocol': (
        'continual_reasoning_gym.core.protocol',
        'StageIncrementalProtocol',
    ),
    'TaskAdapterState': (
        'continual_reasoning_gym.core.adapters.splitlora',
        'TaskAdapterState',
    ),
    'average_accuracy': (
        'continual_reasoning_gym.evaluation',
        'average_accuracy',
    ),
    'backward_transfer': (
        'continual_reasoning_gym.evaluation',
        'backward_transfer',
    ),
    'base_capability_forgetting': (
        'continual_reasoning_gym.evaluation',
        'base_capability_forgetting',
    ),
    'build_eval_target_steps': (
        'continual_reasoning_gym.evaluation',
        'build_eval_target_steps',
    ),
    'continual_learning_metrics': (
        'continual_reasoning_gym.evaluation',
        'continual_learning_metrics',
    ),
    'current_repo_root': (
        'continual_reasoning_gym.orchestration.launch',
        'current_repo_root',
    ),
    'current_task_name': (
        'continual_reasoning_gym.core.task_lifecycle',
        'current_task_name',
    ),
    'current_task_score': (
        'continual_reasoning_gym.evaluation',
        'current_task_score',
    ),
    'evaluate_checkpoint_cl': (
        'continual_reasoning_gym.evaluation',
        'evaluate_checkpoint_cl',
    ),
    'extract_primary_metric': (
        'continual_reasoning_gym.evaluation',
        'extract_primary_metric',
    ),
    'forward_transfer': (
        'continual_reasoning_gym.evaluation',
        'forward_transfer',
    ),
    'install_task_switch_hook': (
        'continual_reasoning_gym.core.task_lifecycle',
        'install_task_switch_hook',
    ),
    'list_global_steps': (
        'continual_reasoning_gym.evaluation',
        'list_global_steps',
    ),
    'method_ids_by_family': (
        'continual_reasoning_gym.core.methods',
        'method_ids_by_family',
    ),
    'method_spec_map': ('continual_reasoning_gym.core.methods', 'method_spec_map'),
    'normalize_method_payload': (
        'continual_reasoning_gym.evaluation',
        'normalize_method_payload',
    ),
    'plan_eval': ('continual_reasoning_gym.evaluation', 'plan_eval'),
    'plan_generic_launch': (
        'continual_reasoning_gym.orchestration.launch',
        'plan_generic_launch',
    ),
    'plan_osft_launch': ('continual_reasoning_gym.orchestration.launch', 'plan_osft_launch'),
    'plan_splitlora_launch': (
        'continual_reasoning_gym.orchestration.launch',
        'plan_splitlora_launch',
    ),
    'prepare_run_layout': (
        'continual_reasoning_gym.orchestration.launch',
        'prepare_run_layout',
    ),
    'resolve_initial_task_name': (
        'continual_reasoning_gym.core.task_lifecycle',
        'resolve_initial_task_name',
    ),
    'resolve_method_repo_root': (
        'continual_reasoning_gym.orchestration.launch',
        'resolve_method_repo_root',
    ),
    'select_target_steps': (
        'continual_reasoning_gym.evaluation',
        'select_target_steps',
    ),
    'write_eval_plan': (
        'continual_reasoning_gym.evaluation',
        'write_eval_plan',
    ),
    'write_launch_plan': (
        'continual_reasoning_gym.orchestration.launch',
        'write_launch_plan',
    ),
    'write_normalized_outputs': (
        'continual_reasoning_gym.evaluation',
        'write_normalized_outputs',
    ),
}

__all__, __getattr__, __dir__ = build_lazy_exports(
    __name__,
    globals(),
    EXPORT_MAP,
)
