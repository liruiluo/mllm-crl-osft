from __future__ import annotations

from continual_reasoning_gym._lazy_exports import build_lazy_exports

EXPORT_MAP = {
    'current_task_score': (
        'continual_reasoning_gym.evaluation.metrics',
        'current_task_score',
    ),
    'average_accuracy': (
        'continual_reasoning_gym.evaluation.metrics',
        'average_accuracy',
    ),
    'backward_transfer': (
        'continual_reasoning_gym.evaluation.metrics',
        'backward_transfer',
    ),
    'forward_transfer': (
        'continual_reasoning_gym.evaluation.metrics',
        'forward_transfer',
    ),
    'base_capability_forgetting': (
        'continual_reasoning_gym.evaluation.metrics',
        'base_capability_forgetting',
    ),
    'BenchmarkResultBundle': (
        'continual_reasoning_gym.evaluation.results',
        'BenchmarkResultBundle',
    ),
    'extract_base_ability_payload': (
        'continual_reasoning_gym.evaluation.normalization',
        'extract_base_ability_payload',
    ),
    'normalize_osft_offline_payload': (
        'continual_reasoning_gym.evaluation.normalization',
        'normalize_osft_offline_payload',
    ),
    'normalize_checkpoint_cl_payload': (
        'continual_reasoning_gym.evaluation.normalization',
        'normalize_checkpoint_cl_payload',
    ),
    'normalize_method_payload': (
        'continual_reasoning_gym.evaluation.normalization',
        'normalize_method_payload',
    ),
    'write_normalized_outputs': (
        'continual_reasoning_gym.evaluation.normalization',
        'write_normalized_outputs',
    ),
    'parse_visible_device_count': (
        'continual_reasoning_gym.evaluation.checkpoint_eval',
        'parse_visible_device_count',
    ),
    'detect_visible_accelerator_count': (
        'continual_reasoning_gym.evaluation.checkpoint_eval',
        'detect_visible_accelerator_count',
    ),
    'list_global_steps': (
        'continual_reasoning_gym.evaluation.checkpoint_eval',
        'list_global_steps',
    ),
    'select_target_steps': (
        'continual_reasoning_gym.evaluation.checkpoint_eval',
        'select_target_steps',
    ),
    'continual_learning_metrics': (
        'continual_reasoning_gym.evaluation.checkpoint_eval',
        'continual_learning_metrics',
    ),
    'build_eval_target_steps': (
        'continual_reasoning_gym.evaluation.checkpoint_eval',
        'build_eval_target_steps',
    ),
    'resolve_eval_task_names': (
        'continual_reasoning_gym.evaluation.checkpoint_eval',
        'resolve_eval_task_names',
    ),
    'resolve_closure_task_names': (
        'continual_reasoning_gym.evaluation.checkpoint_eval',
        'resolve_closure_task_names',
    ),
    'extract_primary_metric': (
        'continual_reasoning_gym.evaluation.checkpoint_eval',
        'extract_primary_metric',
    ),
    'build_single_task_eval_config': (
        'continual_reasoning_gym.evaluation.checkpoint_eval',
        'build_single_task_eval_config',
    ),
    'prepare_method_eval_runtime': (
        'continual_reasoning_gym.evaluation.checkpoint_eval',
        'prepare_method_eval_runtime',
    ),
    'evaluate_checkpoint_cl': (
        'continual_reasoning_gym.evaluation.checkpoint_eval',
        'evaluate_checkpoint_cl',
    ),
    'write_checkpoint_eval_output': (
        'continual_reasoning_gym.evaluation.checkpoint_eval',
        'write_checkpoint_eval_output',
    ),
    'EvalPlan': (
        'continual_reasoning_gym.evaluation.plan',
        'EvalPlan',
    ),
    'plan_eval': (
        'continual_reasoning_gym.evaluation.plan',
        'plan_eval',
    ),
    'write_eval_plan': (
        'continual_reasoning_gym.evaluation.plan',
        'write_eval_plan',
    ),
    'extract_launch_override_value': (
        'continual_reasoning_gym.evaluation.plan',
        'extract_launch_override_value',
    ),
    'TaskSwitchEvent': (
        'continual_reasoning_gym.evaluation.live_curve_audit',
        'TaskSwitchEvent',
    ),
    'TaskCurveSegment': (
        'continual_reasoning_gym.evaluation.live_curve_audit',
        'TaskCurveSegment',
    ),
    'build_task_curve_segments': (
        'continual_reasoning_gym.evaluation.live_curve_audit',
        'build_task_curve_segments',
    ),
    'audit_live_task_curves': (
        'continual_reasoning_gym.evaluation.live_curve_audit',
        'audit_live_task_curves',
    ),
}

__all__, __getattr__, __dir__ = build_lazy_exports(
    __name__,
    globals(),
    EXPORT_MAP,
)
