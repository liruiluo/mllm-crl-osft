from __future__ import annotations

from continual_reasoning_gym._lazy_exports import build_lazy_exports

EXPORT_MAP = {
    'GenericLaunchConfig': (
        'continual_reasoning_gym.orchestration.launch',
        'GenericLaunchConfig',
    ),
    'LaunchPlan': (
        'continual_reasoning_gym.orchestration.launch',
        'LaunchPlan',
    ),
    'OSFTLaunchConfig': (
        'continual_reasoning_gym.orchestration.launch',
        'OSFTLaunchConfig',
    ),
    'build_canonical_training_overrides': (
        'continual_reasoning_gym.orchestration.prepare',
        'build_canonical_training_overrides',
    ),
    'build_runtime_pythonpath_entries': (
        'continual_reasoning_gym.orchestration.train_entrypoint',
        'build_runtime_pythonpath_entries',
    ),
    'current_benchmark_root': (
        'continual_reasoning_gym.orchestration.run_execution',
        'current_benchmark_root',
    ),
    'current_repo_root': (
        'continual_reasoning_gym.orchestration.launch',
        'current_repo_root',
    ),
    'inject_ray_runtime_pythonpath': (
        'continual_reasoning_gym.orchestration.train_entrypoint',
        'inject_ray_runtime_pythonpath',
    ),
    'plan_generic_launch': (
        'continual_reasoning_gym.orchestration.launch',
        'plan_generic_launch',
    ),
    'plan_osft_launch': (
        'continual_reasoning_gym.orchestration.launch',
        'plan_osft_launch',
    ),
    'plan_splitlora_launch': (
        'continual_reasoning_gym.orchestration.launch',
        'plan_splitlora_launch',
    ),
    'prepare_experiment_from_payload': (
        'continual_reasoning_gym.orchestration.prepare',
        'prepare_experiment_from_payload',
    ),
    'prepare_run_layout': (
        'continual_reasoning_gym.orchestration.launch',
        'prepare_run_layout',
    ),
    'resolve_canonical_common_payload': (
        'continual_reasoning_gym.orchestration.prepare',
        'resolve_canonical_common_payload',
    ),
    'resolve_method_repo_root': (
        'continual_reasoning_gym.orchestration.launch',
        'resolve_method_repo_root',
    ),
    'resolve_payload_model_path': (
        'continual_reasoning_gym.orchestration.prepare',
        'resolve_payload_model_path',
    ),
    'run_prepared_experiment': (
        'continual_reasoning_gym.orchestration.run_execution',
        'run_prepared_experiment',
    ),
    'run_reasoning_gym_ppo': (
        'continual_reasoning_gym.orchestration.train_entrypoint',
        'run_reasoning_gym_ppo',
    ),
    'write_launch_plan': (
        'continual_reasoning_gym.orchestration.launch',
        'write_launch_plan',
    ),
}

__all__, __getattr__, __dir__ = build_lazy_exports(
    __name__,
    globals(),
    EXPORT_MAP,
)
