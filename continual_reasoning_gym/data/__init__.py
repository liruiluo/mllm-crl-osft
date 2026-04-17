from __future__ import annotations

from continual_reasoning_gym._lazy_exports import build_lazy_exports

EXPORT_MAP = {
    'CrlTaskSwitchingDataset': (
        'continual_reasoning_gym.data.crl_datasets',
        'CrlTaskSwitchingDataset',
    ),
    'MathCrlTaskSwitchingDataset': (
        'continual_reasoning_gym.data.crl_datasets',
        'MathCrlTaskSwitchingDataset',
    ),
    'OSFTReasoningGymRunner': (
        'continual_reasoning_gym.data.reasoning_gym_runner',
        'OSFTReasoningGymRunner',
    ),
    'ReasoningGymTaskRunner': (
        'continual_reasoning_gym.data.reasoning_gym_runner',
        'ReasoningGymTaskRunner',
    ),
    'build_task_score_summary': (
        'continual_reasoning_gym.data.reasoning_gym_runner',
        'build_task_score_summary',
    ),
    'prepare_datasets': (
        'continual_reasoning_gym.data.datasets',
        'prepare_datasets',
    ),
}

__all__, __getattr__, __dir__ = build_lazy_exports(
    __name__,
    globals(),
    EXPORT_MAP,
)
