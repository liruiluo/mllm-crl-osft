"""Continual Reasoning Gym unified benchmark layer."""

from continual_reasoning_gym.base_probes import BASE_PROBE_TASKS, BaseProbeTask
from continual_reasoning_gym.methods import METHOD_SPECS, MethodSpec, method_ids_by_family
from continual_reasoning_gym.metrics import (
    average_accuracy,
    backward_transfer,
    base_capability_forgetting,
    current_task_score,
    forward_transfer,
)
from continual_reasoning_gym.protocol import StageIncrementalProtocol
from continual_reasoning_gym.results import BenchmarkResultBundle

__all__ = [
    'BASE_PROBE_TASKS',
    'BaseProbeTask',
    'METHOD_SPECS',
    'MethodSpec',
    'BenchmarkResultBundle',
    'StageIncrementalProtocol',
    'average_accuracy',
    'backward_transfer',
    'base_capability_forgetting',
    'current_task_score',
    'forward_transfer',
    'method_ids_by_family',
]
