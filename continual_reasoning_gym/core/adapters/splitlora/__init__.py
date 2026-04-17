"""Main-repo SplitLoRA runtime core."""

from __future__ import annotations

from continual_reasoning_gym._lazy_exports import build_lazy_exports

EXPORT_MAP = {
    'AdapterSlot': (
        'continual_reasoning_gym.core.adapters.splitlora.state',
        'AdapterSlot',
    ),
    'SplitLoRAConfig': (
        'continual_reasoning_gym.core.adapters.splitlora.config',
        'SplitLoRAConfig',
    ),
    'TaskAdapterState': (
        'continual_reasoning_gym.core.adapters.splitlora.state',
        'TaskAdapterState',
    ),
    'attach_splitlora_runtime': (
        'continual_reasoning_gym.core.adapters.splitlora.model',
        'attach_splitlora_runtime',
    ),
    'build_target_module_list': (
        'continual_reasoning_gym.core.adapters.splitlora.config',
        'build_target_module_list',
    ),
    'describe_splitlora_model': (
        'continual_reasoning_gym.core.adapters.splitlora.model',
        'describe_splitlora_model',
    ),
    'finalize_task': (
        'continual_reasoning_gym.core.adapters.splitlora.model',
        'finalize_task',
    ),
    'get_splitlora_state': (
        'continual_reasoning_gym.core.adapters.splitlora.model',
        'get_splitlora_state',
    ),
    'prepare_task': (
        'continual_reasoning_gym.core.adapters.splitlora.model',
        'prepare_task',
    ),
    'restore_runtime_state': (
        'continual_reasoning_gym.core.adapters.splitlora.model',
        'restore_runtime_state',
    ),
    'transition_task': (
        'continual_reasoning_gym.core.adapters.splitlora.model',
        'transition_task',
    ),
}

__all__, __getattr__, __dir__ = build_lazy_exports(
    __name__,
    globals(),
    EXPORT_MAP,
)
