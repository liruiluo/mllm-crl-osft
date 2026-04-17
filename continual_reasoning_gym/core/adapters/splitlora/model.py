"""Model-level SplitLoRA lifecycle helpers."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

from continual_reasoning_gym.core.adapters.splitlora.config import SplitLoRAConfig
from continual_reasoning_gym.core.adapters.splitlora.state import (
    AdapterSlot,
    TaskAdapterState,
)
from continual_reasoning_gym.core.adapters.splitlora.subspace import SubspaceTracker

if TYPE_CHECKING:
    from collections.abc import Iterator

SPLITLORA_CONFIG_ATTR = '_splitlora_config'
SPLITLORA_STATE_ATTR = '_splitlora_state'
SPLITLORA_TRACKER_ATTR = '_splitlora_tracker'


def is_peft_model(model: object) -> bool:
    return all(
        hasattr(model, attr)
        for attr in ('peft_config', 'set_adapter')
    )


def attach_splitlora_runtime(
    model: object,
    config: SplitLoRAConfig | None = None,
) -> TaskAdapterState:
    if config is not None:
        setattr(model, SPLITLORA_CONFIG_ATTR, config)
    state = getattr(model, SPLITLORA_STATE_ATTR, None)
    if state is None:
        state = TaskAdapterState()
        setattr(model, SPLITLORA_STATE_ATTR, state)
    if getattr(model, SPLITLORA_TRACKER_ATTR, None) is None:
        setattr(model, SPLITLORA_TRACKER_ATTR, SubspaceTracker())
    return state


def get_splitlora_config(model: object) -> SplitLoRAConfig | None:
    return getattr(model, SPLITLORA_CONFIG_ATTR, None)


def get_splitlora_state(model: object) -> TaskAdapterState:
    return attach_splitlora_runtime(model)


def get_splitlora_tracker(model: object) -> SubspaceTracker:
    attach_splitlora_runtime(model)
    return getattr(model, SPLITLORA_TRACKER_ATTR)


def transition_task(
    model: object,
    task_name: str,
    config: SplitLoRAConfig | None = None,
) -> dict[str, object]:
    require_peft_model(model)
    runtime_config = config or get_splitlora_config(model) or SplitLoRAConfig()
    state = attach_splitlora_runtime(model, runtime_config)
    tracker = get_splitlora_tracker(model)

    previous_task = state.active_task
    finalized_previous = None
    if previous_task is not None and previous_task != task_name:
        previous_slot = ensure_task_slot(state, previous_task)
        if previous_slot.finalized:
            raise ValueError(
                f'Task {previous_task!r} is already finalized; repeated task '
                'visits are not supported by the current SplitLoRA schedule.'
            )
        finalized_previous = finalize_task(
            model,
            previous_task,
            runtime_config,
        )
    finalized_summary = summarize_layer_summaries(finalized_previous)

    slot = ensure_task_slot(state, task_name)
    if not slot.initialized:
        prepare_task(model, task_name, runtime_config)
    elif slot.finalized:
        if not runtime_config.allow_task_reuse:
            raise ValueError(
                f'Task {task_name!r} has already been finalized. Set '
                '`splitlora.allow_task_reuse=true` only if you explicitly '
                'want '
                'to revisit tasks.'
            )
        resume_task(model, task_name, runtime_config)
    else:
        state.activate(task_name)
        model.set_adapter(slot.adapter_name)

    return {
        'task_name': task_name,
        'task_index': slot.task_index,
        'finalized_previous_task': (
            previous_task if finalized_previous is not None else None
        ),
        'finalized_layers': finalized_previous or [],
        'finalized_summary': finalized_summary,
        'tracker_size': len(tracker.snapshots),
    }


def prepare_task(
    model: object,
    task_name: str,
    config: SplitLoRAConfig | None = None,
) -> str:
    require_peft_model(model)
    runtime_config = config or get_splitlora_config(model) or SplitLoRAConfig()
    state = attach_splitlora_runtime(model, runtime_config)
    slot = ensure_task_slot(state, task_name)
    model.set_adapter(slot.adapter_name)
    for layer in iter_splitlora_layers(model):
        layer.prepare_for_task(
            slot.task_index,
            adapter_name=slot.adapter_name,
            reset_adapter=True,
        )

    state.activate(task_name)
    state.mark_initialized(task_name)
    state.freeze_inactive()
    return slot.adapter_name


def resume_task(
    model: object,
    task_name: str,
    config: SplitLoRAConfig | None = None,
) -> str:
    require_peft_model(model)
    runtime_config = config or get_splitlora_config(model) or SplitLoRAConfig()
    state = attach_splitlora_runtime(model, runtime_config)
    slot = ensure_task_slot(state, task_name)

    model.set_adapter(slot.adapter_name)
    for layer in iter_splitlora_layers(model):
        layer.prepare_for_task(
            slot.task_index,
            adapter_name=slot.adapter_name,
            reset_adapter=False,
        )

    state.activate(task_name)
    state.mark_initialized(task_name)
    state.freeze_inactive()
    return slot.adapter_name


def finalize_task(
    model: object,
    task_name: str,
    config: SplitLoRAConfig | None = None,
) -> list[dict[str, object]]:
    require_peft_model(model)
    runtime_config = config or get_splitlora_config(model) or SplitLoRAConfig()
    state = attach_splitlora_runtime(model, runtime_config)
    tracker = get_splitlora_tracker(model)
    slot = ensure_task_slot(state, task_name)

    model.set_adapter(slot.adapter_name)

    summaries: list[dict[str, object]] = []
    for layer_name, layer in iter_named_splitlora_layers(model):
        summary = layer.finalize_for_task(
            slot.task_index,
            adapter_name=slot.adapter_name,
        )
        summary['layer_name'] = layer_name
        summaries.append(summary)
        tracker.record(
            task_name=task_name,
            layer_name=layer_name,
            basis_dim=int(summary['basis_dim']),
            num_samples=int(summary['num_samples']),
            split_index=int(summary['split_index']),
            retained_energy=float(summary['retained_energy']),
        )

    state.mark_finalized(task_name)
    return summaries


def describe_splitlora_model(model: object) -> dict[str, object]:
    if not is_peft_model(model):
        return {'enabled': False, 'reason': 'model is not a PEFT model'}

    state = attach_splitlora_runtime(model)
    tracker = get_splitlora_tracker(model)
    return {
        'enabled': True,
        'adapters': list(getattr(model, 'peft_config', {}).keys()),
        'state': state.to_dict(),
        'layers': [
            {
                'layer_name': name,
                **layer.describe_splitlora_state(),
            }
            for name, layer in iter_named_splitlora_layers(model)
        ],
        'subspace_history': tracker.to_dict(),
    }


def summarize_layer_summaries(
    summaries: list[dict[str, object]] | None,
) -> dict[str, object] | None:
    if not summaries:
        return None

    basis_dims = [int(item['basis_dim']) for item in summaries]
    num_samples = [int(item['num_samples']) for item in summaries]
    retained_energies = [float(item['retained_energy']) for item in summaries]
    split_indices = [int(item['split_index']) for item in summaries]
    layer_names = [
        str(item['layer_name'])
        for item in summaries
        if int(item['basis_dim']) > 0 and 'layer_name' in item
    ]
    return {
        'layer_count': len(summaries),
        'nonzero_basis_layers': sum(1 for value in basis_dims if value > 0),
        'max_basis_dim': max(basis_dims),
        'mean_basis_dim': sum(basis_dims) / len(basis_dims),
        'max_num_samples': max(num_samples),
        'mean_num_samples': sum(num_samples) / len(num_samples),
        'min_split_index': min(split_indices),
        'max_split_index': max(split_indices),
        'mean_retained_energy': (
            sum(retained_energies) / len(retained_energies)
        ),
        'example_nonzero_layers': layer_names[:3],
    }


def iter_splitlora_layers(model: object) -> Iterator[object]:
    for _, layer in iter_named_splitlora_layers(model):
        yield layer


def iter_named_splitlora_layers(model: object) -> Iterator[tuple[str, object]]:
    splitlora_linear_types: tuple[type, ...] = ()
    try:
        splitlora_linear = (importlib.import_module(
                'continual_reasoning_gym.core.adapters.splitlora.layer'
            )).SplitLoRALinear
        splitlora_linear_types = (splitlora_linear,)
    except Exception:  # pragma: no cover
        splitlora_linear_types = ()

    for name, module in model.named_modules():
        if (
            splitlora_linear_types
            and isinstance(module, splitlora_linear_types)
        ):
            yield name, module
            continue
        if all(
            hasattr(module, attr)
            for attr in (
                'prepare_for_task',
                'finalize_for_task',
                'describe_splitlora_state',
            )
        ):
            yield name, module


def restore_runtime_state(
    model: object,
    state: TaskAdapterState,
    tracker: SubspaceTracker | None = None,
    config: SplitLoRAConfig | None = None,
) -> None:
    setattr(model, SPLITLORA_STATE_ATTR, state)
    if config is not None:
        setattr(model, SPLITLORA_CONFIG_ATTR, config)
    if tracker is None:
        tracker = SubspaceTracker()
    setattr(model, SPLITLORA_TRACKER_ATTR, tracker)
    if is_peft_model(model):
        state = get_splitlora_state(model)
        if state.active_task is not None:
            active_adapter_name = state.adapter_for_task(state.active_task)
            model.set_adapter(active_adapter_name)
        else:
            model.set_adapter('default')


def require_peft_model(model: object) -> None:
    if not is_peft_model(model):
        raise TypeError('SplitLoRA lifecycle expects a PEFT model instance.')


def ensure_task_slot(
    state: TaskAdapterState,
    task_name: str,
) -> AdapterSlot:
    if task_name in state.slots:
        return state.ensure_task(task_name)
    return state.ensure_task(task_name, adapter_name='default')
