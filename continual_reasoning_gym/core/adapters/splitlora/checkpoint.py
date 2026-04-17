"""Checkpoint helpers for task-aware SplitLoRA state."""

from __future__ import annotations

import json
from pathlib import Path

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

from continual_reasoning_gym.core.adapters.splitlora.model import (
    describe_splitlora_model,
    iter_named_splitlora_layers,
    restore_runtime_state,
)
from continual_reasoning_gym.core.adapters.splitlora.state import TaskAdapterState
from continual_reasoning_gym.core.adapters.splitlora.subspace import SubspaceTracker


def save_state(path: str | Path, state: TaskAdapterState) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(state.to_dict(), indent=2, sort_keys=True),
        encoding='utf-8',
    )
    return output_path


def load_state(path: str | Path) -> TaskAdapterState:
    payload = json.loads(Path(path).read_text(encoding='utf-8'))
    return TaskAdapterState.from_dict(payload)


def save_runtime_state(path: str | Path, model: object) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = describe_splitlora_model(model)
    output_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding='utf-8',
    )
    return output_path


def load_runtime_state(path: str | Path, model: object) -> None:
    payload = json.loads(Path(path).read_text(encoding='utf-8'))
    state = TaskAdapterState.from_dict(payload.get('state', {}))
    tracker = SubspaceTracker()
    for snapshot in payload.get('subspace_history', []):
        tracker.record(
            task_name=str(snapshot['task_name']),
            layer_name=str(snapshot['layer_name']),
            basis_dim=int(snapshot['basis_dim']),
            num_samples=int(snapshot['num_samples']),
            split_index=int(snapshot['split_index']),
            retained_energy=float(snapshot['retained_energy']),
        )
    restore_runtime_state(model, state=state, tracker=tracker)


def prime_runtime_state(path: str | Path, model: object) -> None:
    if torch is None:  # pragma: no cover
        raise RuntimeError(
            'torch is required to prime SplitLoRA runtime state'
        )

    payload = json.loads(Path(path).read_text(encoding='utf-8'))
    basis_dims = {
        str(layer['layer_name']): int(layer.get('basis_dim', 0))
        for layer in payload.get('layers', [])
    }
    for layer_name, layer in iter_named_splitlora_layers(model):
        basis_dim = basis_dims.get(layer_name, 0)
        if not hasattr(layer, 'splitlora_feature_basis'):
            continue
        base_weight = layer.get_base_layer().weight
        layer.splitlora_feature_basis = torch.empty(
            layer.in_features,
            basis_dim,
            device=base_weight.device,
            dtype=base_weight.dtype,
        )
