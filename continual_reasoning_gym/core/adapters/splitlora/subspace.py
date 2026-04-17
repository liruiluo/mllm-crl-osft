"""Subspace tracking utilities for SplitLoRA."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from continual_reasoning_gym.core.adapters.splitlora.utils import compute_splitlora_basis


@dataclass
class SubspaceSnapshot:
    task_name: str
    layer_name: str
    basis_dim: int = 0
    num_samples: int = 0
    split_index: int = -1
    retained_energy: float = 0.0


@dataclass
class SubspaceTracker:
    snapshots: list[SubspaceSnapshot] = field(default_factory=list)

    def record(
        self,
        task_name: str,
        layer_name: str,
        basis_dim: int,
        num_samples: int,
        split_index: int,
        retained_energy: float,
    ) -> None:
        self.snapshots.append(
            SubspaceSnapshot(
                task_name=task_name,
                layer_name=layer_name,
                basis_dim=basis_dim,
                num_samples=num_samples,
                split_index=split_index,
                retained_energy=retained_energy,
            )
        )

    def to_dict(self) -> list[dict[str, Any]]:
        return [
            {
                'task_name': snapshot.task_name,
                'layer_name': snapshot.layer_name,
                'basis_dim': snapshot.basis_dim,
                'num_samples': snapshot.num_samples,
                'split_index': snapshot.split_index,
                'retained_energy': snapshot.retained_energy,
            }
            for snapshot in self.snapshots
        ]
