from __future__ import annotations

import shlex
import sys
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

from continual_reasoning_gym.integration.runtime_paths import (
    resolve_default_hydra_searchpath,
)

DEFAULT_TARGET_MODULES = (
    'q_proj',
    'k_proj',
    'v_proj',
    'o_proj',
)
DEFAULT_TARGET_MODULES_WITH_MLP = (
    *DEFAULT_TARGET_MODULES,
    'gate_proj',
    'up_proj',
    'down_proj',
)
DEFAULT_SPLITLORA_ENABLED = True
DEFAULT_INCLUDE_MLP = False
DEFAULT_SUBSPACE_UPDATES = True
DEFAULT_ALLOW_TASK_REUSE = False
DEFAULT_SPLITLORA_RANK = 128
DEFAULT_SPLITLORA_ALPHA = 128.0
DEFAULT_SPLITLORA_SPLIT_ALPHA = 10.0
DEFAULT_SPLITLORA_MAX_BASIS_SIZE = 32
DEFAULT_SPLITLORA_BASIS_CAP_POLICY = 'head'
MIN_BASIS_MATRIX_DIMS = 2


def build_target_module_list(
    *,
    include_mlp: bool = False,
) -> tuple[str, ...]:
    if include_mlp:
        return DEFAULT_TARGET_MODULES_WITH_MLP
    return DEFAULT_TARGET_MODULES


def mapping_get(payload: Any, key: str, default: Any) -> Any:
    if hasattr(payload, 'get'):
        return payload.get(key, default)
    return getattr(payload, key, default)


def mapping_get_bool(payload: Any, key: str, *, default: bool) -> bool:
    return bool(mapping_get(payload, key, default))


def normalize_target_modules(
    value: Any,
    *,
    include_mlp: bool = False,
) -> tuple[str, ...] | None:
    default_value = (
        build_target_module_list(include_mlp=True)
        if include_mlp
        else None
    )
    if value in (None, '', ()):
        return default_value
    if isinstance(value, str):
        if value == 'all-linear':
            return None
        parts = [part.strip() for part in value.split(',')]
        normalized = tuple(part for part in parts if part)
        return normalized or default_value
    if isinstance(value, Iterable):
        normalized = tuple(str(part) for part in value)
        return normalized or default_value
    return (str(value),)


def normalize_basis_cap_policy(value: Any) -> str:
    policy = str(value).strip().lower()
    if policy not in {'head', 'tail'}:
        raise ValueError(
            "splitlora.basis_cap_policy must be 'head' or 'tail', "
            f'got {value!r}'
        )
    return policy


@dataclass(frozen=True)
class SplitLoRAConfig:
    enabled: bool = DEFAULT_SPLITLORA_ENABLED
    rank: int = DEFAULT_SPLITLORA_RANK
    alpha: float = DEFAULT_SPLITLORA_ALPHA
    split_alpha: float = DEFAULT_SPLITLORA_SPLIT_ALPHA
    dropout: float = 0.0
    include_mlp: bool = DEFAULT_INCLUDE_MLP
    init_strategy: str = 'lora_zero_b'
    enable_subspace_updates: bool = DEFAULT_SUBSPACE_UPDATES
    adapter_name_prefix: str = 'task_'
    initial_task_name: str = 'task_0'
    feature_sample_size: int = 64
    feature_sample_per_step: int = 16
    max_basis_size: int = DEFAULT_SPLITLORA_MAX_BASIS_SIZE
    basis_cap_policy: str = DEFAULT_SPLITLORA_BASIS_CAP_POLICY
    allow_task_reuse: bool = DEFAULT_ALLOW_TASK_REUSE
    target_modules: tuple[str, ...] | None = None

    @classmethod
    def from_mapping(cls, payload: Any) -> SplitLoRAConfig:
        if payload is None:
            return cls()

        include_mlp = mapping_get_bool(
            payload,
            'include_mlp',
            default=DEFAULT_INCLUDE_MLP,
        )
        target_modules = normalize_target_modules(
            mapping_get(payload, 'target_modules', None),
            include_mlp=include_mlp,
        )
        return cls(
            enabled=mapping_get_bool(
                payload,
                'enabled',
                default=DEFAULT_SPLITLORA_ENABLED,
            ),
            rank=int(
                mapping_get(payload, 'rank', DEFAULT_SPLITLORA_RANK)
            ),
            alpha=float(
                mapping_get(payload, 'alpha', DEFAULT_SPLITLORA_ALPHA)
            ),
            split_alpha=float(
                mapping_get(
                    payload,
                    'split_alpha',
                    DEFAULT_SPLITLORA_SPLIT_ALPHA,
                )
            ),
            dropout=float(mapping_get(payload, 'dropout', 0.0)),
            include_mlp=include_mlp,
            init_strategy=str(
                mapping_get(payload, 'init_strategy', 'lora_zero_b')
            ),
            enable_subspace_updates=mapping_get_bool(
                payload,
                'enable_subspace_updates',
                default=DEFAULT_SUBSPACE_UPDATES,
            ),
            adapter_name_prefix=str(
                mapping_get(payload, 'adapter_name_prefix', 'task_')
            ),
            initial_task_name=str(
                mapping_get(payload, 'initial_task_name', 'task_0')
            ),
            feature_sample_size=int(
                mapping_get(payload, 'feature_sample_size', 64)
            ),
            feature_sample_per_step=int(
                mapping_get(payload, 'feature_sample_per_step', 16)
            ),
            max_basis_size=int(
                mapping_get(
                    payload,
                    'max_basis_size',
                    DEFAULT_SPLITLORA_MAX_BASIS_SIZE,
                )
            ),
            basis_cap_policy=normalize_basis_cap_policy(
                mapping_get(
                    payload,
                    'basis_cap_policy',
                    DEFAULT_SPLITLORA_BASIS_CAP_POLICY,
                )
            ),
            allow_task_reuse=mapping_get_bool(
                payload,
                'allow_task_reuse',
                default=DEFAULT_ALLOW_TASK_REUSE,
            ),
            target_modules=target_modules,
        )


def compute_splitlora_basis(
    activation_matrix,
    *,
    alpha: float,
    task_index: int,
    max_basis_size: int,
    basis_cap_policy: str = 'tail',
):
    if torch is None:  # pragma: no cover
        raise RuntimeError('torch is required for SplitLoRA basis updates')

    if activation_matrix.ndim != MIN_BASIS_MATRIX_DIMS:
        raise ValueError(
            'SplitLoRA activation matrix must be rank-2, got shape '
            f'{tuple(activation_matrix.shape)}'
        )
    if activation_matrix.shape[0] != activation_matrix.shape[1]:
        raise ValueError(
            'SplitLoRA activation matrix must be square, got shape '
            f'{tuple(activation_matrix.shape)}'
        )
    if activation_matrix.numel() == 0:
        return torch.empty(
            activation_matrix.shape[0],
            0,
            device=activation_matrix.device,
        ), {
            'basis_dim': 0,
            'num_samples': 0,
            'split_index': -1,
            'retained_energy': 0.0,
        }

    matrix = activation_matrix.float()
    if not torch.count_nonzero(matrix):
        return torch.empty(
            activation_matrix.shape[0],
            0,
            device=activation_matrix.device,
        ), {
            'basis_dim': 0,
            'num_samples': 0,
            'split_index': -1,
            'retained_energy': 0.0,
        }

    left_vectors, singular_values, _ = torch.linalg.svd(
        matrix,
        full_matrices=False,
    )
    total_energy = float(singular_values.sum().item())
    if total_energy <= 0:
        return torch.empty(
            activation_matrix.shape[0],
            0,
            device=activation_matrix.device,
        ), {
            'basis_dim': 0,
            'num_samples': 0,
            'split_index': -1,
            'retained_energy': 0.0,
        }

    sval_ratio = singular_values / singular_values.sum()
    effective_dim = int(singular_values.shape[0])
    indices = torch.arange(effective_dim, device=matrix.device)
    rank_penalty = (effective_dim - indices.float()) / max(effective_dim, 1)
    objective = (
        (task_index + 1) * (1 - torch.cumsum(sval_ratio, dim=-1))
        - alpha * rank_penalty
    )
    split_index = int(torch.argmin(objective).item())
    start_index = min(max(split_index, 1) + 1, effective_dim)
    basis = left_vectors[:, start_index:]

    if max_basis_size > 0 and basis.shape[1] > max_basis_size:
        if basis_cap_policy == 'head':
            basis = basis[:, :max_basis_size]
        elif basis_cap_policy == 'tail':
            basis = basis[:, -max_basis_size:]
        else:
            raise ValueError(
                "SplitLoRA basis_cap_policy must be 'head' or 'tail', "
                f'got {basis_cap_policy!r}'
            )

    retained_energy = 0.0
    if start_index < effective_dim:
        retained_energy = float(sval_ratio[start_index:].sum().item())

    return basis.contiguous(), {
        'basis_dim': int(basis.shape[1]),
        'num_samples': 0,
        'split_index': split_index,
        'retained_energy': retained_energy,
    }


@dataclass(frozen=True)
class SplitLoRALaunchConfig:
    experiment_name: str
    task_config: Path
    model_path: str
    output_dir: Path
    trainer_config_name: str = 'ppo_trainer'
    hydra_searchpath: str = field(
        default_factory=resolve_default_hydra_searchpath
    )
    python_module: str = 'continual_reasoning_gym.core.adapters.splitlora.train'
    project_name: str = 'splitlora_crl'
    loggers: tuple[str, ...] = ('console', 'wandb')
    splitlora: SplitLoRAConfig = field(default_factory=SplitLoRAConfig)
    custom_reward_function: str = 'pkg://continual_reasoning_gym.integration.reward_bridge'
    extra_overrides: tuple[str, ...] = field(default_factory=tuple)

    def hydra_overrides(self) -> list[str]:
        checkpoints_dir = self.output_dir / 'checkpoints'
        hydra_dir = self.output_dir / 'hydra'
        overrides = [
            f'++task_config={self.task_config.resolve()}',
            f'actor_rollout_ref.model.path={self.model_path}',
            f'actor_rollout_ref.model.lora_rank={self.splitlora.rank}',
            f'actor_rollout_ref.model.lora_alpha={int(self.splitlora.alpha)}',
            f'trainer.project_name={self.project_name}',
            f'trainer.experiment_name={self.experiment_name}',
            f'trainer.default_local_dir={checkpoints_dir}',
            f'hydra.run.dir={hydra_dir}',
            f'trainer.logger={format_hydra_list(self.loggers)}',
            f'custom_reward_function.path={self.custom_reward_function}',
            f'hydra.searchpath=[{self.hydra_searchpath}]',
            '++actor_rollout_ref.model.lora.splitlora.enabled=true',
            f'++actor_rollout_ref.model.lora.splitlora.rank={self.splitlora.rank}',
            f'++actor_rollout_ref.model.lora.splitlora.alpha={self.splitlora.alpha}',
            '++actor_rollout_ref.model.lora.splitlora.split_alpha='
            f'{self.splitlora.split_alpha}',
            f'++actor_rollout_ref.model.lora.splitlora.dropout={self.splitlora.dropout}',
            '++actor_rollout_ref.model.lora.splitlora.include_mlp='
            f'{str(self.splitlora.include_mlp).lower()}',
            '++actor_rollout_ref.model.lora.splitlora.enable_subspace_updates='
            f'{str(self.splitlora.enable_subspace_updates).lower()}',
            '++actor_rollout_ref.model.lora.splitlora.adapter_name_prefix='
            f'{self.splitlora.adapter_name_prefix}',
            '++actor_rollout_ref.model.lora.splitlora.initial_task_name='
            f'{self.splitlora.initial_task_name}',
            '++actor_rollout_ref.model.lora.splitlora.feature_sample_size='
            f'{self.splitlora.feature_sample_size}',
            '++actor_rollout_ref.model.lora.splitlora.feature_sample_per_step='
            f'{self.splitlora.feature_sample_per_step}',
            '++actor_rollout_ref.model.lora.splitlora.max_basis_size='
            f'{self.splitlora.max_basis_size}',
            '++actor_rollout_ref.model.lora.splitlora.basis_cap_policy='
            f'{self.splitlora.basis_cap_policy}',
            '++actor_rollout_ref.model.lora.splitlora.allow_task_reuse='
            f'{str(self.splitlora.allow_task_reuse).lower()}',
        ]
        if self.splitlora.target_modules is not None:
            target_modules_literal = format_hydra_list(
                self.splitlora.target_modules
            )
            target_modules_pattern = format_target_module_pattern(
                self.splitlora.target_modules
            )
            overrides.extend(
                [
                    'actor_rollout_ref.model.target_modules='
                    f'{target_modules_pattern}',
                    '++actor_rollout_ref.model.lora.splitlora.target_modules='
                    f'{target_modules_literal}',
                ]
            )
        overrides.extend(self.extra_overrides)
        return overrides


def build_launch_command(
    python_module: str,
    trainer_config_name: str,
    hydra_overrides: list[str],
) -> list[str]:
    command = [
        sys.executable,
        '-m',
        python_module,
        '--config-name',
        trainer_config_name,
        '--',
    ]
    command.extend(hydra_overrides)
    return command


def format_launch_command(command: list[str]) -> str:
    return shlex.join(command)


def format_hydra_list(values: tuple[str, ...]) -> str:
    return '[' + ','.join(values) + ']'


def format_target_module_pattern(values: tuple[str, ...]) -> str:
    suffixes = '|'.join(values)
    return f'".*({suffixes})$"'
