from __future__ import annotations

import json
import os
import shlex
import sys
from dataclasses import dataclass, field
from pathlib import Path

from continual_reasoning_gym.core.methods import method_spec_map
from continual_reasoning_gym.core.adapters.osft.config import OSFTConfig
from continual_reasoning_gym.core.protocol import (
    build_canonical_protocol_reference,
)
from continual_reasoning_gym.integration.runtime_paths import (
    build_hydra_runtime_context,
    build_model_runtime_context,
    resolve_default_hydra_searchpath,
)
from continual_reasoning_gym.core.adapters.splitlora.utils import (
    SplitLoRALaunchConfig,
    format_hydra_list,
)


@dataclass(frozen=True)
class GenericLaunchConfig:
    method_id: str
    experiment_name: str
    task_config: Path
    model_path: str
    output_dir: Path
    python_module: str
    trainer_config_name: str = 'ppo_trainer'
    hydra_searchpath: str = field(
        default_factory=resolve_default_hydra_searchpath
    )
    project_name: str = 'continual_reasoning_gym'
    loggers: tuple[str, ...] = ('console', 'wandb')
    custom_reward_function: str = 'pkg://continual_reasoning_gym.integration.reward_bridge'
    extra_overrides: tuple[str, ...] = field(default_factory=tuple)

    def hydra_overrides(self) -> list[str]:
        checkpoints_dir = self.output_dir / 'checkpoints'
        hydra_dir = self.output_dir / 'hydra'
        overrides = [
            f'++task_config={self.task_config.resolve()}',
            f'actor_rollout_ref.model.path={self.model_path}',
            f'trainer.project_name={self.project_name}',
            f'trainer.experiment_name={self.experiment_name}',
            f'trainer.default_local_dir={checkpoints_dir}',
            f'hydra.run.dir={hydra_dir}',
            f'trainer.logger={format_hydra_list(self.loggers)}',
            f'custom_reward_function.path={self.custom_reward_function}',
            f'hydra.searchpath=[{self.hydra_searchpath}]',
        ]
        overrides.extend(self.extra_overrides)
        return overrides


@dataclass(frozen=True)
class OSFTLaunchConfig(GenericLaunchConfig):
    osft: OSFTConfig = field(default_factory=OSFTConfig)

    def hydra_overrides(self) -> list[str]:
        overrides = super().hydra_overrides()
        overrides.extend(
            [
                '++actor_rollout_ref.osft.enabled=true',
                'actor_rollout_ref.actor.fsdp_config.use_orig_params=True',
                f'++actor_rollout_ref.osft.rank_ratio={self.osft.rank_ratio}',
                '++actor_rollout_ref.osft.initialize_osft='
                f'{str(self.osft.initialize_osft).lower()}',
                '++actor_rollout_ref.osft.fsdp2_lazy_init='
                f'{str(self.osft.fsdp2_lazy_init).lower()}',
                f'++actor_rollout_ref.osft.upcast_dtype={self.osft.upcast_dtype}',
                f'++actor_rollout_ref.osft.output_dtype={self.osft.output_dtype}',
                '++actor_rollout_ref.osft.require_patch_hit='
                f'{str(self.osft.require_patch_hit).lower()}',
                '++actor_rollout_ref.osft.verify_actor_only='
                f'{str(self.osft.verify_actor_only).lower()}',
                '++actor_rollout_ref.osft.log_patch_summary='
                f'{str(self.osft.log_patch_summary).lower()}',
                '++actor_rollout_ref.osft.skip_svd_on_resume='
                f'{str(self.osft.skip_svd_on_resume).lower()}',
            ]
        )
        if self.osft.target_patterns:
            target_patterns = '[' + ','.join(self.osft.target_patterns) + ']'
            overrides.append(
                f'++actor_rollout_ref.osft.target_patterns={target_patterns}'
            )
        return overrides


@dataclass(frozen=True)
class LaunchPlan:
    method_id: str
    experiment_name: str
    repo_root: Path
    run_root: Path
    python_module: str
    trainer_config_name: str
    command: list[str]
    hydra_overrides: list[str]
    source: str
    base_ability: dict[str, object] | None = None
    protocol_reference: dict[str, object] | None = None
    runtime_context: dict[str, object] | None = None

    def shell_command(self) -> str:
        return shlex.join(self.command)

    def manifest(self) -> dict[str, object]:
        return {
            'method_id': self.method_id,
            'experiment_name': self.experiment_name,
            'repo_root': str(self.repo_root),
            'run_root': str(self.run_root),
            'python_module': self.python_module,
            'trainer_config_name': self.trainer_config_name,
            'source': self.source,
            'base_ability': self.base_ability,
            'protocol_reference': self.protocol_reference,
            'runtime_context': self.runtime_context,
            'hydra_overrides': self.hydra_overrides,
            'command': self.command,
            'shell_command': self.shell_command(),
            'paths': {
                'checkpoints': str(self.run_root / 'checkpoints'),
                'eval': str(self.run_root / 'eval'),
                'hydra': str(self.run_root / 'hydra'),
                'logs': str(self.run_root / 'logs'),
                'manifests': str(self.run_root / 'manifests'),
                'metrics': str(self.run_root / 'metrics'),
            },
        }


def current_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def current_workspace_root(repo_root: Path | None = None) -> Path:
    root = current_repo_root() if repo_root is None else repo_root.resolve()
    if root.parent.name == 'code':
        return root.parent.parent
    return root.parent


def current_workspace_experiment_artifacts_root(
    repo_root: Path | None = None,
) -> Path:
    return (
        current_workspace_root(repo_root)
        / '运行产物'
        / '实验产物'
        / 'continual-reasoning-gym'
    )


def current_workspace_artifacts_root(
    repo_root: Path | None = None,
) -> Path:
    """Backward-compatible alias for the old helper name."""
    return current_workspace_experiment_artifacts_root(repo_root)


def resolve_method_repo_root(
    method_id: str,
    repo_root: Path | None = None,
) -> Path:
    if repo_root is not None:
        return repo_root.resolve()

    root = current_repo_root()
    spec = method_spec_map()[method_id]
    if not spec.default_repo_relative:
        return root
    candidate = (root.parent / spec.default_repo_relative).resolve()
    if not candidate.exists():
        raise FileNotFoundError(
            f'missing default repo root for {method_id}: {candidate}'
        )
    return candidate


def prepare_run_layout(
    base_output_root: Path,
    method_id: str,
    experiment_name: str,
) -> Path:
    run_root = (base_output_root / method_id / experiment_name).resolve()
    for name in (
        'checkpoints',
        'eval',
        'hydra',
        'logs',
        'manifests',
        'metrics',
    ):
        (run_root / name).mkdir(parents=True, exist_ok=True)
    return run_root


def build_command(
    python_module: str,
    trainer_config_name: str,
    hydra_overrides: list[str],
) -> list[str]:
    python_executable = os.environ.get('CRG_PYTHON_EXECUTABLE', sys.executable)
    return [
        python_executable,
        '-m',
        python_module,
        '--config-name',
        trainer_config_name,
        '--',
        *hydra_overrides,
    ]


def build_adapter_train_command(
    *,
    method_id: str,
    repo_root: Path,
    trainer_config_name: str,
    hydra_overrides: list[str],
) -> list[str]:
    python_executable = os.environ.get('CRG_PYTHON_EXECUTABLE', sys.executable)
    benchmark_root = current_repo_root()
    command = [
        python_executable,
        str(benchmark_root / 'tools' / 'run' / 'train_method_adapter.py'),
        '--method-id',
        method_id,
        '--method-root',
        str(repo_root),
        '--trainer-config-name',
        trainer_config_name,
    ]
    for override in hydra_overrides:
        command.extend(['--hydra-override', override])
    return command


def plan_generic_launch(
    config: GenericLaunchConfig,
    *,
    repo_root: Path,
    source: str,
) -> LaunchPlan:
    overrides = config.hydra_overrides()
    command = build_command(
        config.python_module,
        config.trainer_config_name,
        overrides,
    )
    return LaunchPlan(
        method_id=config.method_id,
        experiment_name=config.experiment_name,
        repo_root=repo_root,
        run_root=config.output_dir,
        python_module=config.python_module,
        trainer_config_name=config.trainer_config_name,
        command=command,
        hydra_overrides=overrides,
        source=source,
        protocol_reference=build_canonical_protocol_reference(
            config.method_id
        ),
        runtime_context=(
            build_hydra_runtime_context(config.hydra_searchpath)
            | build_model_runtime_context(config.model_path)
        ),
    )


def plan_osft_launch(
    config: OSFTLaunchConfig,
    *,
    repo_root: Path,
    source: str,
) -> LaunchPlan:
    overrides = config.hydra_overrides()
    command = build_adapter_train_command(
        method_id=config.method_id,
        repo_root=repo_root,
        trainer_config_name=config.trainer_config_name,
        hydra_overrides=overrides,
    )
    return LaunchPlan(
        method_id=config.method_id,
        experiment_name=config.experiment_name,
        repo_root=repo_root,
        run_root=config.output_dir,
        python_module=config.python_module,
        trainer_config_name=config.trainer_config_name,
        command=command,
        hydra_overrides=overrides,
        source=source,
        protocol_reference=build_canonical_protocol_reference(
            config.method_id
        ),
        runtime_context=(
            build_hydra_runtime_context(config.hydra_searchpath)
            | build_model_runtime_context(config.model_path)
        ),
    )


def plan_splitlora_launch(
    config: SplitLoRALaunchConfig,
    *,
    repo_root: Path,
    source: str,
) -> LaunchPlan:
    overrides = config.hydra_overrides()
    command = build_adapter_train_command(
        method_id='splitlora',
        repo_root=repo_root,
        trainer_config_name=config.trainer_config_name,
        hydra_overrides=overrides,
    )
    return LaunchPlan(
        method_id='splitlora',
        experiment_name=config.experiment_name,
        repo_root=repo_root,
        run_root=config.output_dir,
        python_module=config.python_module,
        trainer_config_name=config.trainer_config_name,
        command=command,
        hydra_overrides=overrides,
        source=source,
        protocol_reference=build_canonical_protocol_reference(
            'splitlora'
        ),
        runtime_context=(
            build_hydra_runtime_context(config.hydra_searchpath)
            | build_model_runtime_context(config.model_path)
        ),
    )


def write_launch_plan(plan: LaunchPlan) -> None:
    manifest_dir = plan.run_root / 'manifests'
    manifest_dir.mkdir(parents=True, exist_ok=True)
    launch_json = manifest_dir / 'launch.json'
    launch_json.write_text(
        json.dumps(plan.manifest(), ensure_ascii=False, indent=2),
        encoding='utf-8',
    )
    command_sh = manifest_dir / 'command.sh'
    command_sh.write_text(
        '#!/usr/bin/env bash\n'
        'set -euo pipefail\n'
        f'cd {shlex.quote(str(plan.repo_root))}\n'
        f'exec {plan.shell_command()}\n',
        encoding='utf-8',
    )
    command_sh.chmod(0o755)
