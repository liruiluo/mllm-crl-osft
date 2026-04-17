from __future__ import annotations

from pathlib import Path
from typing import Any

from continual_reasoning_gym.evaluation import plan_eval, write_eval_plan
from continual_reasoning_gym.orchestration.launch import (
    GenericLaunchConfig,
    OSFTLaunchConfig,
    current_repo_root,
    current_workspace_experiment_artifacts_root,
    plan_generic_launch,
    plan_osft_launch,
    plan_splitlora_launch,
    prepare_run_layout,
    resolve_method_repo_root,
    write_launch_plan,
)
from continual_reasoning_gym.core.methods import method_spec_map
from continual_reasoning_gym.core.adapters.osft.config import OSFTConfig
from continual_reasoning_gym.core.protocol import build_canonical_common_defaults
from continual_reasoning_gym.core.mechanisms.regularization.ewc import EWCConfig
from continual_reasoning_gym.core.mechanisms.replay.prompt_replay import PromptReplayConfig
from continual_reasoning_gym.core.mechanisms.reset.fire import FIREConfig
from continual_reasoning_gym.core.mechanisms.reset.redo import RedoConfig
from continual_reasoning_gym.core.adapters.splitlora.utils import (
    SplitLoRAConfig,
    SplitLoRALaunchConfig,
    mapping_get,
)


def resolve_payload_path(value: Any) -> Path:
    return Path(str(value)).expanduser().resolve()


def resolve_optional_payload_path(value: Any) -> Path | None:
    if value in (None, '', False):
        return None
    return resolve_payload_path(value)


def resolve_output_root(value: Any) -> Path:
    if value in (None, '', False):
        return current_workspace_experiment_artifacts_root(current_repo_root()) / 'runs'
    return resolve_payload_path(value)


def resolve_extra_overrides(method_payload: Any) -> tuple[str, ...]:
    extra_overrides = (
        mapping_get(method_payload, 'extra_overrides', []) or []
    )
    return tuple(str(item) for item in extra_overrides)


def mapping_get_bool(mapping: Any, key: str, *, default: bool) -> bool:
    return bool(mapping_get(mapping, key, default))


def render_hydra_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, str):
        return value
    return str(value)


def deep_merge_dict(
    base: dict[str, object],
    override: dict[str, object],
) -> dict[str, object]:
    merged = dict(base)
    for key, value in override.items():
        existing = merged.get(key)
        if isinstance(existing, dict) and isinstance(value, dict):
            merged[key] = deep_merge_dict(existing, value)
            continue
        merged[key] = value
    return merged


def resolve_canonical_common_payload(payload: Any) -> dict[str, object]:
    defaults = build_canonical_common_defaults()
    payload_common = mapping_get(payload, 'common', None)
    if not isinstance(payload_common, dict):
        return defaults
    return deep_merge_dict(defaults, payload_common)


def resolve_payload_model_path(payload: Any) -> str:
    model_path = str(mapping_get(payload, 'model_path', '')).strip()
    if model_path:
        return model_path
    common_payload = resolve_canonical_common_payload(payload)
    model_payload = mapping_get(common_payload, 'model', {})
    return str(mapping_get(model_payload, 'path', '')).strip()


def build_canonical_training_overrides(payload: Any) -> tuple[str, ...]:
    common = resolve_canonical_common_payload(payload)
    data_payload = mapping_get(common, 'data', {})
    model_payload = mapping_get(common, 'model', {})
    actor_payload = mapping_get(common, 'actor', {})
    actor_optim_payload = mapping_get(actor_payload, 'optim', {})
    rollout_payload = mapping_get(common, 'rollout', {})
    ref_payload = mapping_get(common, 'ref', {})
    algorithm_payload = mapping_get(common, 'algorithm', {})
    trainer_payload = mapping_get(common, 'trainer', {})
    fsdp_payload = mapping_get(common, 'fsdp', {})
    fsdp_actor_payload = mapping_get(fsdp_payload, 'actor', {})
    fsdp_ref_payload = mapping_get(fsdp_payload, 'ref', {})
    return (
        f"data.max_prompt_length={mapping_get(data_payload, 'max_prompt_length', 1024)}",
        f"data.max_response_length={mapping_get(data_payload, 'max_response_length', 1024)}",
        f"data.train_batch_size={mapping_get(data_payload, 'train_batch_size', 512)}",
        "data.filter_overlong_prompts="
        f"{render_hydra_scalar(mapping_get(data_payload, 'filter_overlong_prompts', True))}",
        f"data.truncation={render_hydra_scalar(mapping_get(data_payload, 'truncation', 'error'))}",
        f"data.shuffle={render_hydra_scalar(mapping_get(data_payload, 'shuffle', False))}",
        "data.dataloader_num_workers="
        f"{mapping_get(data_payload, 'dataloader_num_workers', 0)}",
        "actor_rollout_ref.model.use_shm="
        f"{render_hydra_scalar(mapping_get(model_payload, 'use_shm', True))}",
        f"actor_rollout_ref.actor.strategy={mapping_get(actor_payload, 'strategy', 'fsdp')}",
        f"actor_rollout_ref.actor.optim.lr={mapping_get(actor_optim_payload, 'lr', 1e-6)}",
        "actor_rollout_ref.actor.ppo_mini_batch_size="
        f"{mapping_get(actor_payload, 'ppo_mini_batch_size', 256)}",
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="
        f"{mapping_get(actor_payload, 'ppo_micro_batch_size_per_gpu', 8)}",
        "++actor_rollout_ref.actor.entropy_from_logits_with_chunking="
        f"{render_hydra_scalar(mapping_get(actor_payload, 'entropy_from_logits_with_chunking', True))}",
        "actor_rollout_ref.actor.use_torch_compile="
        f"{render_hydra_scalar(mapping_get(actor_payload, 'use_torch_compile', False))}",
        "actor_rollout_ref.actor.use_kl_loss="
        f"{render_hydra_scalar(mapping_get(actor_payload, 'use_kl_loss', True))}",
        "actor_rollout_ref.actor.kl_loss_coef="
        f"{mapping_get(actor_payload, 'kl_loss_coef', 0.001)}",
        "actor_rollout_ref.actor.kl_loss_type="
        f"{render_hydra_scalar(mapping_get(actor_payload, 'kl_loss_type', 'low_var_kl'))}",
        "actor_rollout_ref.actor.entropy_coeff="
        f"{mapping_get(actor_payload, 'entropy_coeff', 0.001)}",
        "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="
        f"{mapping_get(rollout_payload, 'log_prob_micro_batch_size_per_gpu', 16)}",
        "actor_rollout_ref.rollout.gpu_memory_utilization="
        f"{mapping_get(rollout_payload, 'gpu_memory_utilization', 0.55)}",
        "actor_rollout_ref.rollout.load_format="
        f"{render_hydra_scalar(mapping_get(rollout_payload, 'load_format', 'safetensors'))}",
        "actor_rollout_ref.rollout.tensor_model_parallel_size="
        f"{mapping_get(rollout_payload, 'tensor_model_parallel_size', 1)}",
        "actor_rollout_ref.rollout.name="
        f"{render_hydra_scalar(mapping_get(rollout_payload, 'name', 'vllm'))}",
        f"actor_rollout_ref.rollout.n={mapping_get(rollout_payload, 'n', 5)}",
        "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="
        f"{mapping_get(ref_payload, 'log_prob_micro_batch_size_per_gpu', 16)}",
        "++actor_rollout_ref.ref.entropy_from_logits_with_chunking="
        f"{render_hydra_scalar(mapping_get(ref_payload, 'entropy_from_logits_with_chunking', True))}",
        "actor_rollout_ref.ref.use_torch_compile="
        f"{render_hydra_scalar(mapping_get(ref_payload, 'use_torch_compile', False))}",
        f"algorithm.adv_estimator={render_hydra_scalar(mapping_get(algorithm_payload, 'adv_estimator', 'grpo'))}",
        f"trainer.val_before_train={render_hydra_scalar(mapping_get(trainer_payload, 'val_before_train', False))}",
        f"trainer.total_epochs={mapping_get(trainer_payload, 'total_epochs', 13)}",
        f"trainer.total_training_steps={mapping_get(trainer_payload, 'total_training_steps', 500)}",
        f"trainer.save_freq={mapping_get(trainer_payload, 'save_freq', 50)}",
        f"trainer.test_freq={mapping_get(trainer_payload, 'test_freq', 50)}",
        f"trainer.n_gpus_per_node={mapping_get(trainer_payload, 'n_gpus_per_node', 4)}",
        f"+crl.steps_per_task={mapping_get(data_payload, 'steps_per_task', 50)}",
        f"ray_kwargs.ray_init.num_cpus={mapping_get(trainer_payload, 'ray_num_cpus', 96)}",
        "actor_rollout_ref.actor.fsdp_config.param_offload="
        f"{render_hydra_scalar(mapping_get(fsdp_actor_payload, 'param_offload', True))}",
        "actor_rollout_ref.actor.fsdp_config.optimizer_offload="
        f"{render_hydra_scalar(mapping_get(fsdp_actor_payload, 'optimizer_offload', True))}",
        "actor_rollout_ref.actor.fsdp_config.forward_prefetch="
        f"{render_hydra_scalar(mapping_get(fsdp_actor_payload, 'forward_prefetch', True))}",
        "actor_rollout_ref.ref.fsdp_config.param_offload="
        f"{render_hydra_scalar(mapping_get(fsdp_ref_payload, 'param_offload', True))}",
        "actor_rollout_ref.ref.fsdp_config.forward_prefetch="
        f"{render_hydra_scalar(mapping_get(fsdp_ref_payload, 'forward_prefetch', True))}",
    )


def resolve_base_ability_payload(payload: Any) -> dict[str, object] | None:
    base_payload = mapping_get(payload, 'base_ability', None)
    if not isinstance(base_payload, dict):
        return None
    enabled = mapping_get_bool(base_payload, 'enabled', default=False)
    suite_ids = [
        str(item)
        for item in (mapping_get(base_payload, 'suite_ids', []) or [])
    ]
    return {
        'enabled': enabled,
        'source_family': str(
            mapping_get(base_payload, 'source_family', 'external_generic')
        ),
        'probe_set': str(mapping_get(base_payload, 'probe_set', 'custom')),
        'suite_ids': suite_ids,
    }


def build_osft_launch_config(
    payload: Any,
    *,
    experiment_name: str,
    task_config: Path,
    model_path: str,
    run_root: Path,
) -> OSFTLaunchConfig:
    method_payload = mapping_get(payload, 'method', {})
    baseline_overrides = build_canonical_training_overrides(payload)
    osft_payload = mapping_get(method_payload, 'osft', {})
    return OSFTLaunchConfig(
        method_id='osft',
        experiment_name=experiment_name,
        task_config=task_config,
        model_path=model_path,
        output_dir=run_root,
        trainer_config_name=str(
            mapping_get(method_payload, 'trainer_config_name', 'ppo_trainer')
        ),
        python_module='continual_reasoning_gym.core.adapters.osft.train',
        project_name='continual_reasoning_gym_osft',
        loggers=tuple(mapping_get(payload, 'loggers', ['console', 'wandb'])),
        osft=OSFTConfig(
            enabled=True,
            rank_ratio=float(mapping_get(osft_payload, 'rank_ratio', 0.5)),
            target_patterns=list(
                mapping_get(osft_payload, 'target_patterns', []) or []
            ),
            initialize_osft=mapping_get_bool(
                osft_payload,
                'initialize_osft',
                default=True,
            ),
            fsdp2_lazy_init=mapping_get_bool(
                osft_payload,
                'fsdp2_lazy_init',
                default=False,
            ),
            upcast_dtype=str(
                mapping_get(osft_payload, 'upcast_dtype', 'float32')
            ),
            output_dtype=str(
                mapping_get(osft_payload, 'output_dtype', 'bfloat16')
            ),
        ),
        extra_overrides=baseline_overrides
        + resolve_extra_overrides(method_payload),
    )


def build_splitlora_launch_config(
    payload: Any,
    *,
    experiment_name: str,
    task_config: Path,
    model_path: str,
    run_root: Path,
) -> SplitLoRALaunchConfig:
    method_payload = mapping_get(payload, 'method', {})
    baseline_overrides = build_canonical_training_overrides(payload)
    return SplitLoRALaunchConfig(
        experiment_name=experiment_name,
        task_config=task_config,
        model_path=model_path,
        output_dir=run_root,
        trainer_config_name=str(
            mapping_get(method_payload, 'trainer_config_name', 'ppo_trainer')
        ),
        loggers=tuple(mapping_get(payload, 'loggers', ['console', 'wandb'])),
        splitlora=SplitLoRAConfig.from_mapping(
            mapping_get(method_payload, 'splitlora', {})
        ),
        extra_overrides=baseline_overrides
        + resolve_extra_overrides(method_payload),
    )


def build_prompt_replay_overrides(
    method_payload: Any,
) -> tuple[list[str], str]:
    prompt_replay_payload = mapping_get(
        method_payload,
        'prompt_replay',
        {},
    )
    min_pass_rate_value = mapping_get(
        prompt_replay_payload,
        'min_pass_rate',
        0.24,
    )
    max_pass_rate_value = mapping_get(
        prompt_replay_payload,
        'max_pass_rate',
        0.7,
    )
    prompts_per_step_value = mapping_get(
        prompt_replay_payload,
        'prompts_per_step',
        mapping_get(method_payload, 'prompts_per_step', None),
    )
    config = PromptReplayConfig(
        enabled=mapping_get_bool(
            prompt_replay_payload,
            'enabled',
            default=True,
        ),
        replay_fraction=float(
            mapping_get(prompt_replay_payload, 'replay_fraction', 0.5)
        ),
        cooldown_steps=int(
            mapping_get(prompt_replay_payload, 'cooldown_steps', 5)
        ),
        max_reuse=int(mapping_get(prompt_replay_payload, 'max_reuse', 5)),
        min_pass_rate=(
            None
            if min_pass_rate_value in (None, -1)
            else float(min_pass_rate_value)
        ),
        max_pass_rate=(
            None
            if max_pass_rate_value in (None, -1)
            else float(max_pass_rate_value)
        ),
        prompts_per_step=(
            None
            if prompts_per_step_value in (None, '', -1)
            else max(
                1,
                int(prompts_per_step_value),
            )
        ),
        seed=int(mapping_get(prompt_replay_payload, 'seed', 1)),
    )
    return (
        list(config.hydra_overrides()),
        'continual_reasoning_gym_prompt_replay',
    )


def build_muon_overrides(
    method_payload: Any,
) -> tuple[list[str], str]:
    muon_payload = mapping_get(method_payload, 'muon', {})
    optimizer_impl = str(
        mapping_get(
            muon_payload,
            'optimizer_impl',
            'continual_reasoning_gym.core.mechanisms.optim.muon',
        )
    )
    optimizer_name = str(mapping_get(muon_payload, 'optimizer', 'Muon'))
    overrides = [
        f'actor_rollout_ref.actor.optim.optimizer_impl={optimizer_impl}',
        f'actor_rollout_ref.actor.optim.optimizer={optimizer_name}',
    ]
    if mapping_get_bool(
        muon_payload,
        'use_orig_params',
        default=False,
    ):
        overrides.append(
            'actor_rollout_ref.actor.fsdp_config.use_orig_params=true'
        )

    override_fields = (
        'momentum',
        'nesterov',
        'ns_steps',
        'adamw_lr',
        'adamw_lr_ratio',
        'adamw_weight_decay',
        'adamw_weight_decay_ratio',
        'adamw_eps',
        'max_muon_aspect_ratio',
        'max_muon_dim',
        'betas',
    )
    for field_name in override_fields:
        value = mapping_get(muon_payload, field_name, None)
        if value in (None, ''):
            continue
        if isinstance(value, bool):
            rendered = str(value).lower()
        elif isinstance(value, (list, tuple)):
            rendered = '[' + ','.join(str(item) for item in value) + ']'
        else:
            rendered = str(value)
        overrides.append(
            '++actor_rollout_ref.actor.optim.override_optimizer_config.'
            f'{field_name}={rendered}'
        )
    return overrides, 'continual_reasoning_gym_muon'


def build_generic_method_overrides(
    method_id: str,
    method_payload: Any,
) -> tuple[list[str], str]:
    if method_id == 'prompt_replay':
        return build_prompt_replay_overrides(method_payload)
    if method_id == 'muon':
        return build_muon_overrides(method_payload)
    if method_id == 'ewc':
        ewc_payload = mapping_get(method_payload, 'ewc', {})
        config = EWCConfig.from_mapping(ewc_payload)
        return list(config.hydra_overrides()), 'continual_reasoning_gym_ewc'
    if method_id == 'fire':
        fire_payload = mapping_get(method_payload, 'fire', {})
        config = FIREConfig.from_mapping(fire_payload)
        return list(config.hydra_overrides()), 'continual_reasoning_gym_fire'
    if method_id == 'redo':
        redo_payload = mapping_get(method_payload, 'redo', {})
        config = RedoConfig.from_mapping(redo_payload)
        return list(config.hydra_overrides()), 'continual_reasoning_gym_redo'
    return [], 'continual_reasoning_gym'


def build_generic_launch_config(
    payload: Any,
    *,
    method_id: str,
    experiment_name: str,
    task_config: Path,
    model_path: str,
    run_root: Path,
) -> GenericLaunchConfig:
    method_payload = mapping_get(payload, 'method', {})
    python_module = method_spec_map()[method_id].train_module
    if not python_module:
        raise ValueError(
            f'method {method_id!r} does not declare a '
            'benchmark-owned train module'
        )
    user_extra_overrides = list(resolve_extra_overrides(method_payload))
    extra_overrides = list(build_canonical_training_overrides(payload))
    method_overrides, project_name = build_generic_method_overrides(
        method_id,
        method_payload,
    )
    extra_overrides.extend(method_overrides)
    extra_overrides.extend(user_extra_overrides)
    return GenericLaunchConfig(
        method_id=method_id,
        experiment_name=experiment_name,
        task_config=task_config,
        model_path=model_path,
        output_dir=run_root,
        trainer_config_name=str(
            mapping_get(method_payload, 'trainer_config_name', 'ppo_trainer')
        ),
        python_module=python_module,
        project_name=project_name,
        loggers=tuple(mapping_get(payload, 'loggers', ['console', 'wandb'])),
        extra_overrides=tuple(extra_overrides),
    )


def prepare_experiment_from_payload(payload: Any) -> dict[str, object]:
    method_payload = mapping_get(payload, 'method', None)
    if method_payload is None:
        raise ValueError('payload must contain method config')

    method_id = str(mapping_get(method_payload, 'name', '')).strip()
    if method_id not in method_spec_map():
        raise ValueError(
            f'unknown method_id {method_id!r}; expected one of '
            f'{sorted(method_spec_map())}'
        )

    experiment_name = str(mapping_get(payload, 'experiment_name', '')).strip()
    if not experiment_name:
        raise ValueError('experiment_name is required')

    task_config = resolve_payload_path(mapping_get(payload, 'task_config', ''))
    model_path = resolve_payload_model_path(payload)
    if not model_path:
        raise ValueError('model_path is required')

    output_root = resolve_output_root(
        mapping_get(payload, 'output_root', None)
    )
    repo_root = resolve_method_repo_root(
        method_id,
        resolve_optional_payload_path(
            mapping_get(method_payload, 'method_root', None)
        ),
    )
    run_root = prepare_run_layout(output_root, method_id, experiment_name)
    source = 'snapshot' if repo_root != current_repo_root() else 'main'

    if method_id == 'osft':
        plan = plan_osft_launch(
            build_osft_launch_config(
                payload,
                experiment_name=experiment_name,
                task_config=task_config,
                model_path=model_path,
                run_root=run_root,
            ),
            repo_root=repo_root,
            source=source,
        )
    elif method_id == 'splitlora':
        plan = plan_splitlora_launch(
            build_splitlora_launch_config(
                payload,
                experiment_name=experiment_name,
                task_config=task_config,
                model_path=model_path,
                run_root=run_root,
            ),
            repo_root=repo_root,
            source=source,
        )
    else:
        plan = plan_generic_launch(
            build_generic_launch_config(
                payload,
                method_id=method_id,
                experiment_name=experiment_name,
                task_config=task_config,
                model_path=model_path,
                run_root=run_root,
            ),
            repo_root=repo_root,
            source=source,
        )

    base_ability_payload = resolve_base_ability_payload(payload)
    plan = plan.__class__(
        **{**plan.__dict__, 'base_ability': base_ability_payload}
    )

    write_launch_plan(plan)

    eval_enabled = mapping_get_bool(payload, 'eval_enabled', default=True)
    eval_plan = None
    if eval_enabled:
        eval_plan = plan_eval(
            method_id,
            experiment_name,
            repo_root=repo_root,
            run_root=run_root,
            source=source,
        )
        if eval_plan is not None:
            eval_plan = eval_plan.__class__(
                **{**eval_plan.__dict__, 'base_ability': base_ability_payload}
            )
            write_eval_plan(eval_plan)

    result = plan.manifest()
    result['eval_enabled'] = eval_plan is not None
    if eval_plan is not None:
        result['eval_manifest_path'] = str(
            run_root / 'manifests' / 'eval.json'
        )
    return result
