from __future__ import annotations


def build_shared_baseline_source_config(task_config):
    from omegaconf import OmegaConf, open_dict  # noqa: PLC0415

    from continual_reasoning_gym.core.adapters.prompt_replay.eval_support import (  # noqa: PLC0415
        disable_prompt_replay_sampler_for_eval,
    )

    config = OmegaConf.create(
        OmegaConf.to_container(task_config, resolve=False)
    )
    config = disable_prompt_replay_sampler_for_eval(config)
    with open_dict(config):
        if (
            OmegaConf.select(
                config,
                'actor_rollout_ref.model.lora_rank',
            )
            is not None
        ):
            config.actor_rollout_ref.model.lora_rank = 0
        if (
            OmegaConf.select(
                config,
                'actor_rollout_ref.model.lora_alpha',
            )
            is not None
        ):
            config.actor_rollout_ref.model.lora_alpha = 0
        if (
            OmegaConf.select(
                config,
                'actor_rollout_ref.model.target_modules',
            )
            is not None
        ):
            config.actor_rollout_ref.model.target_modules = None
        splitlora_cfg = OmegaConf.select(
            config,
            'actor_rollout_ref.model.lora.splitlora',
        )
        if splitlora_cfg is not None:
            config.actor_rollout_ref.model.lora.splitlora.enabled = False
            if (
                OmegaConf.select(
                    config,
                    'actor_rollout_ref.model.lora.splitlora.target_modules',
                )
                is not None
            ):
                config.actor_rollout_ref.model.lora.splitlora.target_modules = []
        if (
            OmegaConf.select(config, 'actor_rollout_ref.osft.enabled')
            is not None
        ):
            config.actor_rollout_ref.osft.enabled = False
    return config
