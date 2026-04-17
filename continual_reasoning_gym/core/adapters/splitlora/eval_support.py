from __future__ import annotations


def enable_splitlora_task_reuse_for_eval(config):
    from omegaconf import OmegaConf  # noqa: PLC0415

    splitlora_cfg = OmegaConf.select(
        config,
        'actor_rollout_ref.model.lora.splitlora',
    )
    if splitlora_cfg is not None:
        config.actor_rollout_ref.model.lora.splitlora.allow_task_reuse = True
    return config


def prepare_eval_config(config):
    return enable_splitlora_task_reuse_for_eval(config)


def maybe_activate_splitlora_eval_task(trainer, *, task_name: str) -> None:
    actor_group = getattr(trainer, 'actor_rollout_wg', None)
    if actor_group is None:
        return
    if not hasattr(actor_group, 'activate_splitlora_task'):
        return
    actor_group.activate_splitlora_task(task_name)


def activate_eval_task(trainer, *, task_name: str) -> None:
    maybe_activate_splitlora_eval_task(trainer, task_name=task_name)
