from __future__ import annotations

def disable_prompt_replay_sampler_for_eval(config):
    from omegaconf import OmegaConf, open_dict  # noqa: PLC0415

    sampler_cfg = OmegaConf.select(config, 'data.sampler')
    if sampler_cfg is None:
        return config
    with open_dict(config):
        config.data.sampler.enabled = False
    return config


def wrap_prompt_replay_eval_dataset(train_dataset):
    from continual_reasoning_gym.core.mechanisms.replay.prompt_replay import (  # noqa: PLC0415
        PromptReplayDataset,
    )

    if isinstance(train_dataset, PromptReplayDataset):
        return train_dataset
    return PromptReplayDataset(train_dataset)


def prepare_eval_train_dataset(*, config, train_dataset):
    config = disable_prompt_replay_sampler_for_eval(config)
    train_dataset = wrap_prompt_replay_eval_dataset(train_dataset)
    return config, train_dataset
