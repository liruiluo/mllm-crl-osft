from __future__ import annotations

from continual_reasoning_gym._lazy_exports import build_lazy_exports

EXPORT_MAP = {
    'PromptReplayConfig': (
        'continual_reasoning_gym.core.mechanisms.replay.prompt_replay',
        'PromptReplayConfig',
    ),
    'PromptReplayDataset': (
        'continual_reasoning_gym.core.mechanisms.replay.prompt_replay',
        'PromptReplayDataset',
    ),
    'PromptReplayPayload': (
        'continual_reasoning_gym.core.mechanisms.replay.prompt_replay',
        'PromptReplayPayload',
    ),
    'PromptReplaySampler': (
        'continual_reasoning_gym.core.mechanisms.replay.prompt_replay',
        'PromptReplaySampler',
    ),
    'build_prompt_key': (
        'continual_reasoning_gym.core.mechanisms.replay.prompt_replay',
        'build_prompt_key',
    ),
}

__all__, __getattr__, __dir__ = build_lazy_exports(
    __name__,
    globals(),
    EXPORT_MAP,
)
