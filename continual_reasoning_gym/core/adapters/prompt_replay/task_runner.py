from __future__ import annotations

from continual_reasoning_gym.data.reasoning_gym_runner import (
    BenchmarkReasoningGymRunner,
)
from continual_reasoning_gym.core.mechanisms.replay.prompt_replay import PromptReplayDataset


class PromptReplayReasoningGymRunner(BenchmarkReasoningGymRunner):
    """Reasoning Gym runner with benchmark-owned prompt replay logic."""

    def prepare_runner_datasets(
        self,
        config,
        tokenizer,
        train_dataset,
        val_dataset,
    ):
        train_dataset = PromptReplayDataset(train_dataset)
        return train_dataset, val_dataset
