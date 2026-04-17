from __future__ import annotations

from continual_reasoning_gym.core.adapters.prompt_replay.task_runner import (
    PromptReplayReasoningGymRunner,
)
from continual_reasoning_gym.orchestration.train_entrypoint import (
    build_reasoning_gym_ppo_main,
)

main = build_reasoning_gym_ppo_main(PromptReplayReasoningGymRunner)


if __name__ == '__main__':
    main()
