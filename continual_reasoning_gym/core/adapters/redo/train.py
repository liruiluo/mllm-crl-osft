from __future__ import annotations

from continual_reasoning_gym.core.adapters.redo.task_runner import (
    REDOReasoningGymRunner,
)
from continual_reasoning_gym.orchestration.train_entrypoint import (
    build_reasoning_gym_ppo_main,
)

main = build_reasoning_gym_ppo_main(REDOReasoningGymRunner)


if __name__ == '__main__':
    main()
