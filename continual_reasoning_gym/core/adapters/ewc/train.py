from __future__ import annotations

from continual_reasoning_gym.core.adapters.ewc.task_runner import (
    EWCReasoningGymRunner,
)
from continual_reasoning_gym.orchestration.train_entrypoint import (
    build_reasoning_gym_ppo_main,
)

main = build_reasoning_gym_ppo_main(EWCReasoningGymRunner)


if __name__ == '__main__':
    main()
