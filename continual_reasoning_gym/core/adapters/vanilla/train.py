from __future__ import annotations

from continual_reasoning_gym.data.reasoning_gym_runner import (
    BenchmarkReasoningGymRunner,
)
from continual_reasoning_gym.orchestration.train_entrypoint import (
    build_reasoning_gym_ppo_main,
)

main = build_reasoning_gym_ppo_main(BenchmarkReasoningGymRunner)


if __name__ == '__main__':
    main()
