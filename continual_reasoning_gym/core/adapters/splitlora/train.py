"""SplitLoRA-aware training entrypoint owned by the main benchmark repo."""

from __future__ import annotations

from continual_reasoning_gym.core.adapters.splitlora.sync_debug import (
    install_splitlora_sync_debug_hooks,
)
from continual_reasoning_gym.core.adapters.splitlora.task_runner import (
    SplitLoRAReasoningGymRunner,
)
from continual_reasoning_gym.orchestration.train_entrypoint import (
    build_reasoning_gym_ppo_main,
)


def prepare_splitlora_runtime(config) -> None:
    del config
    install_splitlora_sync_debug_hooks()


main = build_reasoning_gym_ppo_main(
    SplitLoRAReasoningGymRunner,
    before_run=prepare_splitlora_runtime,
)


if __name__ == '__main__':
    main()
