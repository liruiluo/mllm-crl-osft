from __future__ import annotations

from continual_reasoning_gym.core.adapters.muon.ascend_env import (
    maybe_prepare_atb_runtime_env,
    patch_vllm_ascend_sleep_saved_buffers,
)
from continual_reasoning_gym.core.adapters.muon.harmony_cache import (
    ensure_harmony_encoding_ready,
)
from continual_reasoning_gym.data.reasoning_gym_runner import (
    BenchmarkReasoningGymRunner,
)
from continual_reasoning_gym.orchestration.train_entrypoint import (
    build_reasoning_gym_ppo_main,
)


def prepare_muon_runtime(config) -> None:
    del config
    maybe_prepare_atb_runtime_env()
    ensure_harmony_encoding_ready()
    patch_vllm_ascend_sleep_saved_buffers()


main = build_reasoning_gym_ppo_main(
    BenchmarkReasoningGymRunner,
    before_run=prepare_muon_runtime,
)


if __name__ == '__main__':
    main()
