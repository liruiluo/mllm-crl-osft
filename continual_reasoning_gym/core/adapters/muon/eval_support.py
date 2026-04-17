from __future__ import annotations

from continual_reasoning_gym.core.adapters.muon.ascend_env import (
    maybe_prepare_atb_runtime_env,
    patch_vllm_ascend_sleep_saved_buffers,
)
from continual_reasoning_gym.core.adapters.muon.harmony_cache import (
    ensure_harmony_encoding_ready,
)


def prepare_eval_runtime() -> None:
    atb_home_path = maybe_prepare_atb_runtime_env()
    if atb_home_path is None:
        return
    ensure_harmony_encoding_ready()
    patch_vllm_ascend_sleep_saved_buffers()
