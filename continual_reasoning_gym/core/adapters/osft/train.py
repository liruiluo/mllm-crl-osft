from __future__ import annotations

import importlib
from pathlib import Path

import hydra
import ray

from continual_reasoning_gym.core.adapters.osft.task_runner import (
    OSFTReasoningGymRunner,
)
from continual_reasoning_gym.core.adapters.osft.tiktoken_cache import (
    ensure_harmony_tiktoken_cache,
)
from continual_reasoning_gym.core.adapters.osft.upstream import (
    ensure_upstream_paths,
    ensure_verl_config_compatibility,
    install_hf_model_config_compatibility_patch,
)
from continual_reasoning_gym.core.adapters.osft.utils import prepare_osft_training_config

ensure_upstream_paths()
ensure_verl_config_compatibility()
install_hf_model_config_compatibility_patch()

trainer_module = importlib.import_module('verl.trainer.main_ppo')
device_module = importlib.import_module('verl.utils.device')
run_ppo = trainer_module.run_ppo
auto_set_device = device_module.auto_set_device

ppo_config_path = (
    Path(run_ppo.__code__.co_filename).resolve().parent / 'config'
)


@hydra.main(config_path=str(ppo_config_path), version_base=None)
def main(config):
    config = prepare_osft_training_config(config)
    cache_dir = ensure_harmony_tiktoken_cache()
    print(f'[OSFT] using harmony tiktoken cache: {cache_dir}')
    auto_set_device(config)
    task_runner_class = ray.remote(num_cpus=1)(OSFTReasoningGymRunner)
    run_ppo(config, task_runner_class)


if __name__ == '__main__':
    main()
