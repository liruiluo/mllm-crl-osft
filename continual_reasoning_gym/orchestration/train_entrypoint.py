from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

BENCHMARK_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = BENCHMARK_ROOT.parent
for candidate in (
    BENCHMARK_ROOT,
    WORKSPACE_ROOT / 'mllm-crl',
    WORKSPACE_ROOT / 'verl',
    WORKSPACE_ROOT / 'mllm-crl' / 'verl',
    Path('/workspace/verl'),
    Path('/verl'),
):
    if candidate.exists():
        candidate_text = str(candidate.resolve())
        if candidate_text not in sys.path:
            sys.path.insert(0, candidate_text)

ray = importlib.import_module('ray')
omegaconf_module = importlib.import_module('omegaconf')
trainer_main_ppo_module = importlib.import_module('verl.trainer.main_ppo')
verl_device_module = importlib.import_module('verl.utils.device')
harmony_bootstrap_module = importlib.import_module(
    'continual_reasoning_gym.integration.harmony_bootstrap'
)
task_config_module = importlib.import_module(
    'continual_reasoning_gym.core.task_config'
)
OmegaConf = omegaconf_module.OmegaConf
open_dict = omegaconf_module.open_dict
run_ppo = trainer_main_ppo_module.run_ppo
auto_set_device = verl_device_module.auto_set_device
ensure_harmony_runtime_ready = (
    harmony_bootstrap_module.ensure_harmony_runtime_ready
)
load_and_merge_task_config = task_config_module.load_and_merge_task_config

if TYPE_CHECKING:
    from collections.abc import Callable

    from omegaconf import DictConfig

ppo_config_path = (
    Path(run_ppo.__code__.co_filename).resolve().parent / 'config'
)

RAY_RUNTIME_ENV_PASSTHROUGH_KEYS = (
    'LD_LIBRARY_PATH',
    'PATH',
    'ASCEND_HOME_PATH',
    'ASCEND_OPP_PATH',
    'ASCEND_AICPU_PATH',
    'ASCEND_TOOLKIT_HOME',
    'ASCEND_CUSTOM_OPP_PATH',
    'ATB_HOME_PATH',
    'TIKTOKEN_ENCODINGS_BASE',
    'CUDA_VISIBLE_DEVICES',
    'NPU_VISIBLE_DEVICES',
    'ASCEND_RT_VISIBLE_DEVICES',
)


def build_runtime_pythonpath_entries() -> list[str]:
    pythonpath_entries: list[str] = []
    for candidate in (
        BENCHMARK_ROOT,
        WORKSPACE_ROOT / 'mllm-crl',
        WORKSPACE_ROOT / 'verl',
        WORKSPACE_ROOT / 'mllm-crl' / 'verl',
        Path('/workspace/verl'),
        Path('/verl'),
    ):
        if candidate.exists():
            candidate_text = str(candidate.resolve())
            if candidate_text not in pythonpath_entries:
                pythonpath_entries.append(candidate_text)

    existing_pythonpath = os.environ.get('PYTHONPATH')
    if existing_pythonpath:
        for entry in existing_pythonpath.split(os.pathsep):
            if entry and entry not in pythonpath_entries:
                pythonpath_entries.append(entry)
    return pythonpath_entries


def inject_ray_runtime_pythonpath(config: DictConfig) -> None:
    pythonpath_entries = build_runtime_pythonpath_entries()
    configured_pythonpath = OmegaConf.select(
        config,
        'ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH',
    )
    if configured_pythonpath:
        for entry in str(configured_pythonpath).split(os.pathsep):
            if entry and entry not in pythonpath_entries:
                pythonpath_entries.append(entry)

    if not pythonpath_entries:
        return

    with open_dict(config):
        if OmegaConf.select(config, 'ray_kwargs') is None:
            config.ray_kwargs = OmegaConf.create({})
        if OmegaConf.select(config, 'ray_kwargs.ray_init') is None:
            config.ray_kwargs.ray_init = OmegaConf.create({})
        if OmegaConf.select(config, 'ray_kwargs.ray_init.runtime_env') is None:
            config.ray_kwargs.ray_init.runtime_env = OmegaConf.create({})
        if (
            OmegaConf.select(
                config, 'ray_kwargs.ray_init.runtime_env.env_vars'
            )
            is None
        ):
            config.ray_kwargs.ray_init.runtime_env.env_vars = OmegaConf.create(
                {}
            )
        config.ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH = (
            os.pathsep.join(pythonpath_entries)
        )
        for env_key in RAY_RUNTIME_ENV_PASSTHROUGH_KEYS:
            env_value = os.environ.get(env_key)
            if env_value:
                setattr(
                    config.ray_kwargs.ray_init.runtime_env.env_vars,
                    env_key,
                    env_value,
                )


def run_reasoning_gym_ppo(
    config: DictConfig,
    task_runner_cls: type,
    *,
    prepare_config: Callable[[DictConfig], DictConfig] | None = None,
) -> None:
    config = load_and_merge_task_config(config)
    if prepare_config is not None:
        config = prepare_config(config)
    cache_dir = ensure_harmony_runtime_ready()
    print(f'[CRG] using harmony tiktoken cache: {cache_dir}')
    inject_ray_runtime_pythonpath(config)
    auto_set_device(config)
    task_runner_class = ray.remote(num_cpus=1)(task_runner_cls)
    run_ppo(config, task_runner_class)


def build_reasoning_gym_ppo_main(
    task_runner_cls: type,
    *,
    prepare_config: Callable[[DictConfig], DictConfig] | None = None,
    before_run: Callable[[DictConfig], None] | None = None,
):
    hydra = importlib.import_module('hydra')

    @hydra.main(config_path=str(ppo_config_path), version_base=None)
    def main(config):
        if before_run is not None:
            before_run(config)
        run_reasoning_gym_ppo(
            config,
            task_runner_cls,
            prepare_config=prepare_config,
        )

    return main
