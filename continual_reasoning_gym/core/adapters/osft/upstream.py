from __future__ import annotations

import importlib
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

BENCHMARK_ROOT = Path(__file__).resolve().parents[3]
WORKSPACE_ROOT = BENCHMARK_ROOT.parent

DEFAULT_MLLM_CRL_UPSTREAM_ROOT = WORKSPACE_ROOT / 'mllm-crl'
DEFAULT_MINI_TRAINER_SRC_ROOT = WORKSPACE_ROOT / "mini_trainer" / "src"


def load_omegaconf_symbols():
    try:
        omegaconf_module = importlib.import_module('omegaconf')
    except ModuleNotFoundError:
        return None, None
    return omegaconf_module.DictConfig, omegaconf_module.OmegaConf


def resolve_existing_path(env_name: str, candidates: list[Path]) -> Path:
    raw_value = os.environ.get(env_name)
    if raw_value:
        resolved = Path(raw_value).resolve()
        if resolved.exists():
            return resolved
        raise FileNotFoundError(
            f'{env_name} points to a missing path: {resolved}'
        )

    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved.exists():
            return resolved
    raise FileNotFoundError(
        f'Missing required upstream path for {env_name}: '
        + ', '.join(str(path) for path in candidates)
    )


def ensure_upstream_paths() -> None:
    verl_root = resolve_existing_path(
        'VERL_UPSTREAM_ROOT',
        [
            WORKSPACE_ROOT / 'verl',
            Path('/verl'),
            WORKSPACE_ROOT / 'mllm-crl' / 'verl',
            WORKSPACE_ROOT / 'rlvr-crl-4npu' / 'verl',
            Path.home() / 'huawei_share' / 'rlvr-crl-4npu' / 'verl',
            Path.home() / 'huawei_share' / 'rlvr-crl' / 'verl',
            Path.home() / 'bigai_share' / 'crlvr' / 'verl',
        ],
    )
    mini_trainer_root = resolve_existing_path(
        'MINI_TRAINER_SRC_ROOT',
        [
            DEFAULT_MINI_TRAINER_SRC_ROOT,
            Path.home() / 'huawei_share' / 'mini_trainer' / 'src',
        ],
    )
    candidate_paths = [
        resolve_existing_path(
            'MLLM_CRL_UPSTREAM_ROOT',
            [
                DEFAULT_MLLM_CRL_UPSTREAM_ROOT,
                BENCHMARK_ROOT,
            ],
        ),
        BENCHMARK_ROOT.resolve(),
        verl_root,
        mini_trainer_root,
    ]
    os.environ['MLLM_CRL_UPSTREAM_ROOT'] = str(candidate_paths[0])
    os.environ['VERL_UPSTREAM_ROOT'] = str(verl_root)
    os.environ['MINI_TRAINER_SRC_ROOT'] = str(mini_trainer_root)
    missing_paths = [path for path in candidate_paths[1:] if not path.exists()]
    if missing_paths:
        missing_text = ', '.join(str(path) for path in missing_paths)
        raise FileNotFoundError(
            'Missing required upstream paths for '
            'Continual Reasoning Gym OSFT: '
            + missing_text
        )
    for path in reversed(candidate_paths):
        path_text = str(path)
        if path_text not in sys.path:
            sys.path.insert(0, path_text)

    existing_pythonpath = [
        entry for entry in os.environ.get('PYTHONPATH', '').split(':') if entry
    ]
    preferred_pythonpath = [str(path) for path in candidate_paths]
    merged_pythonpath: list[str] = []
    for entry in preferred_pythonpath + existing_pythonpath:
        if entry not in merged_pythonpath:
            merged_pythonpath.append(entry)
    os.environ['PYTHONPATH'] = ':'.join(merged_pythonpath)


def ensure_verl_config_compatibility() -> None:
    workers_config = importlib.import_module('verl.workers.config')
    model_config = importlib.import_module('verl.workers.config.model')

    if hasattr(model_config, 'MtpConfig'):
        return

    @dataclass
    class MtpConfig:
        enable: bool = False
        enable_train: bool = False
        enable_rollout: bool = False
        detach_encoder: bool = False
        mtp_loss_scaling_factor: float = 0.1
        speculative_algorithm: str = 'EAGLE'
        speculative_num_steps: int = 2
        speculative_eagle_topk: int = 2
        speculative_num_draft_tokens: int = 4
        method: str = 'mtp'
        num_speculative_tokens: int = 1

    MtpConfig.__module__ = model_config.__name__

    model_config.MtpConfig = MtpConfig
    workers_config.MtpConfig = MtpConfig


def sanitize_hf_model_config(config: Any) -> Any:
    if config is None:
        return config
    dict_config_type, omega_conf = load_omegaconf_symbols()
    if dict_config_type is not None and isinstance(config, dict_config_type):
        sanitized = omega_conf.create(
            omega_conf.to_container(config, resolve=False)
        )
    elif isinstance(config, dict):
        sanitized = dict(config)
    else:
        return config

    sanitized.pop('osft', None)
    return sanitized


def install_hf_model_config_compatibility_patch() -> None:
    config_utils = importlib.import_module('verl.utils.config')
    workers_config = importlib.import_module('verl.workers.config')
    hf_model_config = workers_config.HFModelConfig

    current_impl = config_utils.omega_conf_to_dataclass
    if getattr(current_impl, '_crg_osft_hf_model_patch', False):
        return

    def patched_omega_conf_to_dataclass(
        config: Any,
        dataclass_type: type[Any] | None = None,
    ) -> Any:
        if dataclass_type is hf_model_config or getattr(
            dataclass_type,
            '__name__',
            None,
        ) == hf_model_config.__name__:
            config = sanitize_hf_model_config(config)
        return current_impl(config, dataclass_type=dataclass_type)

    patched_omega_conf_to_dataclass._crg_osft_hf_model_patch = True  # type: ignore[attr-defined]
    config_utils.omega_conf_to_dataclass = patched_omega_conf_to_dataclass

    for module_name in (
        'verl.workers.fsdp_workers',
        'verl.workers.rollout.vllm_rollout.vllm_async_server',
    ):
        module = sys.modules.get(module_name)
        if (
            module is not None
            and getattr(module, 'omega_conf_to_dataclass', None) is not None
        ):
            module.omega_conf_to_dataclass = patched_omega_conf_to_dataclass
