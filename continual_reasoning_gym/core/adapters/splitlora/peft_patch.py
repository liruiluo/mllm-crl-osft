"""PEFT patching utilities for SplitLoRA runtime injection."""

from __future__ import annotations

import copy
import importlib
from dataclasses import dataclass
from typing import Any

from continual_reasoning_gym.core.adapters.splitlora.config import SplitLoRAConfig
from continual_reasoning_gym.core.adapters.splitlora.model import (
    attach_splitlora_runtime,
)
from continual_reasoning_gym.core.adapters.splitlora.utils import (
    format_target_module_pattern,
)


@dataclass
class SplitLoRAPatchState:
    settings: SplitLoRAConfig | None = None
    original_get_peft_model: Any = None
    original_fsdp_workers_get_peft_model: Any = None
    original_get_peft_model_state_dict: Any = None


splitlora_patch_state = SplitLoRAPatchState()


def resolve_splitlora_config(model_config: Any) -> SplitLoRAConfig | None:
    if model_config is None or not hasattr(model_config, 'get'):
        return splitlora_patch_state.settings
    raw_config = model_config.get('splitlora', None)
    if raw_config is None:
        raw_lora_config = model_config.get('lora', None)
        if (
            hasattr(raw_lora_config, 'get')
            or isinstance(raw_lora_config, dict)
        ):
            raw_config = raw_lora_config.get('splitlora', None)
    if raw_config is None:
        return splitlora_patch_state.settings
    config = SplitLoRAConfig.from_mapping(raw_config)
    if not config.enabled:
        return None
    return config


def splitlora_is_enabled(model_config: Any) -> bool:
    return resolve_splitlora_config(model_config) is not None


def prime_model_config_for_splitlora(
    model_config: Any,
) -> SplitLoRAConfig | None:
    config = resolve_splitlora_config(model_config)
    if config is None:
        return None

    set_mapping_value(model_config, 'lora_rank', config.rank)
    set_mapping_value(model_config, 'lora_alpha', int(config.alpha))
    if config.target_modules is not None:
        set_mapping_value(
            model_config,
            'target_modules',
            format_target_module_pattern(config.target_modules),
        )
    remove_mapping_value(model_config, 'splitlora')
    return config


def enable_splitlora(model_config: Any) -> bool:
    settings = prime_model_config_for_splitlora(model_config)
    if settings is None:
        return False

    peft_module = importlib.import_module('peft')
    peft_save_and_load = importlib.import_module('peft.utils.save_and_load')
    fsdp_workers = importlib.import_module('verl.workers.fsdp_workers')

    splitlora_patch_state.settings = settings
    if splitlora_patch_state.original_get_peft_model is not None:
        return True

    splitlora_patch_state.original_get_peft_model = peft_module.get_peft_model
    splitlora_patch_state.original_fsdp_workers_get_peft_model = (
        fsdp_workers.get_peft_model
    )
    splitlora_patch_state.original_get_peft_model_state_dict = (
        peft_save_and_load.get_peft_model_state_dict
    )

    def patched_get_peft_model(model, peft_config, *args, **kwargs):
        runtime_settings = splitlora_patch_state.settings or settings
        patched_config = clone_peft_config(peft_config, runtime_settings)
        patched_model = splitlora_patch_state.original_get_peft_model(
            model,
            patched_config,
            *args,
            **kwargs,
        )
        attach_splitlora_runtime(patched_model, runtime_settings)
        return patched_model

    def patched_get_peft_model_state_dict(
        model,
        state_dict=None,
        adapter_name: str = 'default',
        *args,
        **kwargs,
    ):
        resolved_adapter_name = resolve_active_adapter_name(
            model,
            adapter_name=adapter_name,
        )
        call_kwargs = dict(kwargs)
        if state_dict is not None and 'state_dict' not in call_kwargs:
            call_kwargs['state_dict'] = state_dict
        if 'adapter_name' not in call_kwargs:
            call_kwargs['adapter_name'] = resolved_adapter_name
        return splitlora_patch_state.original_get_peft_model_state_dict(
            model,
            *args,
            **call_kwargs,
        )

    peft_module.get_peft_model = patched_get_peft_model
    fsdp_workers.get_peft_model = patched_get_peft_model
    peft_save_and_load.get_peft_model_state_dict = (
        patched_get_peft_model_state_dict
    )
    return True


def restore_splitlora() -> None:
    if splitlora_patch_state.original_get_peft_model is None:
        return

    peft_module = importlib.import_module('peft')
    peft_save_and_load = importlib.import_module('peft.utils.save_and_load')
    fsdp_workers = importlib.import_module('verl.workers.fsdp_workers')
    peft_module.get_peft_model = splitlora_patch_state.original_get_peft_model
    fsdp_workers.get_peft_model = (
        splitlora_patch_state.original_fsdp_workers_get_peft_model
    )
    peft_save_and_load.get_peft_model_state_dict = (
        splitlora_patch_state.original_get_peft_model_state_dict
    )

    splitlora_patch_state.original_get_peft_model = None
    splitlora_patch_state.original_fsdp_workers_get_peft_model = None
    splitlora_patch_state.original_get_peft_model_state_dict = None
    splitlora_patch_state.settings = None


def resolve_active_adapter_name(
    model: Any,
    adapter_name: str = 'default',
) -> str:
    if adapter_name != 'default':
        return adapter_name

    active_adapter = getattr(model, 'active_adapter', None)
    if isinstance(active_adapter, str) and active_adapter in getattr(
        model, 'peft_config', {}
    ):
        return active_adapter

    active_adapters = getattr(model, 'active_adapters', None)
    if isinstance(active_adapters, (list, tuple)):
        for candidate in active_adapters:
            if isinstance(candidate, str) and candidate in getattr(
                model, 'peft_config', {}
            ):
                return candidate
    return adapter_name


def clone_peft_config(
    peft_config: Any,
    settings: SplitLoRAConfig,
) -> Any:
    cloned_config = copy.deepcopy(peft_config)

    from torch import nn  # noqa: PLC0415

    from continual_reasoning_gym.core.adapters.splitlora.layer import (  # noqa: PLC0415
        SplitLoRALinear,
    )

    cloned_config.r = settings.rank
    cloned_config.lora_alpha = int(settings.alpha)
    cloned_config.lora_dropout = settings.dropout
    if settings.target_modules is not None:
        cloned_config.target_modules = list(settings.target_modules)
    cloned_config._register_custom_module({nn.Linear: SplitLoRALinear})
    return cloned_config


def set_mapping_value(container: Any, key: str, value: Any) -> None:
    try:
        container[key] = value
        return
    except Exception:
        pass
    try:
        setattr(container, key, value)
    except Exception:
        return


def remove_mapping_value(container: Any, key: str) -> None:
    try:
        if key in container:
            del container[key]
            return
    except Exception:
        pass
    try:
        delattr(container, key)
    except Exception:
        return
