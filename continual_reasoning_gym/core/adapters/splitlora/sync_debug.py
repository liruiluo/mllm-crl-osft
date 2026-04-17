"""Optional actor→rollout sync diagnostics for SplitLoRA runs."""

from __future__ import annotations

import importlib
import os
from dataclasses import dataclass, field
from typing import Any


def splitlora_sync_debug_enabled() -> bool:
    raw_value = os.getenv('CRG_SPLITLORA_SYNC_DEBUG', '')
    return raw_value.lower() not in {'', '0', 'false', 'no'}


@dataclass
class SplitLoRASyncDebugState:
    installed: bool = False
    originals: dict[tuple[str, str], Any] = field(default_factory=dict)
    call_counts: dict[str, int] = field(default_factory=dict)
    last_signatures: dict[str, tuple[Any, ...]] = field(default_factory=dict)


splitlora_sync_debug_state = SplitLoRASyncDebugState()


def install_splitlora_sync_debug_hooks() -> bool:
    if not splitlora_sync_debug_enabled():
        return False
    if splitlora_sync_debug_state.installed:
        return True

    fsdp_utils = importlib.import_module('verl.utils.fsdp_utils')
    fsdp_workers = importlib.import_module('verl.workers.fsdp_workers')
    transformer_impl = importlib.import_module(
        'verl.workers.engine.fsdp.transformer_impl'
    )
    vllm_utils = importlib.import_module(
        'verl.workers.rollout.vllm_rollout.utils'
    )

    original_collect = fsdp_utils.collect_lora_params

    def wrapped_collect_lora_params(module, layered_summon, base_sync_done):
        result = original_collect(module, layered_summon, base_sync_done)
        emit_sync_debug(
            prefix='collect_lora_params',
            named_tensors=result,
            base_sync_done=base_sync_done,
        )
        return result

    patch_attribute(
        fsdp_utils,
        'collect_lora_params',
        wrapped_collect_lora_params,
    )
    patch_attribute(
        fsdp_workers,
        'collect_lora_params',
        wrapped_collect_lora_params,
    )
    patch_attribute(
        transformer_impl,
        'collect_lora_params',
        wrapped_collect_lora_params,
    )
    install_rollout_update_hook(vllm_utils)

    splitlora_sync_debug_state.installed = True
    print('[SplitLoRA][sync-debug] hooks installed')
    return True


def install_rollout_update_hook(vllm_utils: Any) -> None:
    extension_type = getattr(vllm_utils, 'vLLMColocateWorkerExtension', None)
    if (
        extension_type is None
        or not hasattr(extension_type, '_update_weights')
    ):
        print(
            '[SplitLoRA][sync-debug] '
            'rollout_update_weights hook unavailable'
        )
        return

    original_update = extension_type._update_weights

    def wrapped_update_weights(self, weights, peft_config, base_sync_done):
        weight_items = list(weights)
        emit_sync_debug(
            prefix='rollout_update_weights',
            named_tensors=weight_items,
            base_sync_done=base_sync_done,
            peft_config=peft_config,
        )
        return original_update(
            self,
            weight_items,
            peft_config,
            base_sync_done,
        )

    patch_attribute(
        extension_type,
        '_update_weights',
        wrapped_update_weights,
    )


def patch_attribute(target: Any, name: str, replacement: Any) -> None:
    key = (getattr(target, '__name__', type(target).__name__), name)
    if key not in splitlora_sync_debug_state.originals:
        splitlora_sync_debug_state.originals[key] = getattr(target, name)
    setattr(target, name, replacement)


def emit_sync_debug(
    *,
    prefix: str,
    named_tensors: Any,
    base_sync_done: bool,
    peft_config: Any = None,
) -> None:
    tensor_items = materialize_named_tensors(named_tensors)
    call_key = f'{prefix}:{base_sync_done}'
    call_count = splitlora_sync_debug_state.call_counts.get(call_key, 0) + 1
    splitlora_sync_debug_state.call_counts[call_key] = call_count

    sample_count = get_sample_count()
    sample_bits: list[str] = []
    norm_signature: list[tuple[str, float]] = []
    lora_tensor_count = 0
    for name, tensor in tensor_items[:sample_count]:
        if 'lora_' in name:
            lora_tensor_count += 1
        norm_value = tensor_norm(tensor)
        sample_bits.append(f'{name}:{norm_value:.6g}')
        norm_signature.append((name, round(norm_value, 6)))
    if sample_count < len(tensor_items):
        lora_tensor_count += sum(
            1 for name, _ in tensor_items[sample_count:] if 'lora_' in name
        )

    signature = (
        len(tensor_items),
        lora_tensor_count,
        tuple(norm_signature),
        bool(peft_config),
    )
    should_print = (
        call_count <= get_initial_print_limit()
        or (
            splitlora_sync_debug_state.last_signatures.get(call_key)
            != signature
        )
        or call_count % get_periodic_print_every() == 0
    )
    splitlora_sync_debug_state.last_signatures[call_key] = signature
    if not should_print:
        return

    peft_flag = 'peft=1' if peft_config is not None else 'peft=0'
    sample_text = '; '.join(sample_bits) if sample_bits else '-'
    print(
        '[SplitLoRA][sync-debug] '
        f'{prefix} call={call_count} base_sync_done={int(base_sync_done)} '
        f'tensors={len(tensor_items)} lora_tensors={lora_tensor_count} '
        f'{peft_flag} samples={sample_text}'
    )


def materialize_named_tensors(named_tensors: Any) -> list[tuple[str, Any]]:
    if isinstance(named_tensors, dict):
        return list(named_tensors.items())
    return list(named_tensors)


def tensor_norm(tensor: Any) -> float:
    detached_tensor = tensor.detach()
    if hasattr(detached_tensor, 'full_tensor'):
        detached_tensor = detached_tensor.full_tensor()
    return float(detached_tensor.float().norm().cpu())


def get_sample_count() -> int:
    return get_positive_int_env('CRG_SPLITLORA_SYNC_DEBUG_SAMPLES', default=4)


def get_initial_print_limit() -> int:
    return get_positive_int_env(
        'CRG_SPLITLORA_SYNC_DEBUG_INITIAL_PRINTS',
        default=20,
    )


def get_periodic_print_every() -> int:
    return get_positive_int_env(
        'CRG_SPLITLORA_SYNC_DEBUG_EVERY',
        default=50,
    )


def get_positive_int_env(name: str, *, default: int) -> int:
    raw_value = os.getenv(name, str(default))
    try:
        parsed_value = int(raw_value)
    except ValueError:
        return default
    return parsed_value if parsed_value > 0 else default
