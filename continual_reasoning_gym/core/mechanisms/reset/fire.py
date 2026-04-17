from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

LINEAR_WEIGHT_DIMENSIONS = 2

try:
    import torch
    from torch import nn
except ModuleNotFoundError:  # pragma: no cover
    torch = None
    nn = None


def mapping_get(payload: Any, key: str, default: Any) -> Any:
    if hasattr(payload, 'get'):
        return payload.get(key, default)
    return getattr(payload, key, default)


def mapping_get_bool(payload: Any, key: str, *, default: bool) -> bool:
    return bool(mapping_get(payload, key, default))


@dataclass(frozen=True)
class FIREConfig:
    enabled: bool = True
    ns_steps: int = 5
    include_lm_head: bool = False

    @classmethod
    def from_mapping(cls, payload: Any) -> FIREConfig:
        return cls(
            enabled=mapping_get_bool(payload, 'enabled', default=True),
            ns_steps=max(1, int(mapping_get(payload, 'ns_steps', 5))),
            include_lm_head=mapping_get_bool(
                payload,
                'include_lm_head',
                default=False,
            ),
        )

    def hydra_overrides(self) -> list[str]:
        return [
            f'++fire.enabled={str(self.enabled).lower()}',
            f'++fire.ns_steps={self.ns_steps}',
            f'++fire.include_lm_head={str(self.include_lm_head).lower()}',
        ]


def newton_schulz_orthogonalize(matrix, *, num_iters: int):
    if torch is None:
        raise ModuleNotFoundError(
            'torch is required to use continual_reasoning_gym.core.mechanisms.reset.fire'
        )
    if matrix.ndim != LINEAR_WEIGHT_DIMENSIONS:
        raise ValueError(
            f'expected a 2D matrix, got shape={tuple(matrix.shape)}'
        )

    needs_transpose = matrix.shape[1] > matrix.shape[0]
    working = matrix.T if needs_transpose else matrix
    working = working / working.norm()

    for _ in range(num_iters):
        gram = working.T @ working
        working = 1.5 * working - 0.5 * working @ gram

    return working.T if needs_transpose else working


def should_reset_module(
    module_name: str,
    module,
    *,
    include_lm_head: bool,
) -> bool:
    if nn is None:
        raise ModuleNotFoundError(
            'torch is required to use continual_reasoning_gym.core.mechanisms.reset.fire'
        )
    if not isinstance(module, nn.Linear):
        return False
    return include_lm_head or not module_name.endswith('lm_head')


def reset_linear_weight_(weight, *, num_iters: int) -> None:
    if torch is None:
        raise ModuleNotFoundError(
            'torch is required to use continual_reasoning_gym.core.mechanisms.reset.fire'
        )
    if weight.ndim != LINEAR_WEIGHT_DIMENSIONS:
        raise ValueError(
            f'expected 2D linear weight, got shape={tuple(weight.shape)}'
        )

    orthogonal = newton_schulz_orthogonalize(
        weight.detach().float().clone(),
        num_iters=num_iters,
    )
    scale = math.sqrt(weight.shape[0] / weight.shape[1])
    weight.copy_(
        orthogonal.to(dtype=weight.dtype, device=weight.device) * scale
    )


def apply_fire_reset(module, config: FIREConfig) -> dict[str, object]:
    if torch is None or nn is None:
        raise ModuleNotFoundError(
            'torch is required to use continual_reasoning_gym.core.mechanisms.reset.fire'
        )
    if not config.enabled:
        return {'applied': False, 'reason': 'disabled'}

    reset_modules: list[str] = []
    with torch.no_grad():
        for module_name, child in module.named_modules():
            if not should_reset_module(
                module_name,
                child,
                include_lm_head=config.include_lm_head,
            ):
                continue
            reset_linear_weight_(child.weight, num_iters=config.ns_steps)
            reset_modules.append(module_name or '<root>')

    return {
        'applied': True,
        'ns_steps': config.ns_steps,
        'include_lm_head': config.include_lm_head,
        'num_reset_modules': len(reset_modules),
        'sample_modules': reset_modules[:8],
    }
