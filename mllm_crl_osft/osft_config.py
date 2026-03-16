from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch


def _cfg_get(config: Any, key: str, default: Any = None) -> Any:
    if config is None:
        return default
    if hasattr(config, "get"):
        return config.get(key, default)
    if isinstance(config, dict):
        return config.get(key, default)
    return getattr(config, key, default)


def _normalize_target_patterns(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    raise TypeError(f"Unsupported target_patterns type: {type(value)!r}")


def _resolve_dtype(value: str | None) -> torch.dtype | None:
    if value is None:
        return None
    normalized = value.lower()
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
    }
    if normalized not in mapping:
        raise ValueError(f"Unsupported dtype string: {value}")
    return mapping[normalized]


@dataclass(slots=True)
class OSFTConfig:
    enabled: bool = False
    rank_ratio: float = 0.5
    target_patterns: list[str] = field(default_factory=list)
    initialize_osft: bool = True
    fsdp2_lazy_init: bool = False
    upcast_dtype: str = "float32"
    output_dtype: str = "bfloat16"

    def resolve_upcast_dtype(self) -> torch.dtype | None:
        return _resolve_dtype(self.upcast_dtype)

    def resolve_output_dtype(self) -> torch.dtype | None:
        return _resolve_dtype(self.output_dtype)


def load_osft_config(model_config: Any) -> OSFTConfig:
    raw_osft = _cfg_get(model_config, "osft", None)
    if raw_osft is None:
        return OSFTConfig()
    return OSFTConfig(
        enabled=bool(_cfg_get(raw_osft, "enabled", False)),
        rank_ratio=float(_cfg_get(raw_osft, "rank_ratio", 0.5)),
        target_patterns=_normalize_target_patterns(_cfg_get(raw_osft, "target_patterns", [])),
        initialize_osft=bool(_cfg_get(raw_osft, "initialize_osft", True)),
        fsdp2_lazy_init=bool(_cfg_get(raw_osft, "fsdp2_lazy_init", False)),
        upcast_dtype=str(_cfg_get(raw_osft, "upcast_dtype", "float32")),
        output_dtype=str(_cfg_get(raw_osft, "output_dtype", "bfloat16")),
    )
