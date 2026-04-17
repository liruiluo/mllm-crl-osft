from __future__ import annotations

import importlib
from dataclasses import dataclass, field


def resolve_dtype_string(value: str | None):
    if value is None:
        return None
    try:
        torch = importlib.import_module('torch')
    except Exception as exc:  # pragma: no cover
        raise RuntimeError('torch is required to resolve OSFT dtypes') from exc
    normalized = value.lower()
    mapping = {
        'float32': torch.float32,
        'fp32': torch.float32,
        'bfloat16': torch.bfloat16,
        'bf16': torch.bfloat16,
        'float16': torch.float16,
        'fp16': torch.float16,
    }
    if normalized not in mapping:
        raise ValueError(f'Unsupported dtype string: {value}')
    return mapping[normalized]


@dataclass(slots=True)
class OSFTConfig:
    enabled: bool = False
    rank_ratio: float = 0.5
    target_patterns: list[str] = field(default_factory=list)
    initialize_osft: bool = True
    fsdp2_lazy_init: bool = False
    upcast_dtype: str = 'float32'
    output_dtype: str = 'bfloat16'
    require_patch_hit: bool = True
    verify_actor_only: bool = True
    log_patch_summary: bool = True
    skip_svd_on_resume: bool = True
    resume_mode: str = 'disable'
    resume_from_path: str = ''

    def resolve_upcast_dtype(self):
        return resolve_dtype_string(self.upcast_dtype)

    def resolve_output_dtype(self):
        return resolve_dtype_string(self.output_dtype)
