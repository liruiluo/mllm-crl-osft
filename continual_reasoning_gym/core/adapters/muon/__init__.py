from __future__ import annotations

from continual_reasoning_gym._lazy_exports import build_lazy_exports

EXPORT_MAP = {
    'ensure_harmony_encoding_ready': (
        'continual_reasoning_gym.core.adapters.muon.harmony_cache',
        'ensure_harmony_encoding_ready',
    )
}

__all__, __getattr__, __dir__ = build_lazy_exports(
    __name__,
    globals(),
    EXPORT_MAP,
)
