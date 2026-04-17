from __future__ import annotations

from continual_reasoning_gym._lazy_exports import build_lazy_exports

EXPORT_MAP = {
    'Muon': (
        'continual_reasoning_gym.core.mechanisms.optim.muon',
        'Muon',
    )
}

__all__, __getattr__, __dir__ = build_lazy_exports(
    __name__,
    globals(),
    EXPORT_MAP,
)
