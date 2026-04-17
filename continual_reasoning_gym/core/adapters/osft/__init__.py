from __future__ import annotations

from continual_reasoning_gym._lazy_exports import build_lazy_exports

from continual_reasoning_gym.core.adapters.osft.upstream import ensure_upstream_paths

EXPORT_MAP = {
    'OSFTReasoningGymRunner': (
        'continual_reasoning_gym.core.adapters.osft.task_runner',
        'OSFTReasoningGymRunner',
    ),
}

__all__, __getattr__, __dir__ = build_lazy_exports(
    __name__,
    globals(),
    EXPORT_MAP,
    extra_names=('ensure_upstream_paths',),
)
