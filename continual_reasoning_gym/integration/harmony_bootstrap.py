from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

from continual_reasoning_gym.core.adapters.osft.tiktoken_cache import (
    ensure_harmony_tiktoken_cache,
)

if TYPE_CHECKING:
    from pathlib import Path

DEFAULT_HARMONY_CACHE_DIR = './tiktoken_cache'


def ensure_harmony_runtime_ready(
    base_dir: str | None = None,
) -> Path:
    cache_dir = ensure_harmony_tiktoken_cache(
        base_dir or DEFAULT_HARMONY_CACHE_DIR
    )
    openai_harmony = importlib.import_module('openai_harmony')

    openai_harmony.load_harmony_encoding(
        openai_harmony.HarmonyEncodingName.HARMONY_GPT_OSS
    )
    return cache_dir
