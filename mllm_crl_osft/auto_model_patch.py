from __future__ import annotations

from contextlib import contextmanager
import inspect
from typing import Iterator

from transformers import (
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoModelForVision2Seq,
)

from .osft_config import OSFTConfig
from .upstream import ensure_upstream_paths

ensure_upstream_paths()

from mini_trainer.osft_utils import _build_osft_kwargs, _set_osft_dtypes, create_osft_model_class
from mini_trainer.utils import get_model_class_from_config


AUTO_MODEL_CLASSES = (
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoModelForVision2Seq,
)


def _make_patched_from_pretrained(model_path: str, osft_config: OSFTConfig):
    actual_model_class = get_model_class_from_config(model_path)
    osft_model_class = create_osft_model_class(actual_model_class)
    osft_kwargs = _build_osft_kwargs(
        osft_rank_ratio=osft_config.rank_ratio,
        osft_target_patterns=osft_config.target_patterns,
    )

    def _patched(cls, pretrained_model_name_or_path, *model_args, **kwargs):
        model = osft_model_class.from_pretrained(
            pretrained_model_name_or_path,
            *model_args,
            initialize_osft=osft_config.initialize_osft,
            fsdp2_lazy_init=osft_config.fsdp2_lazy_init,
            **osft_kwargs,
            **kwargs,
        )
        _set_osft_dtypes(
            model,
            osft_upcast_dtype=osft_config.resolve_upcast_dtype(),
            osft_output_dtype=osft_config.resolve_output_dtype(),
        )
        return model

    return classmethod(_patched)


@contextmanager
def patch_auto_model_classes_for_osft(model_path: str, osft_config: OSFTConfig) -> Iterator[None]:
    if not osft_config.enabled:
        yield
        return

    patched_descriptor = _make_patched_from_pretrained(model_path, osft_config)
    originals = {
        model_class: inspect.getattr_static(model_class, "from_pretrained")
        for model_class in AUTO_MODEL_CLASSES
    }
    try:
        for model_class in AUTO_MODEL_CLASSES:
            setattr(model_class, "from_pretrained", patched_descriptor)
        yield
    finally:
        for model_class, original in originals.items():
            setattr(model_class, "from_pretrained", original)
