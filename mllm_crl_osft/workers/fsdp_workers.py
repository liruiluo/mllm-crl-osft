from __future__ import annotations

from ..auto_model_patch import patch_auto_model_classes_for_osft
from ..osft_config import load_osft_config
from ..upstream import ensure_upstream_paths

ensure_upstream_paths()

from verl.workers.fsdp_workers import AsyncActorRolloutRefWorker


class OSFTAsyncActorRolloutRefWorker(AsyncActorRolloutRefWorker):
    """Actor worker wrapper that injects OSFT only for actor model construction."""

    def _build_model_optimizer(self, *args, role="actor", model_path=None, **kwargs):
        osft_config = load_osft_config(getattr(self.config, "model", None))
        if role != "actor" or not osft_config.enabled:
            return super()._build_model_optimizer(
                *args,
                role=role,
                model_path=model_path,
                **kwargs,
            )

        if self.rank == 0:
            print(
                "[OSFT] enabling actor-side OSFT wrapper "
                f"(rank_ratio={osft_config.rank_ratio}, "
                f"target_patterns={osft_config.target_patterns or 'auto'})"
            )

        with patch_auto_model_classes_for_osft(model_path=model_path, osft_config=osft_config):
            return super()._build_model_optimizer(
                *args,
                role=role,
                model_path=model_path,
                **kwargs,
            )
