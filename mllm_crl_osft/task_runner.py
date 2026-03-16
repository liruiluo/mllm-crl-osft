from __future__ import annotations

import ray

from .osft_config import load_osft_config
from .upstream import ensure_upstream_paths
from .workers import OSFTAsyncActorRolloutRefWorker

ensure_upstream_paths()

from mllm_crl.task.reasoning_gym.task_runner import ReasoningGymRunner
from verl.single_controller.ray import RayWorkerGroup
from verl.trainer.ppo.ray_trainer import Role


class OSFTReasoningGymRunner(ReasoningGymRunner):
    """ReasoningGym task runner that swaps in an actor-side OSFT worker."""

    def add_actor_rollout_worker(self, config):
        osft_config = load_osft_config(config.actor_rollout_ref.model)
        if not osft_config.enabled:
            return super().add_actor_rollout_worker(config)

        use_legacy_worker_impl = config.trainer.get("use_legacy_worker_impl", "auto")
        if use_legacy_worker_impl == "disable":
            raise NotImplementedError(
                "mllm-crl-osft currently targets the legacy fsdp_workers path only. "
                "Set trainer.use_legacy_worker_impl=enable or auto."
            )

        strategy = config.actor_rollout_ref.actor.strategy
        if strategy not in {"fsdp", "fsdp2"}:
            raise NotImplementedError(
                f"mllm-crl-osft currently supports actor.strategy in {{'fsdp','fsdp2'}}, got {strategy!r}"
            )

        self.role_worker_mapping[Role.ActorRollout] = ray.remote(OSFTAsyncActorRolloutRefWorker)
        self.mapping[Role.ActorRollout] = "global_pool"
        return OSFTAsyncActorRolloutRefWorker, RayWorkerGroup
