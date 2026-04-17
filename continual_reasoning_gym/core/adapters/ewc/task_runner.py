from __future__ import annotations

import ray
from verl.single_controller.ray import RayWorkerGroup
from verl.trainer.ppo.ray_trainer import Role

from continual_reasoning_gym.core.adapters.ewc.worker import EWCActorRolloutRefWorker
from continual_reasoning_gym.data.reasoning_gym_runner import (
    BenchmarkReasoningGymRunner,
)
from continual_reasoning_gym.core.task_lifecycle import (
    install_task_switch_hook,
    resolve_initial_task_name,
)


class EWCReasoningGymRunner(BenchmarkReasoningGymRunner):
    def add_actor_rollout_worker(self, config):
        use_legacy_worker_impl = config.trainer.get(
            'use_legacy_worker_impl',
            'auto',
        )
        if use_legacy_worker_impl == 'disable':
            return super().add_actor_rollout_worker(config)

        if config.actor_rollout_ref.actor.strategy not in {'fsdp', 'fsdp2'}:
            return super().add_actor_rollout_worker(config)

        actor_rollout_cls = EWCActorRolloutRefWorker
        ray_worker_group_cls = RayWorkerGroup
        self.role_worker_mapping[Role.ActorRollout] = ray.remote(
            actor_rollout_cls
        )
        self.mapping[Role.ActorRollout] = 'global_pool'
        return actor_rollout_cls, ray_worker_group_cls

    def after_init_workers(
        self,
        config,
        trainer,
        train_dataset,
        val_dataset,
    ) -> None:
        initial_task_name = resolve_initial_task_name(train_dataset, 'task_0')
        trainer.actor_rollout_wg.set_ewc_task(initial_task_name)

        def on_task_switch(previous_task, current_task) -> None:
            trainer.actor_rollout_wg.consolidate_ewc_task(
                previous_task,
                current_task,
            )

        install_task_switch_hook(
            train_dataset,
            on_task_switch=on_task_switch,
            hook_attr='_ewc_hook_installed',
        )
