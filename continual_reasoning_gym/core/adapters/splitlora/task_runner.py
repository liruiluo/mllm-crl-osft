"""SplitLoRA-aware task runner for Reasoning Gym continual RL."""

from __future__ import annotations

import ray
from verl.single_controller.ray import RayWorkerGroup
from verl.trainer.ppo.ray_trainer import Role

from continual_reasoning_gym.data.reasoning_gym_runner import (
    BenchmarkReasoningGymRunner,
)
from continual_reasoning_gym.core.adapters.splitlora.peft_patch import (
    resolve_splitlora_config,
    splitlora_is_enabled,
)
from continual_reasoning_gym.core.adapters.splitlora.worker import (
    SplitLoRAActorRolloutRefWorker,
)
from continual_reasoning_gym.core.task_lifecycle import (
    install_task_switch_hook,
    resolve_initial_task_name,
)


class SplitLoRAReasoningGymRunner(BenchmarkReasoningGymRunner):
    """Reasoning Gym runner with SplitLoRA worker injection and task hooks."""

    def add_actor_rollout_worker(self, config):
        use_legacy_worker_impl = config.trainer.get(
            'use_legacy_worker_impl',
            'auto',
        )
        if use_legacy_worker_impl == 'disable':
            return super().add_actor_rollout_worker(config)

        if config.actor_rollout_ref.actor.strategy not in {'fsdp', 'fsdp2'}:
            return super().add_actor_rollout_worker(config)

        actor_rollout_cls = SplitLoRAActorRolloutRefWorker
        ray_worker_group_cls = RayWorkerGroup
        self.role_worker_mapping[Role.ActorRollout] = ray.remote(
            actor_rollout_cls
        )
        self.mapping[Role.ActorRollout] = 'global_pool'
        return actor_rollout_cls, ray_worker_group_cls

    def before_setup(self, config) -> None:
        if splitlora_is_enabled(
            config.actor_rollout_ref.model
        ) and not self.supports_splitlora(config):
            raise ValueError(
                'SplitLoRA currently supports legacy fsdp/fsdp2 actor workers '
                'only. Set trainer.use_legacy_worker_impl to auto/enable and '
                'use actor_rollout_ref.actor.strategy=fsdp or fsdp2.'
            )
    def after_init_workers(
        self,
        config,
        trainer,
        train_dataset,
        val_dataset,
    ) -> None:
        if splitlora_is_enabled(config.actor_rollout_ref.model):
            initial_task_name = self.initial_task_name(config, train_dataset)
            self.activate_splitlora_task(trainer, initial_task_name)
            self.install_splitlora_task_switch_hook(trainer, train_dataset)

    def activate_splitlora_task(self, trainer, task_name: str) -> None:
        print(f'[SplitLoRA] activate task adapter: {task_name}')
        trainer.actor_rollout_wg.activate_splitlora_task(task_name)

    def install_splitlora_task_switch_hook(
        self,
        trainer,
        train_dataset,
    ) -> None:
        def activate_current_task(_previous_task, current_task) -> None:
            self.activate_splitlora_task(trainer, current_task)

        install_task_switch_hook(
            train_dataset,
            on_task_switch=activate_current_task,
            hook_attr='_splitlora_hook_installed',
        )

    def initial_task_name(self, config, train_dataset) -> str:
        splitlora_config = resolve_splitlora_config(
            config.actor_rollout_ref.model
        )
        fallback = 'task_0'
        if splitlora_config is not None:
            fallback = str(splitlora_config.initial_task_name)
        return resolve_initial_task_name(train_dataset, fallback)

    def supports_splitlora(self, config) -> bool:
        use_legacy_worker_impl = config.trainer.get(
            'use_legacy_worker_impl',
            'auto',
        )
        strategy = config.actor_rollout_ref.actor.strategy
        return (
            use_legacy_worker_impl != 'disable'
            and strategy in {'fsdp', 'fsdp2'}
        )
