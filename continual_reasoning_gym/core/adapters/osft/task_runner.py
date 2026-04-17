from __future__ import annotations

import importlib
import os

import ray

from continual_reasoning_gym.data.datasets import (
    CrlTaskSwitchingDataset,
    prepare_datasets,
)
from continual_reasoning_gym.core.adapters.osft.upstream import (
    ensure_upstream_paths,
    ensure_verl_config_compatibility,
)
from continual_reasoning_gym.core.adapters.osft.workers_fsdp import (
    OSFTAsyncActorRolloutRefWorker,
)
from continual_reasoning_gym.core.adapters.osft.utils import (
    load_osft_config,
    repair_crl_dataloader_state_dict,
)
from continual_reasoning_gym.data.reasoning_gym_runner import (
    BenchmarkReasoningGymRunner,
)

ensure_upstream_paths()
ensure_verl_config_compatibility()

RayWorkerGroup = importlib.import_module(
    'verl.single_controller.ray'
).RayWorkerGroup
ray_trainer_module = importlib.import_module('verl.trainer.ppo.ray_trainer')
RayPPOTrainer = ray_trainer_module.RayPPOTrainer
Role = ray_trainer_module.Role
find_latest_ckpt_path = importlib.import_module(
    'verl.utils.checkpoint.checkpoint_manager'
).find_latest_ckpt_path


def sync_crl_dataset_to_global_step(
    dataset: CrlTaskSwitchingDataset,
    global_step: int,
) -> None:
    if global_step < 0:
        raise ValueError(
            f'global_step must be non-negative, got {global_step}'
        )

    task_idx = (
        global_step // dataset.steps_per_task
    ) % len(dataset.task_specs)
    dataset.train_steps = int(global_step)
    dataset.set_task(task_idx)
    if dataset.val_dataset is not None:
        dataset.val_dataset.set_task(task_idx)


def install_crl_dataset_state_patch() -> None:
    if hasattr(CrlTaskSwitchingDataset, "sync_to_global_step"):
        return

    def state_dict(self) -> dict[str, int]:
        return {
            "task_idx": int(self.task_idx),
            "train_steps": int(self.train_steps),
        }

    def load_state_dict(self, state_dict: dict[str, int]) -> None:
        task_idx = int(state_dict["task_idx"])
        train_steps = int(state_dict["train_steps"])
        self.train_steps = train_steps
        self.set_task(task_idx)
        if self.val_dataset is not None:
            self.val_dataset.set_task(task_idx)

    def sync_to_global_step(self, global_step: int) -> None:
        sync_crl_dataset_to_global_step(self, global_step)

    CrlTaskSwitchingDataset.state_dict = state_dict
    CrlTaskSwitchingDataset.load_state_dict = load_state_dict
    CrlTaskSwitchingDataset.sync_to_global_step = sync_to_global_step


def resolve_resume_global_step_folder(config) -> str | None:
    if config.trainer.resume_mode == "disable":
        return None

    if config.trainer.resume_mode == "resume_path":
        global_step_folder = config.trainer.resume_from_path
        if not isinstance(global_step_folder, str):
            raise ValueError(
                'trainer.resume_from_path must be a string when '
                'resume_mode=resume_path'
            )
        if not os.path.isabs(global_step_folder):
            global_step_folder = os.path.join(os.getcwd(), global_step_folder)
        return global_step_folder

    checkpoint_folder = config.trainer.default_local_dir
    if not os.path.isabs(checkpoint_folder):
        checkpoint_folder = os.path.join(os.getcwd(), checkpoint_folder)
    return find_latest_ckpt_path(checkpoint_folder)


class OSFTRayPPOTrainer(RayPPOTrainer):
    def _load_checkpoint(self):
        super()._load_checkpoint()

        if not bool(self.config.get("crl", {}).get("enabled", False)):
            return
        if self.global_steps <= 0:
            return

        global_step_folder = resolve_resume_global_step_folder(self.config)
        if global_step_folder is None:
            return

        repaired_state_dict, repaired = repair_crl_dataloader_state_dict(
            self.train_dataloader.state_dict(),
            global_step=self.global_steps,
            dataloader_len=len(self.train_dataloader),
            train_batch_size=int(self.config.data.train_batch_size),
            steps_per_task=int(self.config.crl.steps_per_task),
            task_count=len(self.train_dataset.task_specs),
        )
        if repaired:
            self.train_dataloader.load_state_dict(repaired_state_dict)
            dataset_state = repaired_state_dict["dataset_state"]
            self.train_dataset.load_state_dict(dataset_state)
            print(
                '[OSFT] repaired CRL dataloader state for global_step '
                f"{self.global_steps}: "
                f"yielded={repaired_state_dict['_num_yielded']}, "
                f"train_steps={dataset_state['train_steps']}, "
                f"task_idx={dataset_state['task_idx']}"
            )

        dataloader_local_path = os.path.join(global_step_folder, "data.pt")
        if os.path.exists(dataloader_local_path):
            return

        steps_per_task = int(self.config.crl.steps_per_task)
        if self.global_steps % steps_per_task != 0:
            raise ValueError(
                'Missing CRL dataloader state at a non-boundary checkpoint. '
                f'global_step={self.global_steps}, '
                f'steps_per_task={steps_per_task}, '
                f'checkpoint={global_step_folder}'
            )

        for dataset in (self.train_dataset, self.val_dataset):
            if not hasattr(dataset, "sync_to_global_step"):
                raise ValueError(
                    'Dataset does not support CRL resume inference: '
                    f'{type(dataset)!r}'
                )
            dataset.sync_to_global_step(self.global_steps)

        print(
            "[OSFT] inferred CRL dataset state from global_step "
            f"{self.global_steps} because {dataloader_local_path} is missing"
        )


install_crl_dataset_state_patch()


class OSFTReasoningGymRunner(BenchmarkReasoningGymRunner):
    """ReasoningGym task runner using the wrapper actor worker.

    The wrapper is a no-op for baseline runs and only activates OSFT logic when
    ``actor_rollout_ref.osft.enabled=true``.
    """

    trainer_cls = OSFTRayPPOTrainer

    def add_actor_rollout_worker(self, config):
        osft_config = load_osft_config(config.actor_rollout_ref)
        use_legacy_worker_impl = config.trainer.get(
            'use_legacy_worker_impl',
            'auto',
        )
        if use_legacy_worker_impl == "disable":
            return super().add_actor_rollout_worker(config)

        strategy = config.actor_rollout_ref.actor.strategy
        if strategy not in {"fsdp", "fsdp2"}:
            return super().add_actor_rollout_worker(config)

        if osft_config.enabled:
            print("[OSFT] actor-side wrapper is enabled for the actor worker")
        else:
            print(
                '[OSFT] using wrapper worker in pass-through mode for '
                'baseline diagnostics'
            )

        self.role_worker_mapping[Role.ActorRollout] = ray.remote(
            OSFTAsyncActorRolloutRefWorker
        )
        self.mapping[Role.ActorRollout] = "global_pool"
        return OSFTAsyncActorRolloutRefWorker, RayWorkerGroup
