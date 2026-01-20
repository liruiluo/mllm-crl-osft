import os
import socket
from pprint import pprint

from omegaconf import OmegaConf
from verl.trainer.main_ppo import TaskRunner
from verl.trainer.ppo.utils import need_critic, need_reference_policy
from verl.utils import hf_tokenizer
from verl.utils.config import validate_config
from verl.utils.fs import copy_to_local

from mllm_crl.task.reasoning_gym.datasets import prepare_datasets
from mllm_crl.task.reasoning_gym.ray_ppo_trainer import RayPPOTrainer


class ReasoningGymRunner(TaskRunner):
    def run(self, config):
        print(
            f"TaskRunner hostname: {socket.gethostname()}, PID: {os.getpid()}"
        )
        pprint(OmegaConf.to_container(config, resolve=True))
        OmegaConf.resolve(config)

        actor_rollout_cls, ray_worker_group_cls = (
            self.add_actor_rollout_worker(config)
        )
        self.add_critic_worker(config)

        # Add a reference policy worker if KL loss or KL reward is used.
        self.add_ref_policy_worker(config, actor_rollout_cls)

        # validate config
        validate_config(
            config=config,
            use_reference_policy=need_reference_policy(
                self.role_worker_mapping
            ),
            use_critic=need_critic(config),
        )

        # Download the checkpoint from HDFS to the local machine.
        # `use_shm` determines whether to use shared memory, which could
        # lead to faster model loading if turned on
        local_path = copy_to_local(
            config.actor_rollout_ref.model.path,
            use_shm=config.actor_rollout_ref.model.get("use_shm", False),
        )

        trust_remote_code = config.data.get("trust_remote_code", False)
        tokenizer = hf_tokenizer(
            local_path, trust_remote_code=trust_remote_code
        )

        resource_pool_manager = self.init_resource_pool_mgr(config)

        # Initialize the PPO trainer.
        train_dataset, val_dataset = prepare_datasets(config, tokenizer)
        trainer = RayPPOTrainer(
            config=config,
            tokenizer=tokenizer,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            role_worker_mapping=self.role_worker_mapping,
            resource_pool_manager=resource_pool_manager,
            ray_worker_group_cls=ray_worker_group_cls,
            max_output_length=config.data.max_response_length,
        )
        # Initialize the workers of the trainer.
        trainer.init_workers()

        # Start the training process.
        trainer.fit()
