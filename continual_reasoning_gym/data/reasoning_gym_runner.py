from __future__ import annotations

import importlib
import os
import socket
import sys
from pathlib import Path
from pprint import pprint

BENCHMARK_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = BENCHMARK_ROOT.parent
for candidate in (
    BENCHMARK_ROOT,
    WORKSPACE_ROOT / 'mllm-crl',
    WORKSPACE_ROOT / 'verl',
    WORKSPACE_ROOT / 'mllm-crl' / 'verl',
    Path('/workspace/verl'),
    Path('/verl'),
):
    if candidate.exists():
        candidate_text = str(candidate.resolve())
        if candidate_text not in sys.path:
            sys.path.insert(0, candidate_text)

omegaconf_module = importlib.import_module('omegaconf')
trainer_module = importlib.import_module('verl.trainer.ppo.ray_trainer')
reward_module = importlib.import_module('verl.trainer.ppo.reward')
utils_module = importlib.import_module('verl.trainer.ppo.utils')
verl_utils_module = importlib.import_module('verl.utils')
verl_config_module = importlib.import_module('verl.utils.config')
verl_fs_module = importlib.import_module('verl.utils.fs')
datasets_module = importlib.import_module('continual_reasoning_gym.data.datasets')
substrate_bridge_module = importlib.import_module(
    'continual_reasoning_gym.integration.substrate_bridge'
)

OmegaConf = omegaconf_module.OmegaConf
RayPPOTrainer = trainer_module.RayPPOTrainer
load_reward_manager = reward_module.load_reward_manager
need_critic = utils_module.need_critic
need_reference_policy = utils_module.need_reference_policy
hf_processor = verl_utils_module.hf_processor
hf_tokenizer = verl_utils_module.hf_tokenizer
validate_config = verl_config_module.validate_config
copy_to_local = verl_fs_module.copy_to_local
prepare_datasets = datasets_module.prepare_datasets
ReasoningGymRunner = substrate_bridge_module.ReasoningGymRunner


class BenchmarkReasoningGymRunner(ReasoningGymRunner):
    trainer_cls = RayPPOTrainer

    def before_setup(self, config) -> None:
        """Method-specific preflight before runtime wiring begins."""

    def prepare_runner_datasets(
        self,
        config,
        tokenizer,
        train_dataset,
        val_dataset,
    ):
        """Allow adapters to wrap or replace train/val datasets."""
        return train_dataset, val_dataset

    def after_init_workers(
        self,
        config,
        trainer,
        train_dataset,
        val_dataset,
    ) -> None:
        """Install adapter-specific hooks after workers are ready."""

    def run(self, config):
        print(
            f'TaskRunner hostname: {socket.gethostname()}, PID: {os.getpid()}'
        )
        pprint(OmegaConf.to_container(config, resolve=True))
        OmegaConf.resolve(config)
        self.before_setup(config)

        (
            actor_rollout_cls,
            ray_worker_group_cls,
        ) = self.add_actor_rollout_worker(config)
        self.add_critic_worker(config)
        self.add_ref_policy_worker(config, actor_rollout_cls)

        validate_config(
            config=config,
            use_reference_policy=need_reference_policy(config),
            use_critic=need_critic(config),
        )

        local_path = copy_to_local(
            config.actor_rollout_ref.model.path,
            use_shm=config.actor_rollout_ref.model.get('use_shm', False),
        )

        trust_remote_code = config.data.get('trust_remote_code', False)
        tokenizer = hf_tokenizer(
            local_path,
            trust_remote_code=trust_remote_code,
        )
        processor = hf_processor(
            local_path,
            trust_remote_code=trust_remote_code,
            use_fast=True,
        )

        reward_kwargs = config.reward_model.get('reward_kwargs', {})
        reward_fn = load_reward_manager(
            config,
            tokenizer,
            num_examine=0,
            **reward_kwargs,
        )
        val_reward_fn = load_reward_manager(
            config,
            tokenizer,
            num_examine=1,
            **reward_kwargs,
        )

        resource_pool_manager = self.init_resource_pool_mgr(config)
        train_dataset, val_dataset = prepare_datasets(config, tokenizer)
        train_dataset, val_dataset = self.prepare_runner_datasets(
            config,
            tokenizer,
            train_dataset,
            val_dataset,
        )

        trainer = self.trainer_cls(
            config=config,
            tokenizer=tokenizer,
            role_worker_mapping=self.role_worker_mapping,
            resource_pool_manager=resource_pool_manager,
            ray_worker_group_cls=ray_worker_group_cls,
            reward_fn=reward_fn,
            val_reward_fn=val_reward_fn,
            processor=processor,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
        )
        trainer.init_workers()
        self.after_init_workers(
            config,
            trainer,
            train_dataset,
            val_dataset,
        )
        trainer.fit()
