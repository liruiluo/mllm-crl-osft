import hydra
import ray
from omegaconf import open_dict
from verl.trainer.main_ppo import run_ppo
from verl.utils.device import auto_set_device

from mllm_crl.task import ReasoningGymRunner


@hydra.main(version_base=None)
def main(config):
    """Main entry point for PPO training with Hydra configuration management.

    Args:
        config_dict: Hydra configuration dictionary containing training
        parameters.
    """
    with open_dict(config):
        # Remove no longer supported keys
        config.actor_rollout_ref.rollout.pop("use_fire_sampling")
    auto_set_device(config)
    task_runner_class = ray.remote(num_cpus=1)(ReasoningGymRunner)
    run_ppo(config, task_runner_class)


if __name__ == "__main__":
    main()
