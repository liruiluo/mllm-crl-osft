set -xeuo pipefail

export PYTHONUNBUFFERED=1
export VLLM_ASCEND_ENABLE_NZ=0
export HYDRA_FULL_ERROR=1
export TIKTOKEN_ENCODINGS_BASE=./tiktoken_cache

project_name="mllm_crl_osft"
exp_name="qwen3_4b_crl_tasks_algorithmic_grpo_fsdp_vllm_osft_4_910b"
exp_dir="${exp_name}_$(date +%Y-%m-%d-%H-%M-%S)"
mkdir -p "$exp_dir"

n_gpu=4
n_cpu=96
model_path="/models/zhangguoxi/Qwen3-4B"
steps_per_task=50
total_training_steps=500
total_epochs=13

task_config_dir="$(
  python - <<'PY'
from pathlib import Path
import os
import sys

project_root = Path.cwd().resolve()
workspace_root = project_root.parent
sys.path.insert(0, str(workspace_root / "rlvr-crl-4npu" / "mllm-crl"))

import mllm_crl

print(
    Path(mllm_crl.__file__).resolve().parent
    / "task"
    / "reasoning_gym"
    / "config"
)
PY
)"

DATA=(
    data.max_prompt_length=1024
    data.max_response_length=1024
    data.train_batch_size=512
    data.filter_overlong_prompts=True
    data.truncation="error"
    data.shuffle=False
    data.dataloader_num_workers=0
)

MODEL=(
    actor_rollout_ref.model.path=$model_path
    actor_rollout_ref.model.use_shm=True
    ++actor_rollout_ref.model.osft.enabled=true
    ++actor_rollout_ref.model.osft.rank_ratio=0.5
    ++actor_rollout_ref.model.osft.initialize_osft=true
    ++actor_rollout_ref.model.osft.upcast_dtype=float32
    ++actor_rollout_ref.model.osft.output_dtype=bfloat16
)

ACTOR=(
    actor_rollout_ref.actor.strategy=fsdp
    actor_rollout_ref.actor.optim.lr=1e-6
    actor_rollout_ref.actor.ppo_mini_batch_size=256
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=10
    ++actor_rollout_ref.actor.entropy_from_logits_with_chunking=True
    actor_rollout_ref.actor.use_kl_loss=True
    actor_rollout_ref.actor.kl_loss_coef=0.001
    actor_rollout_ref.actor.kl_loss_type=low_var_kl
    actor_rollout_ref.actor.entropy_coeff=0.001
)

ROLLOUT=(
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16
    actor_rollout_ref.rollout.gpu_memory_utilization=0.55
    actor_rollout_ref.rollout.load_format="safetensors"
    actor_rollout_ref.rollout.tensor_model_parallel_size=1
    actor_rollout_ref.rollout.name="vllm"
    actor_rollout_ref.rollout.n=5
)

REF=(
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16
    ++actor_rollout_ref.ref.entropy_from_logits_with_chunking=True
)

ALGORITHM=(
    algorithm.adv_estimator="grpo"
)

TRAINER=(
    ++trainer.use_legacy_worker_impl=enable
    trainer.n_gpus_per_node=$n_gpu
    trainer.project_name=$project_name
    trainer.experiment_name=$exp_name
    trainer.val_before_train=False
    trainer.default_local_dir=$exp_dir
    trainer.total_epochs=$total_epochs
    trainer.total_training_steps=$total_training_steps
    trainer.save_freq=$steps_per_task
    trainer.test_freq=$steps_per_task
    trainer.logger="['console','tensorboard','wandb']"
)

MISCS=(
    custom_reward_function.path=pkg://mllm_crl.task.reasoning_gym.reward
    ray_kwargs.ray_init.num_cpus=$n_cpu
    "hydra.searchpath=[file:///verl/verl/trainer/config]"
    hydra.run.dir=$exp_dir
)

FSDP=(
    actor_rollout_ref.actor.fsdp_config.param_offload=True
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
    actor_rollout_ref.actor.fsdp_config.forward_prefetch=True
    actor_rollout_ref.ref.fsdp_config.param_offload=True
    actor_rollout_ref.ref.fsdp_config.forward_prefetch=True
)

python -m mllm_crl_osft.train \
    --config-name ppo_trainer \
    -- \
    ++task_config="$task_config_dir"/crl_tasks_algorithmic.yaml \
    +crl.steps_per_task=$steps_per_task \
    "${DATA[@]}" \
    "${MODEL[@]}" \
    "${ACTOR[@]}" \
    "${ROLLOUT[@]}" \
    "${REF[@]}" \
    "${ALGORITHM[@]}" \
    "${TRAINER[@]}" \
    "${MISCS[@]}" \
    "${FSDP[@]}" \
    "$@" 2>&1 | tee "$exp_dir"/train_log.txt
