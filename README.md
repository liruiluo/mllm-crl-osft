# 安装

## 环境配置

| Package       | Version        |
|--------------|----------------|
| verl         | 0.7.0.dev0     |
| vlllm        | 0.11.0+empty   |
| vllm_ascend  | 0.11.0rc1      |
| torch        | 2.7.1          |
| torch_npu    | 2.7.1          |

使用昇腾910b的话推荐使用基于`quay.io/ascend/verl:verl-8.3.rc1-910b-ubuntu22.04-py3.11-v0.7.0`构建的镜像。使用英伟达显卡的话可以忽略上面的`torch_npu`和`vllm_ascend`，先安装`torch`、`verl`和`vllm`三者即可。

## 代码安装
完成环境配置后，在同一个Python环境中视安装目的执行下述命令。

* 非开发模式
    ```bash
    pip install .
    ```

* 开发模式
    ```bash
    pip install -e ".[dev]"
    pre-commit install
    ```

# 模型训练
建议采取下列路径结构
```
awesome-name/
├── mllm-crl/   <--- 此repo
├── verl/ <--- 克隆 verl v0.7或者软链/verl，方便查看verl代码
├── reasoning-gym/ <--- 克隆ReasoningGYM，但不要安装，只是查看代码
└── experiments/ <--- 安装此repo后在此路径下运行训练命令
    ├── ...
    └── ...
```
## ReasoningGYM

verl有许多可以配置的参数，下面的运行命令主要参考了`verl/examples/grpo_trainer/run_qwen3-8b_npu.sh`中和`reasoning-gym/training/configs/inter_generalisation/algorithmic_qwen_3b.yaml`。使用英伟达的卡时运行命令可能略有不同，可以参考verl给的例子。一些要点：
* Qwen3的上下文为32k，对于RLVR来说有点太长，故我们使用一个上下文长度为8k的模型，通过修改config.json实现。
* 我们使用的模型较小，进行off-policy训练可能导致熵一直增加，故将ppo_mini_batch_size设定为train_batch_size。
* verl的许多例子中rollout均为5，我们也使用这个值。
* ReasoningGYM默认max_response_length为2048。训练时会出现少量超长response，是主要的性能瓶颈。我们参考verl中的例子将其设置为1024。

```
  PYTHONUNBUFFERED=1 VLLM_ASCEND_ENABLE_NZ=0 HYDRA_FULL_ERROR=1 \
python -m mllm_crl.train \
  --config-dir /mnt/zhangguoxi/Projects/llm_cl/reasoning-gym/training/configs/inter_generalisation \
  --config-name algorithmic_qwen_3b \
  -- \
  "hydra.searchpath=[file:///verl/verl/trainer/config]" \
  actor_rollout_ref.actor.strategy=fsdp \
  actor_rollout_ref.actor.optim.lr=5e-6 \
  actor_rollout_ref.actor.ppo_mini_batch_size=32 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=10 \
  actor_rollout_ref.actor.fsdp_config.param_offload=False \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
  actor_rollout_ref.actor.fsdp_config.forward_prefetch=True \
  ++actor_rollout_ref.actor.entropy_from_logits_with_chunking=True \
  actor_rollout_ref.actor.use_torch_compile=False \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=32 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.7 \
  actor_rollout_ref.rollout.load_format=auto \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.max_num_seqs=32 \
  actor_rollout_ref.rollout.max_model_len=8192 \
  actor_rollout_ref.rollout.max_num_batched_tokens=8192 \
  actor_rollout_ref.rollout.n=5 \
  actor_rollout_ref.model.path=/models/zhangguoxi/Qwen3-1.7B-Base-8k \
  actor_rollout_ref.model.lora_rank=64 \
  actor_rollout_ref.model.lora_alpha=64 \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=32 \
  actor_rollout_ref.ref.fsdp_config.param_offload=True \
  actor_rollout_ref.ref.fsdp_config.forward_prefetch=True \
  ++actor_rollout_ref.ref.entropy_from_logits_with_chunking=True \
  actor_rollout_ref.ref.use_torch_compile=False \
  trainer.n_gpus_per_node=4 \
  trainer.project_name=llm_cl \
  trainer.device=npu \
  trainer.experiment_name=composite_algorithmic_qwen3_1.7b_8k_lora \
  trainer.val_before_train=False \
  ray_kwargs.ray_init.num_cpus=32 \
  reward_model.use_reward_loop=False \
  data.dataloader_num_workers=4 \
  data.train_batch_size=32 \
  data.truncation='error' \
  data.max_response_length=1024 \
  2>&1 | tee algorithmic_qwen3_1.7b_8k.log
```
