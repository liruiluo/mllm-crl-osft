# mllm-crl-osft 使用说明

## 目录

- 项目根目录：[`/mnt/luolirui/projects/mllm-crl-osft`](/mnt/luolirui/projects/mllm-crl-osft)
- 只读上游：
  - [`mllm-crl`](/mnt/luolirui/projects/rlvr-crl-4npu/mllm-crl)
  - [`verl`](/mnt/luolirui/projects/rlvr-crl-4npu/verl)
  - [`mini_trainer/src`](/mnt/luolirui/projects/mini_trainer/src)

## 默认路径解析

项目默认假设这三个目录和本项目是同级关系。

如果路径不同，可以设置：

- `MLLM_CRL_UPSTREAM_ROOT`
- `VERL_UPSTREAM_ROOT`
- `MINI_TRAINER_SRC_ROOT`

## 入口

训练入口：

```bash
python -m mllm_crl_osft.train --config-name ppo_trainer -- ...
```

## OSFT 配置

当前放在：

```text
actor_rollout_ref.model.osft
```

字段：

- `enabled`
- `rank_ratio`
- `target_patterns`
- `initialize_osft`
- `fsdp2_lazy_init`
- `upcast_dtype`
- `output_dtype`

最小示例：

```text
+actor_rollout_ref.model.osft.enabled=true
+actor_rollout_ref.model.osft.rank_ratio=0.5
+actor_rollout_ref.model.osft.initialize_osft=true
```

## 参考脚本

见：

- [`crl_tasks_algorithmic_qwen3_4b_grpo_fsdp_vllm_osft_910b.sh`](/mnt/luolirui/projects/mllm-crl-osft/example_scripts/reasoning_gym/crl_tasks_algorithmic_qwen3_4b_grpo_fsdp_vllm_osft_910b.sh)

## 当前限制

- 不支持修改上游仓库
- 不支持 new engine worker 路径
- 还没有做完整实验验证
- 目前优先目标是把 actor-side `OSFT` 注入点稳定下来
