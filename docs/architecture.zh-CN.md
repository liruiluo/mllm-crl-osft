# mllm-crl-osft 架构说明

## 目标

这个项目的目标不是重写 `mllm-crl`，而是在不修改上游代码库的前提下，把
`OSFT` 注入到参考实现的 actor 训练路径里。

## 约束

- 不能修改 [`mllm-crl`](/mnt/luolirui/projects/rlvr-crl-4npu/mllm-crl)
- 不能修改 [`verl`](/mnt/luolirui/projects/rlvr-crl-4npu/verl)
- 需要尽量复用参考实现已有的：
  - `GRPO`
  - `CRL`
  - `reward`
  - `vLLM rollout`
  - `FSDP/offload`
  - `Ray trainer`

## 当前实现

项目通过 3 层包装接入：

1. `mllm_crl_osft.train`
   - 对齐上游 `mllm_crl.train`
   - 只把 `TaskRunner` 换成自定义版本

2. `mllm_crl_osft.task_runner.OSFTReasoningGymRunner`
   - 继承上游 `ReasoningGymRunner`
   - 只在 `actor_rollout` worker 选择阶段切到自定义 worker
   - 其余 trainer、dataset、reward、eval 保持上游逻辑

3. `mllm_crl_osft.workers.fsdp_workers.OSFTAsyncActorRolloutRefWorker`
   - 继承上游 `AsyncActorRolloutRefWorker`
   - 只在 actor 模型构建时临时 patch `AutoModel*.from_pretrained`
   - 把模型实例化切换成 `mini_trainer.osft_utils.create_osft_model_class(...)`

## 为什么用 monkeypatch

因为上游 `_build_model_optimizer()` 很长，直接复制一份到新项目里会带来两个问题：

- 后续跟进上游改动很难
- 新项目会逐渐变成事实上的 fork

当前实现只 patch `from_pretrained`，这样：

- 上游 FSDP 包装、optimizer、scheduler、rollout 初始化逻辑仍然沿用原版
- 新项目只负责“actor 从什么类实例化”

## 当前范围

- 只支持 actor 侧 `OSFT`
- 只支持 `ReasoningGym`
- 只支持 `actor.strategy in {fsdp, fsdp2}`
- 只支持 legacy `fsdp_workers` 路径

## 下一步

建议按这个顺序继续：

1. 做 import / config / dry-run 验证
2. 做 actor 单步构建验证
3. 做单步 update 前后 online/offline 对齐
4. 再跑 `algorithmic` 小规模 smoke
5. 最后再跑完整 `10-task CRL`
