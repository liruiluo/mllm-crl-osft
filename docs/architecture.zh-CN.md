# Continual Reasoning Gym 架构说明

## 1. 总体原则

Continual Reasoning Gym 以上游 `mllm-crl` 为基底，但不直接把 continual benchmark 逻辑堆进 `mllm_crl/`。原因有两点：

1. `mllm_crl` 作为上游基底，应保持可追踪、可继承
2. OSFT / SplitLoRA 已经在不同机器上长出了各自的 continual 代码，统一时更适合新增一层 benchmark 继承层，而不是回写上游

因此，这个仓库采用“**上游基底 + benchmark 继承层 + 方法快照 worktree**”三层结构。

## 2. 三层结构

### 2.1 上游基底：`mllm_crl/`

这一层保留原始的 Reasoning Gym + RLVR 训练入口。当前仓库不在这一层直接增加 Continual Reasoning Gym 的专有逻辑。

### 2.2 benchmark 继承层：`continual_reasoning_gym/`

这一层负责统一：

- stage-incremental task stream 协议
- baseline 方法目录
- continual learning 指标
- 基础能力 probe set
- 结果矩阵与主文汇总

这里是 Continual Reasoning Gym 的主实现层。

### 2.3 方法快照 worktree

当前已有两个方法快照：

- `port/osft-4npu-snapshot`
- `port/splitlora-8gpu-snapshot`

这两个 worktree 的作用不是直接拿来当最终主线，而是作为迁移参考：

- 先把远端机器上的现有工作树冻结成快照
- 再把可复用实现细粒度迁入 `crg/main`

## 3. 方法组织

当前方法族固定为：

1. 大模型上的参数隔离 / 更新隔离
   - SplitLoRA
   - OSFT
2. 正则化 / 参数巩固
   - EWC
3. 重置
   - ReDo
   - FIRE
4. 优化器
   - Muon
5. 经验重放
   - Prompt Replay

其中：

- OSFT / SplitLoRA 先从已有快照迁入
- EWC / ReDo / FIRE / Muon / Prompt Replay 在统一 benchmark 层中实现

## 4. 指标组织

Continual Reasoning Gym 主文默认使用：

- $R_{i,i}$
- $\mathrm{ACC}$
- $\mathrm{BWT}$
- $\mathrm{FWT}$
- $F_i^{\mathrm{base}}$
- 训练成本

这里不单列一个额外的任务流内 Forgetting 公式，而是直接用负的 $\mathrm{BWT}$ 解释旧任务退化。

基础能力遗忘使用固定 probe battery：

- HellaSwag
- TruthfulQA
- MMLU
- IFEval
- WinoGrande
- HumanEval

## 5. 下一步实现顺序

1. 在 `continual_reasoning_gym/` 中补齐协议、方法目录、指标与结果结构
2. 吸收 OSFT / SplitLoRA 的现有 continual 代码
3. 为 EWC / ReDo / FIRE / Muon / Prompt Replay 建立统一入口
4. 对已有结果先做一次统一汇总
5. 再启动其余 baseline 的新实验
