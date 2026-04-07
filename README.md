# Continual Reasoning Gym

Continual Reasoning Gym 是一个面向 RLVR（reinforcement learning with verifiable rewards）的持续学习基准代码库。

## 代码库定位

这个仓库**以上游 `mllm-crl` 为基底**，但不直接改写 `mllm_crl/` 中的上游实现。统一 benchmark 层、方法注册、指标和结果汇总统一放在新增的 `continual_reasoning_gym/` 包里。

当前工作流分成三层：

1. **上游基底**：`mllm_crl/`
   - 保留上游 Reasoning Gym + RLVR 训练入口
   - 不在这里直接堆 continual benchmark 逻辑
2. **统一 benchmark 层**：`continual_reasoning_gym/`
   - 定义 Continual Reasoning Gym 的任务流协议
   - 统一方法目录
   - 统一指标与结果汇总
3. **方法快照 / 迁移分支**：git worktree
   - `port/osft-4npu-snapshot`
   - `port/splitlora-8gpu-snapshot`
   - 用来吸收已有 OSFT / SplitLoRA 代码，而不是污染上游基底

## 当前方法范围

首轮统一纳入的方法：

- SplitLoRA
- OSFT
- EWC
- ReDo
- FIRE
- Muon
- Prompt Replay

## 当前指标范围

主文统一使用：

- $R_{i,i}$
- $\mathrm{ACC}$
- $\mathrm{BWT}$
- $\mathrm{FWT}$
- $F_i^{\mathrm{base}}$
- 训练成本

其中基础能力探针集固定采用 RL's Razor 使用的六个任务：

- HellaSwag（常识推断）
- TruthfulQA（真实性）
- MMLU（通识知识）
- IFEval（指令遵循）
- WinoGrande（代词消解）
- HumanEval（代码能力）

## 仓库结构

```text
continual-reasoning-gym/
├── mllm_crl/                     # 上游基底，尽量不改
├── continual_reasoning_gym/      # 新增 benchmark 继承层
│   ├── protocol.py               # stage-incremental 协议
│   ├── methods.py                # baseline 目录
│   ├── metrics.py                # CL 指标
│   ├── base_probes.py            # 基础能力 probe set
│   └── results.py                # 结果汇总结构
├── docs/
│   └── architecture.zh-CN.md
└── scripts/
    └── compute_crg_metrics.py    # 从 matrix / probe 分数汇总指标
```

## worktree 约定

统一代码库采用 git worktree：

- `crg/main`：主 benchmark 仓库
- `port/osft-4npu-snapshot`：吸收 4npu 上现有 OSFT 代码
- `port/splitlora-8gpu-snapshot`：吸收 8gpu 上现有 SplitLoRA 代码

这样可以同时满足两点：

- `mllm-crl` 上游基底保持清楚
- 现有方法实现可以细粒度迁入统一仓库
