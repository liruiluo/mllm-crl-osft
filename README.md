# Continual Reasoning Gym

Continual Reasoning Gym 是一个面向 RLVR（reinforcement learning with verifiable rewards）的持续学习基准代码库。

## 代码库定位

这个仓库**以上游 `mllm-crl` 为基底**，但不直接改写 `mllm_crl/` 中的上游实现。统一 benchmark 层、方法注册、指标和结果汇总统一放在新增的 `continual_reasoning_gym/` 包里。

需要先分清两层 `mllm-crl` 语义：

- **sibling repo**：`../mllm-crl`
  - 当前工作区里真正的 **canonical substrate reference**
  - 用来核对 canonical example scripts、upstream worker 路径与 protocol reference
- **repo 内 `mllm_crl/`**
  - 当前仓库里的 **substrate mirror / compatibility surface**
  - 作用是让 benchmark repo 在本仓内保持可运行、可审计、可做 boundary guard
  - 这层不应被继续当成“随手塞 benchmark 逻辑的地方”

当前工作流分成三层：

1. **上游基底**：`mllm_crl/`
   - 保留上游 Reasoning Gym + RLVR 训练入口
   - 不在这里直接堆 continual benchmark 逻辑
2. **统一 benchmark 层**：`continual_reasoning_gym/`
   - 定义 Continual Reasoning Gym 的任务流协议
   - 统一方法目录
   - 统一指标与结果汇总
3. **历史迁移参考**
   - 必要时可用 git worktree、独立 snapshot repo、或冻结补丁作为迁移参考
   - 这些参考面不属于 repo 自身的稳定目录 contract
   - 它们的作用是吸收已有 OSFT / SplitLoRA 等实现，而不是污染上游基底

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
- $F_i^{\mathrm{base}}$
- 训练成本

默认 official closure eval 不再跑 full matrix。当前 benchmark-owned 默认是：

- `eval_mode=closure`
- 只评 **task-aligned diagonal + final row**
- 默认 **不带 baseline**
- 因而默认 closure 直接收口：
  - $R_{i,i}$
  - $\mathrm{ACC}$
  - $\mathrm{BWT}$

当前代码默认 **不再把 $\mathrm{FWT}$ 当作 closure 必需项**。原因是这条
CRL 线目前还没有稳定的 **non-CRL 单任务 reference suite**；在没有该参考前，
`FWT` 只应作为显式扩展研究指标，而不是为了出 official result 而强行把 eval
膨胀成多天的 full-matrix 路径。

其中基础能力探针集固定采用 RL's Razor 使用的六个任务：

- HellaSwag（常识推断）
- TruthfulQA（真实性）
- MMLU（通识知识）
- IFEval（指令遵循）
- WinoGrande（代词消解）
- HumanEval（代码能力）

当前 unified benchmark 对这组六项的约定是：

- `conf/base_ability/external_rls_razor.yaml` 作为默认 Hydra 配置
- `prepare` 后的 `manifests/launch.json` / `manifests/eval.json` 会显式携带
  `base_ability.probe_set=rls_razor`
- 若要把外部能力结果并入统一 eval，可向
  `eval/external_base_ability.json` 写入该组六项的分数字典，再由统一
  checkpoint eval 合并进 `benchmark_result.json` / `benchmark_summary.json`
- `eval/external_base_ability.template.json` 会在 prepare 时自动生成，作为
  外部能力结果文件的输入模板

## 仓库结构

```text
continual-reasoning-gym/
├── mllm_crl/                     # 上游基底，尽量不改
├── continual_reasoning_gym/      # importable benchmark core
│   ├── base_ability/             # 基础能力 summary / suites / probes / external eval
│   ├── core/
│   │   ├── adapters/             # 方法适配层（train / task_runner / worker / method glue；OSFT offline CL eval 也归这里）
│   │   ├── mechanisms/           # 可复用机制核（regularization / reset / replay / optim）
│   │   ├── methods.py            # 方法注册与 family metadata
│   │   ├── protocol.py           # canonical protocol / reference metadata
│   │   ├── task_config.py        # task config merge / resolution
│   │   └── task_lifecycle.py     # task switch / current-task lifecycle helpers
│   ├── data/                     # datasets / reasoning_gym_runner
│   ├── evaluation/               # 通用 eval core：checkpoint eval / plan / metrics / normalization / results（runtime context 与方法特有 eval hook 尽量不留在这里）
│   ├── external_backends/        # 外部 runner / harness 适配
│   ├── integration/              # runtime_context / runtime_paths / substrate_bridge / reward_bridge / upstream_guard
│   ├── orchestration/            # prepare / launch / run_execution / train_entrypoint
│   ├── _lazy_exports.py          # package facade 共享 lazy-export helper，避免多个 __init__.py 复制 importlib 模板
├── conf/                         # benchmark-owned Hydra config
│   ├── common/                   # 稳定公共 canonical 配方
│   ├── method/                   # 方法增量
│   ├── base_ability/             # probe set 配置
│   └── task_config/              # task family / task stream
├── docs/
│   ├── architecture.zh-CN.md
│   └── baselines/
├── tools/                        # repo 内部 Python CLI / tool 前门
│   ├── README.md
│   └── ...
├── example_scripts/              # 人直接运行的 shell 启动配方
│   ├── README.md
│   └── reasoning_gym/
└── tests/                        # repo core contract tests
    ├── README.md
    └── ...
```

## 包内 taxonomy：方法适配层 vs 机制核

`continual_reasoning_gym/` 里当前不是只用一套目录来描述方法，而是显式区分两层：

### 1. `core/adapters/*`：end-to-end runnable method packages

这里放的是**一个方法真正跑起来所需的适配层**，例如：

- `train.py`
- `task_runner.py`
- `worker.py`
- 方法私有 config / patch / checkpoint / model glue

也就是说，`core/adapters/*` 回答的是：

- 这个方法在 benchmark 里如何被注册？
- prepare / train / eval / worker 路径怎么接？
- 这个方法自己的 runtime glue 在哪里？

对这层还有一条新的代码组织规则：不要让每个轻量方法的 `task_runner.py` 各自复制整段 runner 主流程。像 EWC / FIRE / ReDo / Prompt Replay / SplitLoRA 这类只是在数据包装、preflight 检查或 task-switch hook 上有差异的方法，应优先复用 `BenchmarkReasoningGymRunner` 的共享 run scaffold，只在 adapter 子类里覆写少量 hook（例如 `before_setup(...)`、`prepare_runner_datasets(...)`、`after_init_workers(...)`）。

同样地，也不要让每个轻量方法的 `train.py` 各自保留一份近似相同的 `@hydra.main(...) + run_reasoning_gym_ppo(...)` 壳。像 Vanilla / EWC / FIRE / ReDo / Prompt Replay / Muon / SplitLoRA 这类共享同一条 benchmark-owned train 主流程的方法，应优先复用 `orchestration/train_entrypoint.py` 里的 `build_reasoning_gym_ppo_main(...)`，只把真正的方法差异（例如 runner class 或少量 runtime pre-hook）留在 adapter 自己的 `train.py`。

### 2. `core/mechanisms/*`：reusable mechanism primitives

这里放的是**可被多个层复用的机制核**，例如：

- `regularization/ewc.py`
- `reset/fire.py`
- `reset/redo.py`
- `replay/prompt_replay.py`
- `optim/muon.py`

它们回答的是：

- EWC penalty 本身怎么定义？
- FIRE / ReDo 的 reset 规则是什么？
- Prompt Replay 的 sampler / dataset / state 机制是什么？
- Muon optimizer kernel 怎么实现？

### 3. 为什么两层都要保留

因为 benchmark repo 既需要：

- **方法级 runnable adapter**：让每个方法能在统一 benchmark 里真正训练/评测
- **机制级 reusable kernel**：让算法 audit、worker、prepare、tests 能复用同一份逻辑

如果只保留 `core/adapters/*`，算法核会被埋进 method-specific glue；  
如果只保留 `regularization/reset/replay/optim`，又不足以表达完整 runnable method path。

当前放置规则可压成一句话：

- **方法私有 train / worker / task-runner / runtime glue** → `core/adapters/*`
- **可跨层复用的算法核 / config / sampler / reset / optimizer 机制** → `core/mechanisms/*`（按 `regularization/`、`reset/`、`replay/`、`optim/` 分桶）

注意：并不是每个方法都需要同时占两层。像 OSFT / SplitLoRA 这类方法私有 runtime 面很厚，所以更多实现自然留在 `core/adapters/*`；而 EWC / FIRE / ReDo / Prompt Replay / Muon 则同时有清晰的“方法适配层 + 机制核”两层。进一步地，`evaluation/checkpoint_eval.py` 这类通用 eval core 如果不得不碰到方法特有差异，也应优先通过 **method metadata / adapter-owned eval hook** 来接，而不是继续把越来越多的 method-specific helper 直接堆在 `evaluation/` 根里。

注意：

- `mllm_crl/` 是 repo 内的 substrate mirror / compatibility surface；当前工作区里真正的 canonical substrate reference 仍优先看 sibling repo `../mllm-crl`
- `conf/` 只放 benchmark-owned Hydra config，不放运行产物、机器私有 glue 或一次性命令记录
- `continual_reasoning_gym/` 现在已经把原先平铺的 benchmark core 再分成 `core/`、`data/`、`integration/`、`orchestration/` 四层；root 只保留包入口与各子包
- `conf/common/` 现在承载稳定公共 canonical 配方；`continual_reasoning_gym/core/protocol.py` 负责协议/引用元数据，不再单独硬编码整批公共训练默认值
- `tools/prepare/prepare_canonical500_matrix.py` 现在也直接读取 `conf/method/*.yaml` 和 `conf/base_ability/*.yaml`，不再在工具里复制一份方法/base-ability 默认值
- `tools/` 和 `tests/` 现在只保留 **benchmark core** 的 repo 级工具与测试
- `example_scripts/` 只放薄 shell 启动配方，不承载 benchmark 核心实现
- `integration/runtime_context.py` 负责 `install_runtime_context(...)` / `resolve_runtime_hooks(...)` 这类 runtime wiring，不再把它们留在 `evaluation/` 这种通用 eval core 名下
- `tools/` 只回答 repo core 的 prepare / run / eval / metrics / audit；其中 `tools/run/train_method_adapter.py` 是少数需要先安装 benchmark-owned runtime context 再进入 adapter train module 的通用前门
- `tools/` 只回答 repo core 的 prepare / run / eval / metrics / audit；当前工作区的 results-board、authoritative queue、live monitor、deploy glue 已经迁到 workspace `工具/canonical500/`
- package facade 也按同样原则收薄：如果多个子包都只是在 `__init__.py` 里声明 `EXPORT_MAP` 做 lazy public API，就不要继续复制 `importlib + __getattr__ + __dir__` 样板；公共样板应统一收进 `_lazy_exports.py`
- 对 adapter 内部也一样：如果多个方法只是在 shared runner 主流程的几个插点上有差异，就把通用 run 流程留在 `data/reasoning_gym_runner.py` 的 `BenchmarkReasoningGymRunner`，让 adapter 只保留方法差异 hook，而不是继续复制整段 `run()`
- 真实运行产物默认写到 workspace 根下：
  - `/home/leadtek/Downloads/projects/crl-benchmark-workspace/运行产物/实验产物/continual-reasoning-gym/`
- 当前工作区专用的 canonical500 运维代码已经迁到：
  - `/home/leadtek/Downloads/projects/crl-benchmark-workspace/工具/canonical500/`

## 历史迁移参考约定

如果需要吸收远端机器上的已有方法实现，可以临时使用 git worktree、
独立 snapshot repo、或冻结补丁作为迁移参考。但这些参考面不应被写成
当前 repo 的稳定结构，也不应替代 `docs/` 里的长期 protocol / audit 文档。

## 首轮统一实验入口

当前仓库的正式 orchestration 入口已经收成 **Hydra-only**：

```bash
python tools/prepare_crg_experiment.py \
  experiment_name=smoke_osft \
  task_config=/abs/path/to/task.yaml \
  model_path=Qwen/Qwen3-4B \
  method=osft
```

随后可直接由主仓执行：

```bash
python tools/run_prepared_experiment.py \
  run_root=/home/leadtek/Downloads/projects/crl-benchmark-workspace/运行产物/实验产物/continual-reasoning-gym/runs/osft/smoke_osft \
  stage=train
```

也可以统一扫当前已准备/已启动的 runs：

```bash
python tools/summarize_crg_runs.py --format markdown
```

它会在 workspace `运行产物/实验产物` 根下创建统一目录（详见 `docs/run-root-contract.md`）：

- `/home/leadtek/Downloads/projects/crl-benchmark-workspace/运行产物/实验产物/continual-reasoning-gym/runs/<method>/<experiment_name>/`

并包含：

- `checkpoints/`
- `eval/`
- `hydra/`
- `logs/`
- `manifests/`
- `metrics/`

并生成：

- `manifests/launch.json`
- `manifests/eval.json`
- `manifests/command.sh`
- `manifests/eval-command.sh`
- `manifests/run-status.json`（执行后）
- `logs/run.log`（执行后）

## Hydra orchestration config

当前主仓新增了 `conf/`：

- `conf/prepare_experiment.yaml`
- `conf/run_prepared_experiment.yaml`
- `conf/common/*/*.yaml`
- `conf/method/*.yaml`

其中目前已覆盖：

- `osft`
- `splitlora`
- `ewc`
- `redo`
- `fire`
- `muon`
- `prompt_replay`

当前建议是：

- 用 Hydra config 作为 orchestration 的配置源
- `launch.json` / `eval.json` 作为冻结后的执行产物
- shared orchestration core 放在 Python module 里
- `tools/prepare_crg_experiment.py` / `tools/run_prepared_experiment.py` 只保留 Hydra 用户接口，不再维护并行的 argparse 正式入口
- 人直接准备 canonical500 例子时，优先使用 `example_scripts/reasoning_gym/*.sh`

当前阶段如果某个方法的 trainer/runtime 还没有完全迁入主仓，脚本会默认把 `repo_root` 指向对应 snapshot worktree，并在 manifest 里把 `source` 标成 `snapshot`。

目前的状态已经分化成两层：

- `splitlora`：默认直接走主仓 runtime，`repo_root` / `method-root` 都落在 `crg/main`
- `osft`：现在也默认直接走主仓 runtime，`repo_root` / `method-root` 都落在 `crg/main`

## 上游基底 guardrail

当前仓库要求 `mllm_crl/` 保持与 upstream 同步；如果需要本地适配，优先放到
`continual_reasoning_gym/`。

可直接运行：

```bash
python tools/audit/audit_mllm_crl_upstream_sync.py \
  --upstream-repo ../mllm-crl
```

当前默认会比较：

- 本地：`./mllm_crl/`
- 上游：`../mllm-crl` 的 `origin/master:mllm_crl`

如果输出 `OK`，说明本地 substrate 仍是纯 upstream 状态；如果失败，就先同步
`mllm_crl/`，不要把 benchmark 逻辑直接写回这层。

## OSFT 评测当前新能力

`tools/eval/evaluate_osft_offline.py` 现在支持两种路径：

1. **fresh eval**
   - 主仓直接加载 `global_step_xxx/actor/huggingface_osft_merged`
   - 重新跑 final row
2. **cached final-row reuse**
   - 如果 `--final-row-output` 已经指向一个完整 `task_results` 文件
   - 主仓会直接复用这个 final row，跳过模型加载与推理
   - 只重建对角线与 CL 指标

第二条路径是为了把旧 OSFT 正式 run 尽快纳入统一仓库口径，而不要求当下必须有空闲加速卡。

- `continual_reasoning_gym/core/suites.py`：family-owned suite metadata（llm/vlm/agent、external roots、selected/deferred task groups）
- `continual_reasoning_gym/integration/agent_suite_bridge.py`：agent suite 的 benchmark-owned bridge contract（stage stream、stage-end eval payload、family result translation），并开始对接 `AgentGym-RL` 的 `executer_logs/step*/rank.json` rollout 输出形状。
- `continual_reasoning_gym/integration/agent_suite_extractors.py`：把 `web_navigation / deep_search / scientific_tasks` 三组任务的 task-specific success/workflow 提取规则冻结到代码里。
- `continual_reasoning_gym/integration/agent_suite_lane.py`：agent suite 的 canonical lane manifest / audit / orchestration glue，负责把 sibling `AgentGym-RL` 的 train/eval 脚本路径、artifact 期望位置、stage payload 与 family result 串起来，并提供 whole-lane preflight 与顺序执行入口。
- `continual_reasoning_gym/integration/vlm_suite_bridge.py`：VLM suite 的 benchmark-owned bridge contract，当前先冻结 `quantitative_reasoning / spatial_reasoning / positional_reasoning` 为 selected first-wave domains，并把单 stage `category_scores + seen_task_scores` 翻成统一 `vlm_stage_end_v1` payload，再把多阶段结果合成 family `benchmark_result.json / benchmark_summary.json`。
- `continual_reasoning_gym/integration/vlm_suite_data.py`：VLM suite 官方 benchmark data root 的 benchmark-owned bootstrap / audit glue，当前把公开 `VisuLogic` 的 `data.jsonl + images.zip` 下载、解压、审计成稳定本地 `data_root`，不再让 staged lane 输入依赖手工下载和手工解压。
- `continual_reasoning_gym/integration/vlm_suite_train_data.py`：VLM suite 官方 training-data root 的 benchmark-owned bootstrap / audit glue，当前把公开 `VisuLogic-Train` 的 `visulogic_train_{qwen,internvl}.jsonl + images.zip` 下载/解压到稳定本地 `data_root`；训练/审计入口通过显式 `train_data_root` 使用这些数据，不写入或 symlink 回 `VisuLogic-Train / VisuLogic-Eval` 上游仓，避免把 vendor repo 当成本地数据槽。
- `continual_reasoning_gym/integration/vlm_suite_lane.py`：VLM suite 的 canonical lane manifest / staged-input prepare / audit / materialize / external-eval orchestration glue，当前先固定 selected 三阶段的 staged `data.jsonl`、`images/`、`generation.log`、`eval_output.jsonl` 落点、stage payload 路径与 family result 路径，并提供从官方 benchmark data root 生成 staged 输入、再调用 `VisuLogic-Eval` 真脚本的 front doors。
- `continual_reasoning_gym/integration/vlm_suite_live.py`：VLM suite 的 live prerequisite audit + local-Ray contract，当前会显式检查本地 `VisuLogic-Train` 的训练脚本、launch wrapper、训练 jsonl、`images/`、Ray CLI/module 与 `127.0.0.1:8265`、reward URL，以及 sibling `VisuLogic-Eval` **eval code root** 是否存在，并给出 benchmark-owned 的本地 Ray head canonical command。
- `tools/metrics/materialize_vlm_stage_payload.py` / `tools/metrics/materialize_vlm_family_result.py`：repo-owned 的 VLM materializer front doors；前者把单个 `VisuLogic-Eval` 输出 jsonl 翻成 stage payload，后者把多阶段 payload 合成 family result。
- `tools/prepare/bootstrap_vlm_suite_benchmark_data.py` / `tools/audit/audit_vlm_suite_benchmark_data.py` / `tools/prepare/bootstrap_vlm_suite_train_data.py` / `tools/audit/audit_vlm_suite_train_data.py` / `tools/prepare/prepare_vlm_suite_lane.py` / `tools/prepare/prepare_vlm_suite_stage_inputs.py` / `tools/run/materialize_vlm_suite_lane.py` / `tools/run/run_vlm_suite_external_eval_stage.py` / `tools/run/run_vlm_suite_external_eval_lane.py`：VLM suite 的 data+lane 前门，先把公开 `VisuLogic` benchmark data 与 `VisuLogic-Train` training data bootstrap 成 stable benchmark-owned `data_root`，再冻结 selected 第一波 stage 顺序与 staged dataset/eval 槽位；训练数据与评测数据均通过显式 data root 传入，不能把 jsonl / images 链回上游 `VisuLogic-Train` 或 `VisuLogic-Eval` repo；最后用 `VisuLogic-Eval` 真脚本运行或现成 `eval_output.jsonl` materialize 全部 stage payload 与 family result。
- `tools/run/start_vlm_suite_local_ray_head.py`：VLM suite 的本地 Ray head front door，当前把 `VisuLogic-Train/examples/visulogic/train.sh` 里的 head-node `ray start --head ... --dashboard-port 8265` 合同固定成 benchmark-owned canonical command。它不是自动安装 Ray，但能在 Ray 已存在时避免继续手搓启动命令。
- `tools/audit/audit_vlm_suite_lane.py` / `tools/audit/audit_vlm_suite_live_prereqs.py`：前者审计 lane manifest 是否仍符合 benchmark-owned stage order、当前哪些 stage 已可 materialize；后者把本机 VLM live blockers 收成稳定 JSON 报告。
- `continual_reasoning_gym/integration/agent_suite_live.py`：agent suite 的真实 live-lane prerequisite audit，负责把 train/eval shell script 里的 conda env、数据路径、模型/ckpt 路径与 env server 地址解析出来，并输出当前主机到底缺什么才能真跑第一条 live lane。
- `tools/metrics/materialize_agent_stage_payload.py` / `materialize_agent_family_result.py`：agent suite 的 artifact front doors，把 external eval/log 产物直接翻成 CRG stage payload 与 family result。
- `tools/prepare/prepare_agent_suite_lane.py` / `tools/run/materialize_agent_suite_lane.py`：repo-owned agent suite lane 前门，先冻结 lane manifest，再从 staged artifacts 一次性 materialize 全部阶段结果。
- `tools/run/run_agent_suite_external_eval_stage.py`：从 prepared lane manifest 启动单个 external `AgentGym-RL` eval script，把 stdout 捕获到 stage `generation.log`，再把上游 `AgentGym-RL/scripts/executer_logs` 同步回 canonical lane artifact root。
- `tools/audit/audit_agent_suite_lane.py` / `tools/run/run_agent_suite_external_eval_lane.py`：先做 frozen-order + clean-artifact preflight，再顺序跑完整第一波 agent lane，并在末尾可选自动 materialize family result。
- `tools/audit/audit_agent_suite_live_prereqs.py`：在真跑 live lane 前，统一审计第一波三组任务的 conda env、数据、模型/ckpt 和 env server reachability，把“为什么还没法真跑”压成明确 blocker 列表。

- 远端 GPU/NPU 都满载时，不要默认在本机弱卡上硬跑 suite live lane。当前推荐先用 `tools/audit/audit_vlm_suite_remote_handoff.py` 与 `tools/audit/audit_agent_suite_remote_handoff.py` 把 VLM / Agent 两条线都收成 ready-to-run handoff payload，等窗口释放后再切远端启动。
