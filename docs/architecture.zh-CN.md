# Continual Reasoning Gym 架构说明

## 1. 总体原则

Continual Reasoning Gym 以上游 `mllm-crl` 为基底，但不直接把 continual benchmark 逻辑堆进 `mllm_crl/`。原因有两点：

1. `mllm_crl` 作为上游基底，应保持可追踪、可继承
2. OSFT / SplitLoRA 已经在不同机器上长出了各自的 continual 代码，统一时更适合新增一层 benchmark 继承层，而不是回写上游

因此，这个仓库采用“**上游基底 + benchmark 继承层 + 历史迁移参考**”三层结构。

## 2. 三层结构

### 2.1 上游基底：`mllm_crl/`

这一层保留原始的 Reasoning Gym + RLVR 训练入口。当前仓库不在这一层直接增加 Continual Reasoning Gym 的专有逻辑。

这里还要分清两个相近但不等价的入口：

- **sibling `../mllm-crl`**
  - 当前工作区里的 canonical reference source
  - 用来核对 upstream example scripts、worker 路径和 protocol reference
- **repo 内 `./mllm_crl`**
  - 当前仓库的 substrate mirror / compatibility surface
  - 用来让 benchmark repo 自身保持可运行、可审计、可做 upstream guard

因此，这两层不是重复收纳，而是 **reference source** 与 **repo-local compatibility surface** 的分工。后续若要判断算法或 protocol 是否 benchmark-native，优先回 sibling `../mllm-crl`；若要保证本仓可运行与做 boundary audit，再看 repo 内 `./mllm_crl`。

### 2.2 benchmark 继承层：`continual_reasoning_gym/`

这一层负责统一：

- stage-incremental task stream 协议
- baseline 方法目录
- continual learning 指标
- 基础能力 probe set
- 结果矩阵与主文汇总

这里是 Continual Reasoning Gym 的主实现层。

当前这层的包内结构已经从“root 下平铺很多核心模块”继续收成几类稳定子层：

- `core/`
  - `methods.py`
  - `protocol.py`
  - `task_config.py`
  - `task_lifecycle.py`
- `data/`
  - `datasets.py`
  - `crl_datasets.py`
  - `reasoning_gym_runner.py`
- `integration/`
  - `runtime_context.py`
  - `runtime_paths.py`
  - `substrate_bridge.py`
  - `reward_bridge.py`
  - `upstream_guard.py`
  - `harmony_bootstrap.py`
- `orchestration/`
  - `prepare.py`
  - `launch.py`
  - `run_execution.py`
  - `train_entrypoint.py`
  - `osft_longrun_launcher.py`
- 以及：
  - `base_ability/`
  - `evaluation/`（通用 eval core；runtime context 与方法特有 eval hook 尽量不留在这里）
  - `external_backends/`
  - `_lazy_exports.py`（package facade 的共享 lazy-export helper，避免多个子包 `__init__.py` 重复样板）
  - `core/adapters/`（各方法子目录，如 `vanilla/`、`ewc/`、`fire/`、`redo/`、`muon/`、`osft/`、`prompt_replay/`、`splitlora/`；像 OSFT offline CL eval 这种方法私有评测桥也收在这里）
  - `core/mechanisms/`（下含 `regularization/`、`reset/`、`replay/`、`optim/`）

这里有一个容易误读但其实是**刻意保留**的两层 taxonomy：

#### A. `core/adapters/*`：方法的 runnable adapter 层

`core/adapters/*` 不只是“算法名目录”，它代表的是一个方法在 benchmark 里**真正能跑起来**的适配层。这里通常放：

- `train.py`
- `task_runner.py`
- `worker.py`
- 方法私有 config / checkpoint / patch / model glue

也就是说，这层回答的是：

- 这个方法在统一 benchmark 中如何接 prepare / launch / worker / eval？
- 这个方法自己的 runtime glue 放哪？

这里也顺带解释两个容易让人困惑的点：

1. 像 `osft` 这种方法，如果评测逻辑本身已经强依赖它自己的 checkpoint 形状、日志恢复、HF merged model 路径和 partial-run cache，那么它更像 **adapter-owned eval glue**，而不是所有方法共用的 `evaluation/` 通用核心。对这类特例，更合理的放法是留在 `core/adapters/<method>/` 下，而不是在 `evaluation/` 根再长一个看起来像通用模块、其实只服务单一方法的文件。
2. 像 `checkpoint_eval.py` 这种通用 eval core，如果必须碰到 Prompt Replay / SplitLoRA 之类的方法差异，也应优先通过 **`core/methods.py` 里的 method metadata** 或 **adapter-owned eval support** 来接，而不是继续把越来越多 method-specific helper 直接堆回 `evaluation/` 根层。
3. `install_runtime_context(...)`、`resolve_runtime_hooks(...)` 这类 runtime wiring 虽然会被 eval 和 train 共用，但它们不属于 eval contract 本身；更合理的归属是 `integration/runtime_context.py`，而不是继续挂在 `evaluation/checkpoint_eval.py` 里。
4. package facade 也是 code readability 的一部分：如果多个子包都只是在 `__init__.py` 里提供 lazy public API，公共 `importlib + __getattr__ + __dir__` 样板应统一收进 `_lazy_exports.py`，而不是让每个子包各自复制一遍近似模板。
5. `task_runner.py` 也不要默认一方法一份完整复制。对只在 preflight 校验、dataset 包装、task-switch hook 上有差异的轻量方法，更合理的形状是：共享 run 主流程留在 `BenchmarkReasoningGymRunner`，adapter 子类只覆写少量 hook；只有像 OSFT 这种真正有更厚 resume / trainer seam 的方法，才值得保留更重的专用 runner。
6. `train.py` 也不应默认每个轻量 adapter 都保留一份完整的 Hydra 壳。对共享同一条 benchmark-owned train 主流程的方法，更合理的形状是：把公共 `@hydra.main(...) + run_reasoning_gym_ppo(...)` 样板收进 `orchestration/train_entrypoint.py::build_reasoning_gym_ppo_main(...)`，让 adapter 只声明 runner class 和少量 runtime pre-hook；只有像 OSFT 这种训练入口本身就绑定上游 trainer seam 的重方法，才继续保留更厚的专用 `train.py`。

#### B. `core/mechanisms/*`：可复用机制核

这一层保留可跨 method adapter、worker、tests、prepare 复用的机制实现，例如：

- `regularization/ewc.py`
- `reset/fire.py`
- `reset/redo.py`
- `replay/prompt_replay.py`
- `optim/muon.py`

这层回答的是：

- 算法机制本身是什么？
- 可以被哪些路径共享？
- benchmark 做 reference audit / worker seam test 时，应该锚到哪一份机制核？

#### C. 为什么不是只留一层

因为 CRG 同时需要：

1. **方法级 end-to-end runnable path**
2. **机制级 reusable implementation**

如果所有东西都塞进 `core/adapters/*`，算法核会和 runtime glue 混在一起；  
如果只保留 `regularization/reset/replay/optim`，又无法表达完整的 benchmark method adapter。

因此当前更准确的理解是：

- `core/adapters/*` = **方法适配层**
- `core/mechanisms/*` = **机制核层**

两层并存不是重复分类，而是分别服务于 runnable path 和 reusable kernel。

这也解释了为什么：

- EWC / FIRE / ReDo / Prompt Replay / Muon 会同时在 `core/adapters/*` 和机制层出现
- OSFT / SplitLoRA 因为方法私有 runtime 面更厚，更多实现会自然留在 `core/adapters/*`

这一层还负责 benchmark-owned 的 eval contract 收口；当前明确新增一条规则：checkpoint-based continual eval 中，每个 task 的 pre-CL `baseline` 视为**共享的初始模型工件**。如果多个方法共享同一初始模型且 task/eval contract 不变，就应复用同一份 baseline cache/result，而不是按方法重复重跑。

这一层的稳定公共 canonical 配方现已进一步收进 `conf/common/`，包括 data / model / actor / rollout / ref / algorithm / trainer / fsdp 这些跨方法共享默认值；`core/protocol.py` 保留协议与 reference metadata，而不再单独背整批公共训练默认值。

### 2.3 历史迁移参考

必要时可以冻结历史实现快照或辅助 worktree 作为迁移参考，但这些路径不应被当作 repo 自身的稳定结构 contract。

这类迁移参考的作用不是直接拿来当最终主线，而是：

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

如果从代码布局角度看，方法组织还要再加一条 placement rule：

- **方法级训练入口、task runner、worker、runtime glue** 放进 `core/adapters/*`
- **方法背后的可复用正则化 / reset / replay / optimizer 机制核** 放进 `core/mechanisms/regularization/`、`core/mechanisms/reset/`、`core/mechanisms/replay/`、`core/mechanisms/optim/`

这样做的目的不是“让目录更多”，而是让：

- repo core prepare / launch / eval 能对接方法适配层
- 算法 reference audit、runtime seam test、worker task-switch test 能锚到机制核层

这也是当前 package taxonomy 的主要分层逻辑。

## 3.1 repo-core vs workspace-ops

当前代码层还明确区分了：

- **repo-core tools**：`code/continual-reasoning-gym/tools/`
  - prepare / run / eval / metrics / audit
  - `tools/run/train_method_adapter.py` 作为需要 benchmark-owned runtime context 的通用 adapter 训练前门
- **workspace ops**：`/home/leadtek/Downloads/projects/crl-benchmark-workspace/工具/canonical500/`
  - results-board
  - sidecar / external-followup refresh
  - authoritative queue
  - live monitor
  - deploy glue

这条边界是当前 code 收纳里必须保住的约束：  
repo 内只留 benchmark core 的可复现协议与工具前门，workspace 活运维 glue 留在工作区工具层，不再回流进 repo。

## 4. 指标组织

Continual Reasoning Gym 主文默认使用：

- $R_{i,i}$
- $\mathrm{ACC}$
- $\mathrm{BWT}$
- $F_i^{\mathrm{base}}$
- 训练成本

这里不单列一个额外的任务流内 Forgetting 公式，而是直接用负的 $\mathrm{BWT}$ 解释旧任务退化。

Checkpoint-based continual eval 的默认 closure bar 已收成：

- `eval_mode=closure`
- 只评 **task-aligned diagonal + final row**
- 默认 **不带 baseline**

因此当前 benchmark-owned 默认 closure 直接给出：

- $R_{i,i}$
- $\mathrm{ACC}$
- $\mathrm{BWT}$

当前不再把 $\mathrm{FWT}$ 作为 closure 必需项。原因不是否认 forward transfer，
而是这条 CRL 主线目前还没有稳定的 **non-CRL 单任务 reference suite**；
在没有该参考前，把 `FWT` 绑进默认 closure 只会把 official-result 收口路径
错误地推回多天的 full-matrix eval。

基础能力遗忘使用固定 probe battery：

- HellaSwag
- TruthfulQA
- MMLU
- IFEval
- WinoGrande
- HumanEval

当前代码侧已把这组六项进一步收成 benchmark-owned contract：

- 默认配置：`conf/base_ability/external_rls_razor.yaml`
- prepare 后 eval manifest 会显式携带 `probe_set=rls_razor`
- 每个 run 会自动生成 `eval/external_base_ability.template.json`
- 若外部 runner 产出真实 probe 分数，可写入
  `eval/external_base_ability.json`，随后由 unified checkpoint eval 合并进
  raw payload，再统一归一化到 `benchmark_result.json` / `benchmark_summary.json`


## suite 元数据冻结

当 benchmark family 已经明确包含 `llm / vlm / agent` 三条 suite，但只有一条 suite 已真正在 CRG 主线 continualized 时，suite-level metadata 不应继续只停留在项目侧文档。当前代码侧已新增 `continual_reasoning_gym/core/suites.py` 作为 family-owned suite metadata 冻结层，用来表达：

- `suite_id` / `implementation_state`
- `external_code_root` / `external_code_root_kind`
- `bridge_module`
- `eval_reference_root`（例如 `VisuLogic-Eval`）
- suite task groups 与首批 continual wave 的 selected/deferred 边界

当前 agent suite 已在这层明确冻结第一波 task groups：`web_navigation / deep_search / scientific_tasks`，并把 `digital_games / embodied_tasks` 保留为 external-root 已支持但 deferred 的 group。

在这层 suite metadata 冻结之后，agent suite 的 benchmark-owned bridge 还应继续把三件事固定到代码侧：`stage_stream`、`stage_end_eval_payload`、`family_result_payload`。当前这三层 contract 已开始落在 `continual_reasoning_gym/integration/agent_suite_bridge.py`，并由对应 tests 锁住 payload 形状与结果翻译路径。
此外，这层 bridge 已开始显式对接外部 `AgentGym-RL` rollout 日志形状：当前 concrete 输入面是 `executer_logs/step*/rank.json`（内部记录 `item_id / conversations / reward`），bridge 侧负责把它读成 benchmark-owned summary，再送入 stage-end payload。
在这条 artifact bridge 之上，当前还补了一层 **task-specific extractor**：`continual_reasoning_gym/integration/agent_suite_extractors.py` 不再把三组任务都压成同一套无名字的通用信号，而是分别冻结 `webarena_stage_metrics_v1 / searchqa_stage_metrics_v1 / sciworld_stage_metrics_v1`，把 category breakdown 与 `mean_*_turns` 这类 workflow signal 以 stage-aware 的方式写回 payload。
再往上一层，`continual_reasoning_gym/integration/agent_suite_lane.py` 已开始承担 canonical lane glue：它不直接改写 external root，而是冻结 sibling `AgentGym-RL` 的 train/eval 脚本位置、artifact 期望目录、stage payload 落点和 family result 落点，让 agent suite 的第一波 continual lane 至少先有 benchmark-owned manifest，而不是继续靠口头约定。当前这层也不再只停在 manifest + materialize，还补出了 whole-lane preflight 与顺序执行入口，用来检查 frozen stage order、script/workdir 是否存在、artifact slot 是否干净，再决定能否整条 lane 一口气往前跑。
在 front-door 层，对应的 repo-owned CLI 现在放在 `tools/metrics/materialize_agent_stage_payload.py` 与 `tools/metrics/materialize_agent_family_result.py`，这样 stage payload / family result materialization 不再需要临时 Python 片段。
继续往前一层，当前 repo 还补了 `tools/run/run_agent_suite_external_eval_stage.py`：它严格按 lane manifest 启动单个 external eval script、把 stdout 捕获成 `generation.log`，再把上游 `AgentGym-RL/scripts/executer_logs` 同步回 benchmark-owned artifact root。这样 agent suite 的第一波 continual lane 已不只是“会读 staged artifacts”，而是开始具备 benchmark-owned 的 external eval stage front door。
再往 live-lane 真环境层推进时，repo 侧也不该只留一句“资源没配”。当前又补了一层 `continual_reasoning_gym/integration/agent_suite_live.py` + `tools/audit/audit_agent_suite_live_prereqs.py`，专门把 selected 三组任务的 train/eval shell script 解析成 benchmark-owned prerequisite report：显式检查 conda env、数据路径、训练模型路径、eval ckpt/huggingface 路径、以及 `env_addr` 在本机是否可达。这样 Agent suite 剩余的 live blocker 可以被稳定写成 blocker 列表，而不是每次重新人工读 shell 脚本。
如果要把整个第一波 agent suite lane 跑成一条规范路径，则继续使用：

- `tools/prepare/prepare_agent_suite_lane.py`：先写出 lane manifest
- `tools/audit/audit_agent_suite_live_prereqs.py`：先确认主机是否真的具备 live lane 依赖
- `tools/audit/audit_agent_suite_lane.py`：先做 frozen-order + clean-artifact preflight
- `tools/run/run_agent_suite_external_eval_stage.py`：运行单个 external eval stage 并回收产物
- `tools/run/run_agent_suite_external_eval_lane.py`：整条 lane 顺序跑三阶段 external eval，并在末尾可选自动 materialize
- `tools/run/materialize_agent_suite_lane.py`：若已经有 staged artifacts，再从 stage artifacts 一次性 materialize 三阶段 payload 与 family result

VLM suite 也不应继续停在“只有 external training root + 方案文档”的状态。当前代码侧已经把 first-wave selected domains 冻结到 `core/suites.py`：`quantitative_reasoning / spatial_reasoning / positional_reasoning` 为 selected，`attribute_reasoning / stylistic_reasoning / other` 为 deferred。对应 bridge contract 已落在 `continual_reasoning_gym/integration/vlm_suite_bridge.py`，当前负责：

- 把 selected VLM domains 固定成 benchmark-owned `stage_stream`
- 把单阶段 `category_scores + seen_task_scores` 翻成统一 `vlm_stage_end_v1` payload
- 把多阶段 stage payload 合成 family `benchmark_result.json / benchmark_summary.json`
- 把 `VisuLogic-Eval` 的 `output_file.jsonl` 形状（`tag / answer / extracted_answer`）稳定翻译成 benchmark-owned per-stage correctness summary，而不是继续依赖人工抄 stdout

当前这条线也不再只停在单文件 materializer。`continual_reasoning_gym/integration/vlm_suite_lane.py` 已把 selected 第一波三阶段的 canonical lane contract 固定下来：为每个 stage 冻结 `eval_output.jsonl` 落点、stage payload 路径和 family result 路径，并提供 lane-level validate / materialize glue。对应 repo-owned front doors 是：

再往前一层，VLM 现在也不再是纯被动文件消费者：lane contract 已把 staged `data.jsonl` / `images/` / `generation.log` / `eval_output.jsonl` 作为 benchmark-owned 槽位固定下来，并新增 single-stage / whole-lane external eval front doors，可直接调用 `VisuLogic-Eval/evaluation/eval_model.py` 把输出写回 canonical lane root；与此同时，`vlm_suite_data.py` + `bootstrap_vlm_suite_benchmark_data.py` 已把公开 `VisuLogic` 的 benchmark data source 收成 benchmark-owned 本地 `data_root`，`prepare_vlm_suite_stage_inputs.py` 再从这个 `data_root` 生成 selected 三阶段的 staged 输入，而不是继续手工下载、手工解压、手工拆 jsonl。进一步地，`vlm_suite_train_data.py` + `bootstrap_vlm_suite_train_data.py` 已把公开 `VisuLogic-Train` 的 `qwen/internvl` 训练 jsonl 与 `images.zip` 收成 benchmark-owned 本地 training-data root，并把 `jsonl + images/` symlink 回 `VisuLogic-Train/examples/visulogic/`；`vlm_suite_live.py` 还把 `train.sh` 的 head-node Ray 启动合同固定成 repo-owned canonical command。因而当前 VLM live blocker 已经进一步收窄为：Ray 本身是否已安装并可达，而不再是训练数据或启动命令仍停在 README 里。

- `tools/prepare/prepare_vlm_suite_lane.py`
- `tools/audit/audit_vlm_suite_lane.py`
- `tools/metrics/materialize_vlm_stage_payload.py`
- `tools/run/materialize_vlm_suite_lane.py`
- `tools/run/run_vlm_suite_external_eval_stage.py`
- `tools/run/run_vlm_suite_external_eval_lane.py`

再往 live prerequisite 层推进时，VLM 也不应只留一句“后面再看 VisuLogic”。当前 `continual_reasoning_gym/integration/vlm_suite_live.py` + `tools/audit/audit_vlm_suite_live_prereqs.py` 已专门把本地 `VisuLogic-Train` 的训练脚本、launch wrapper、训练 jsonl、Ray 地址、reward URL，以及 sibling `VisuLogic-Eval` **eval code root** 是否存在，写成 benchmark-owned blocker report。这样 VLM suite 下一步如果卡住，也能先明确是 bridge 还没补，还是 live prerequisites 还没齐。


## Multi-suite remote handoff layer

当 VLM / Agent 的 benchmark-owned bridge、lane、materializer 已基本齐备，但远端 8GPU / 8NPU / 4NPU 仍被主线 benchmark 占满时，下一层 closure bar 不是继续在弱本机上硬跑 live lane，而是把 suite runbook 收成可执行的 remote handoff payload。当前对应前门为：

- `tools/audit/audit_vlm_suite_remote_handoff.py`
- `tools/audit/audit_agent_suite_remote_handoff.py`

它们会冻结 local sync roots、candidate/target host、canonical remote commands、以及 ready-to-run blocker 列表，让 suite 真正处于“等资源窗口释放就能接管”的状态。
