# CRG repo tools

这个目录只放 **benchmark core** 需要的 repo 级 Python 工具前门。

## 当前结构

### 根目录：少量主前门
- `bootstrap_repo.py`
- `prepare_crg_experiment.py`
- `run_prepared_experiment.py`
- `summarize_crg_runs.py`
- `run_repo_unittest_suite.py`

### `prepare/`
- `prepare_canonical500_matrix.py`
- `prepare_external_base_ability_run.py`
- `prepare_lm_eval_harness_external_eval.py`
- `prepare_agent_suite_lane.py`
- `bootstrap_vlm_suite_benchmark_data.py`
- `bootstrap_vlm_suite_train_data.py`
- `prepare_vlm_suite_lane.py`
- `prepare_vlm_suite_stage_inputs.py`

### `run/`
- `run_external_base_ability_followup.py`
- `run_external_checkpoint_exports.py`
- `run_lm_eval_harness_external_eval.py`
- `train_method_adapter.py`
- `materialize_agent_suite_lane.py`
- `materialize_vlm_suite_lane.py`
- `run_agent_suite_external_eval_stage.py`
- `run_agent_suite_external_eval_lane.py`

### `eval/`
- `evaluate_checkpoint_cl.py`
- `evaluate_osft_offline.py`（thin CLI，调用 `core/adapters/osft/offline_cl_eval.py`）
- `refresh_external_base_ability_sidecars.py`

### `metrics/`
- `compute_crg_metrics.py`
- `compute_base_ability_metrics.py`
- `normalize_existing_results.py`
- `normalize_external_base_ability.py`
- `build_external_base_ability_payload.py`
- `materialize_lm_eval_harness_external_base_ability.py`
- `materialize_agent_stage_payload.py`
- `materialize_agent_family_result.py`
- `materialize_vlm_family_result.py`
- `materialize_vlm_stage_payload.py`

### `audit/`
- `audit_canonical500_matrix.py`
- `audit_canonical500_live_curves.py`
- `audit_live_task_curves.py`
- `audit_training_progress.py`
- `audit_mllm_crl_upstream_sync.py`
- `audit_agent_suite_lane.py`
- `audit_agent_suite_live_prereqs.py`
- `audit_agent_suite_remote_handoff.py`
- `audit_vlm_suite_benchmark_data.py`
- `audit_vlm_suite_train_data.py`
- `audit_vlm_suite_live_prereqs.py`
- `audit_vlm_suite_remote_handoff.py`
- `audit_vlm_suite_lane.py`

## 不该继续放这里的

下面这些属于 **workspace ops**，已经迁到：

- `/home/leadtek/Downloads/projects/crl-benchmark-workspace/工具/canonical500/`

具体包括：
- active target maps
- sidecar / external-followup / results-board refresh
- method-overall renderer
- authoritative queue registry
- local queue runner
- 8GPU OSFT longrun deploy / launcher glue

## 判断规则

如果一个工具回答的是下面这些问题，它大概率属于 repo core：
- benchmark 协议怎么准备？
- run_root 怎么执行？
- eval 怎么跑？
- 指标怎么算？
- 结果怎么归一化？
- 算法 / 协议 / substrate 边界是否正确？

如果一个工具回答的是下面这些问题，它大概率不该留在这里：
- 当前 8GPU / 8NPU / 4NPU 哪条 lane 在跑？
- results board / method overall 怎么刷新？
- 当前工作区 authoritative queue 怎么排？
- 某台远端机器上的 deploy / watcher / local glue 怎么接？

## grouped CLI 的 bootstrap 规则

- `tools/bootstrap_repo.py` 仍是 bootstrap 真值源。
- grouped `tools/<group>/*.py` 在直接路径执行且遇到外部冲突 `tools` package 时，不再各自手写一整段 `importlib.util.spec_from_file_location(...)` 样板。
- 现在统一通过 repo 根的 `crg_repo_bootstrap_loader.py` 回到 `tools/bootstrap_repo.py`，这样保留冲突安全，同时把 wrapper 代码收薄。
- root-level Hydra 前门也不要再各写一份 `--help` / Hydra import / `@hydra.main(...)` 壳；像 `prepare_crg_experiment.py` 与 `run_prepared_experiment.py` 这种脚本，应统一复用 `tools/bootstrap_repo.py` 里的 `run_hydra_entrypoint(...)`。
- adapter-owned `train.py` 也应尽量保持很薄：轻量方法共享 `build_reasoning_gym_ppo_main(...)`，`tools/run/train_method_adapter.py` 负责 method metadata + runtime-context 安装，而不是每个 adapter 再复制一份 Hydra 训练壳。

## 与其他目录的边界

- `continual_reasoning_gym/`
  - importable core implementation
- `tools/`
  - repo 内部 Python CLI / tool front doors
- `example_scripts/`
  - 人直接运行的 shell 启动配方

- `prepare/prepare_vlm_suite_stage_inputs.py`：从官方 `VisuLogic` benchmark data root 的 `data.jsonl + images/` 生成 selected VLM first-wave 三阶段的 benchmark-owned staged `data.jsonl` 输入，并在各 stage artifact root 下挂稳定的 `images/` 入口。
- `prepare/bootstrap_vlm_suite_benchmark_data.py` / `audit/audit_vlm_suite_benchmark_data.py`：把公开 `VisuLogic` benchmark data source 下载/解压成 stable 本地 data root，并审计 `data.jsonl + images/` 是否已经齐全，避免 staged VLM lane 继续依赖手工下载。
- `prepare/bootstrap_vlm_suite_train_data.py` / `audit/audit_vlm_suite_train_data.py`：把公开 `VisuLogic-Train` 的 `qwen/internvl` 训练 jsonl 和 `images.zip` 下载/解压成 stable 本地 training-data root，并把 `jsonl + images/` symlink 回 `VisuLogic-Train/examples/visulogic/`，让 VLM live prerequisite 不再卡在训练数据缺失。
- `run/start_vlm_suite_local_ray_head.py`：把 `VisuLogic-Train/examples/visulogic/train.sh` 的本地 Ray head 启动合同固定成 repo-owned front door；在 Ray 已安装时可直接启动，在 Ray 未安装时至少能提供准确的 canonical command，而不是继续靠 README 复制粘贴。
- `run/run_vlm_suite_external_eval_stage.py` / `run/run_vlm_suite_external_eval_lane.py`：用 prepared VLM lane manifest 调 `VisuLogic-Eval` 的真 eval 脚本，把 staged `data.jsonl` 跑成 canonical `generation.log` + `eval_output.jsonl`，再可选 materialize family result。

- `audit/audit_vlm_suite_remote_handoff.py` / `audit/audit_agent_suite_remote_handoff.py`：把当前本地 suite roots、benchmark-owned data roots、lane front doors 与 ready-to-run blocker 清单收成可执行的远端 handoff payload，而不是只留在 runbook prose 里。
