# tools/metrics

这里放 **指标、归一化、payload materialization** 对应的 repo-owned CLIs。

职责：
- 计算 benchmark 指标
- 归一化 existing results
- materialize external-base-ability payload / checkpoint-score artifacts

不放：
- 真正执行训练 / eval 的 CLI
- workspace-level report renderer

- `materialize_agent_stage_payload.py`：把 `AgentGym-RL` 的 eval stdout + `executer_logs` rollout 产物翻译成单阶段 stage payload。
- `materialize_agent_family_result.py`：把多阶段 agent stage payload 合成为 family `benchmark_result.json` / `benchmark_summary.json`。

说明：
- `materialize_agent_stage_payload.py` 现在会经过 stage-specific extractor，把 `web_navigation / deep_search / scientific_tasks` 的 category breakdown 与 workflow signals 一起写回 payload。
- 如果要按整条第一波 continual lane 一次性 materialize，不走这里的单阶段 CLI，而走：
  - `tools/prepare/prepare_agent_suite_lane.py`
  - `tools/run/materialize_agent_suite_lane.py`
