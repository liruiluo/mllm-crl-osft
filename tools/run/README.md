# tools/run

这里放 **benchmark-owned run / followup CLIs**。

职责：
- 运行已准备好的 repo-owned train / followup / export 流程
- 包括：
  - 通用 `train_method_adapter.py`（给需要 benchmark-owned runtime context 的 adapter 训练入口用）
  - external followup runner
  - `materialize_agent_suite_lane.py`（从 prepared lane manifest 一次性 materialize agent suite 三阶段 payload 与 family result）
  - `run_agent_suite_external_eval_stage.py`（按 lane manifest 启动单个 external AgentGym-RL eval stage，并把 stdout/rollout 产物收回 canonical lane 根）
  - `run_agent_suite_external_eval_lane.py`（先依赖 lane preflight，再顺序跑完整第一波 AgentGym-RL external eval lane，并在末尾可选自动 materialize family result）

不放：
- workspace authoritative queue / deploy / tmux orchestration
- 机器专属 longrun glue
