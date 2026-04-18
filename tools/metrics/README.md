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
- `materialize_vlm_stage_payload.py`：把单个 `VisuLogic-Eval` 输出 jsonl 翻译成当前 VLM stage 的 `vlm_stage_end_v1` payload。
- `materialize_vlm_family_result.py`：把 VLM suite 多阶段 stage payload 合成为 family `benchmark_result.json` / `benchmark_summary.json`。

说明：
- `materialize_agent_stage_payload.py` 现在会经过 stage-specific extractor，把 `web_navigation / deep_search / scientific_tasks` 的 category breakdown 与 workflow signals 一起写回 payload。
- `materialize_vlm_family_result.py` 当前对应的上游 stage payload contract 是 `vlm_stage_end_v1`；第一波默认只要求 selected VLM domains（当前 concrete case: `quantitative_reasoning / spatial_reasoning / positional_reasoning`）的 stage payload 先能稳定合成 family 结果。
- `materialize_vlm_stage_payload.py` 直接读取 `VisuLogic-Eval` 的 `output_file.jsonl` 形状（每行至少有 `tag / answer / extracted_answer`），在 benchmark 侧重算 `eval_overall_accuracy`、per-domain `category_scores`，再把当前 stage 的分数翻进 family 统一 payload。
- 如果要按整条第一波 continual lane 一次性 materialize，不走这里的单阶段 CLI，而走：
  - `tools/prepare/prepare_agent_suite_lane.py`
  - `tools/run/materialize_agent_suite_lane.py`
