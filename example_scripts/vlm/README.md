# VLM example scripts

这里放 **人直接运行的 VLM shell 启动配方**。

当前 VERL baseline 三分法：

- `vanilla-multitask`：plain/no-method 多域混合训练，使用完整 VisuLogic train JSONL。
- `vanilla-singletask`：plain/no-method 单域训练，需要带 `tag/category/task` 的 tagged train JSONL。
- `vanilla-crl`：plain/no-method 顺序域训练，需要 tagged train JSONL；stage 间用 VERL `trainer.resume_mode=resume_path` 接上一阶段 checkpoint。

入口：

```bash
./example_scripts/vlm/run_visulogic_verl_vanilla_multitask_8gpu.sh --print-command
./example_scripts/vlm/run_visulogic_verl_vanilla_multitask_8gpu.sh --check-ready --prepare-data --smoke --foreground
./example_scripts/vlm/run_visulogic_verl_vanilla_multitask_8npu.sh --check-ready --prepare-data --smoke --foreground

# Tagged train JSONL ready 后再跑：
./example_scripts/vlm/run_visulogic_verl_vanilla_singletask_8npu.sh --check-ready --prepare-data --foreground
./example_scripts/vlm/run_visulogic_verl_vanilla_crl_8npu.sh --check-ready --prepare-data --foreground
```

Tagged data 说明：官方 `visulogic_train_qwen.jsonl` 当前只有 `id/question/answer/message`，没有 domain tag；因此 `vanilla-singletask` / `vanilla-crl` 入口需要 tagged train JSONL。当前可复现路径是：

```bash
python3 tools/prepare/draft_visulogic_train_tag_map.py \
  --solution-jsonl /path/to/VisuLogic-Train/visulogic_train_solution.jsonl \
  --train-jsonl /path/to/VisuLogic-Train/visulogic_train_qwen.jsonl \
  --out-jsonl /path/to/VisuLogic-Train/derived/visulogic_train_tag_map_heuristic_v1.jsonl

python3 tools/prepare/materialize_visulogic_tagged_train.py \
  --input-jsonl /path/to/VisuLogic-Train/visulogic_train_qwen.jsonl \
  --tag-map /path/to/VisuLogic-Train/derived/visulogic_train_tag_map_heuristic_v1.jsonl \
  --out-jsonl /path/to/VisuLogic-Train/derived/visulogic_train_qwen_tagged_heuristic_v1.jsonl
```

这个 tag map 来自 train-side `solution` 文本的 keyword heuristic，不使用 eval/staged labels，也不是官方 row-level label；报告结果时必须标注 `tag_source_kind=train_solution_keyword_heuristic_v1`。不要把 eval/staged `data.jsonl` 直接当训练集跑 full baseline，避免数据泄漏；只可用于本地 converter/runner smoke。

术语对应：`vanilla-multitask` 就是当前 VLM 的 MTRL / multi-task RL baseline；`vanilla-singletask` 是普通单域 RL reference；`vanilla-crl` 是顺序域 CRL baseline。

边界：

- 这里是 benchmark-owned reproducible shell entrypoint。
- VisuLogic → VERL parquet converter 在 `tools/prepare/prepare_visulogic_verl_dataset.py`。
- reward hook 在 `continual_reasoning_gym/integration/vlm_verl_reward.py`。
- 机器专属 SSH / docker / tmux deploy glue 不放这里，应放 workspace `工具/`。
