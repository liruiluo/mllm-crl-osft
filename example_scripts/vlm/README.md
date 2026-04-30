# VLM example scripts

这里放 **人直接运行的 VLM shell 启动配方**。

当前入口：

```bash
./example_scripts/vlm/run_visulogic_verl_vanilla_multitask_8gpu.sh --print-command
./example_scripts/vlm/run_visulogic_verl_vanilla_multitask_8gpu.sh --check-ready --prepare-data --smoke --foreground
./example_scripts/vlm/run_visulogic_verl_vanilla_multitask_8npu.sh --check-ready --prepare-data --smoke --foreground
```

边界：
- 这里是 benchmark-owned reproducible shell entrypoint。
- VisuLogic → VERL parquet converter 在 `tools/prepare/prepare_visulogic_verl_dataset.py`。
- reward hook 在 `continual_reasoning_gym/integration/vlm_verl_reward.py`。
- 机器专属 SSH / docker / tmux deploy glue 不放这里，应放 workspace `工具/`。
