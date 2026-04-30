# tools/prepare

这里放 **benchmark-owned prepare CLIs**。

职责：
- 从协议 / Hydra config / manifests 角度准备 run roots
- 生成 canonical500 矩阵或 external-base-ability 运行计划
- 生成 agent suite 第一波 continual lane 的 benchmark-owned manifest
- 从官方 benchmark dataset root 准备 suite-owned staged `data.jsonl` 输入
- 从公开 benchmark dataset source bootstrap 本地 data root
- 从公开 training dataset source bootstrap 本地 training-data root，并把必需 jsonl/images 链回 external training repo
- 为 VERL VLM runner 准备 VisuLogic parquet，例如 `prepare_visulogic_verl_dataset.py`

不放：
- 真正执行训练 / eval 的 CLI
- workspace queue / monitor / results-board glue
