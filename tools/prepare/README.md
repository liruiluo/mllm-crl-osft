# tools/prepare

这里放 **benchmark-owned prepare CLIs**。

职责：
- 从协议 / Hydra config / manifests 角度准备 run roots
- 生成 canonical500 矩阵或 external-base-ability 运行计划
- 生成 agent suite 第一波 continual lane 的 benchmark-owned manifest
- 从官方 benchmark dataset root 准备 suite-owned staged `data.jsonl` 输入
- 从公开 benchmark dataset source bootstrap 本地 data root
- 从公开 training dataset source bootstrap 本地 training-data root；不要把 jsonl/images 写回或 symlink 回 `VisuLogic-Train` 这类上游 vendor repo
- 为 VERL VLM runner 准备 VisuLogic parquet，例如 `prepare_visulogic_verl_dataset.py`
- 为 VLM `vanilla-crl` / `vanilla-singletask` 生成非泄漏 tagged train JSONL：先用 `draft_visulogic_train_tag_map.py` 从 train-side solution JSONL 生成 heuristic tag map，再用 `materialize_visulogic_tagged_train.py` 物化 tagged train JSONL；没有完整 train-side tag map 时默认拒绝写 full baseline 输入

不放：
- 真正执行训练 / eval 的 CLI
- workspace queue / monitor / results-board glue
