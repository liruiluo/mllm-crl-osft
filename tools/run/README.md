# tools/run

这里放 **benchmark-owned run / followup CLIs**。

职责：
- 运行已准备好的 repo-owned train / followup / export 流程
- 包括：
  - 通用 `train_method_adapter.py`（给需要 benchmark-owned runtime context 的 adapter 训练入口用）
  - external followup runner

不放：
- workspace authoritative queue / deploy / tmux orchestration
- 机器专属 longrun glue
