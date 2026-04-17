# tools/metrics

这里放 **指标、归一化、payload materialization** 对应的 repo-owned CLIs。

职责：
- 计算 benchmark 指标
- 归一化 existing results
- materialize external-base-ability payload / checkpoint-score artifacts

不放：
- 真正执行训练 / eval 的 CLI
- workspace-level report renderer
