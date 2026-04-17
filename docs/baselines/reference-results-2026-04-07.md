# 现有结果统一汇总（2026-04-07）

| 方法 | R_{i,i} | ACC | BWT | FWT | F_i^{base} | 来源 |
|---|---:|---:|---:|---:|---:|---|
| osft | 0.3369 | 0.5487 | -0.0053 | NA | NA | mllm-crl-osft |
| splitlora | 0.2000 | 0.3818 | -0.0958 | 0.1200 | NA | splitlora-crl |

- 这批结果来自既有 OSFT / SplitLoRA 运行产物的统一归一化，不是本轮新启动的 rerun。
- 目前还没有把基础能力 probe 评测并入这些旧结果，所以 `F_i^{base}` 暂时为 `NA`。
