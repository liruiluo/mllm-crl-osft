# Eval payload fixtures

这里放 **tests 的最小固定样例**，不是 live 实验结果，也不是 workspace 运行产物。

保留原则：

- 只保留当前测试真正依赖的最小 JSON 字段
- scrub 掉历史机器路径、run root、mnt/workspace 绝对路径
- 文件名强调它是 `fixture` / `payload`，不要伪装成正式 benchmark result

真实实验输出统一留在 workspace 根下的 `运行产物/`。

当前这份 `continual_learning_metrics_fixture.json` 是 **通用 CL 指标夹具**，用于锁 `continual_learning_metrics(...)` 这类方法无关的指标契约；它不应再编码某个具体方法名。
