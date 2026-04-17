# tools/eval

这里放 **benchmark-owned eval CLIs**。

职责：
- 对 checkpoint / OSFT / sidecar 结果做 repo 内评测或评测前刷新

不放：
- workspace results-board / host live monitor
- 指标归一化和 payload materialization（那些归 `tools/metrics/`）
