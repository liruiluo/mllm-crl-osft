# docs

这里放 **repo core 的长期说明文档**，不是当前 workspace 的排期、结果板、live 监控说明，也不是 `tools/` / `example_scripts/` 的命令手册堆放区。

## 当前建议边界

- `architecture.zh-CN.md`
  - benchmark core 的代码结构与边界
- `baselines/`
  - baseline 协议、来源、audit、正确性与指标口径
- `run-root-contract.md`
  - run root / manifests / metrics 的 repo-owned 契约说明
- `README.md`
  - 只说明 docs 自身边界，不替代 repo 根 README、`tools/README.md` 或 `example_scripts/README.md`

## 不该继续塞进这里的东西

- 当前 8GPU / 8NPU / 4NPU 的运行排期
- results-board / live-monitor / sidecar refresh 这类 workspace 运维说明
- host 级 watcher / deploy glue

这些现在应去：
- `../../工具/canonical500/`
- `../../运行产物/`
- `../../运行产物/实验产物/continual-reasoning-gym/`
- `../../持续RLVRBenchmark项目/项目推进/`
