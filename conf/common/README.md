# conf/common

这里放 **稳定、benchmark-owned、跨方法公共** 的 Hydra 配方层。

## 当前职责

- `data/`：公共 data defaults
- `model/`：公共模型 defaults
- `actor/`：公共 actor defaults
- `rollout/`：公共 rollout defaults
- `ref/`：公共 ref defaults
- `algorithm/`：公共算法 defaults
- `trainer/`：公共 trainer defaults
- `fsdp/`：公共 FSDP defaults

这些配置应回答：

> canonical500 这类 benchmark 公共训练/评测配方到底是什么？

## 不该放这里的

- 某次 run 的输出目录
- 某台机器的临时资源分配
- 一次性 shell/debug patch
- workspace queue / monitor / live tracker glue

## 边界

- `conf/common/`
  - 稳定公共配方
- `conf/method/`
  - 方法增量
- `conf/task_config/`
  - task family / task stream
- `tools/prepare/*.py`
  - 组装运行时动态值
- `example_scripts/*.sh`
  - 薄 shell 前门
