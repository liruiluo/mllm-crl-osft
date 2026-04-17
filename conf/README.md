# conf

这里放 **benchmark-owned Hydra config**。

## 应该放这里的

- `prepare_experiment.yaml`
- `run_prepared_experiment.yaml`
- `common/*/*.yaml`
- `method/*.yaml`
- `task_config/*.yaml`
- `base_ability/*.yaml`

也就是：
- benchmark 公共配方默认值
- 方法级可配置项
- task family / task stream 配置
- base-ability probe set 配置

## 不该放这里的

- `launch.json` / `eval.json` 这类冻结执行产物
- 某台机器的本地 shell 历史 / one-off 命令
- workspace ops 的 active queue / target map
- results-board / live-monitor / sidecar refresh 配置
- 一次性 debug patch 的临时配置副本

## 边界

- `continual_reasoning_gym/`
  - importable benchmark core
- `conf/`
  - Hydra 配置输入层
- `/home/leadtek/Downloads/projects/crl-benchmark-workspace/运行产物/实验产物/continual-reasoning-gym/`
  - prepare / train / eval 后生成的真实输出层
- `工具/canonical500/`
  - workspace-specific ops / queue / monitor glue

当前建议边界：

- `conf/common/`：稳定公共 canonical 配方
- `conf/method/`：方法增量
- `tools/prepare/*.py`：机器/运行时动态值组装

- `tools/prepare/prepare_canonical500_matrix.py` 应直接复用这里的 `method/*.yaml` 与 `base_ability/*.yaml`，不要再在工具脚本里复制第二份默认值
