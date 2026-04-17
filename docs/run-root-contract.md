# run root contract

Continual Reasoning Gym 的正式运行产物默认写到 workspace 根下，而不是 repo 顶层：

- `/home/leadtek/Downloads/projects/crl-benchmark-workspace/运行产物/实验产物/continual-reasoning-gym/runs/<method>/<experiment_name>/`

统一目录：

- `checkpoints/`
- `eval/`
- `hydra/`
- `logs/`
- `manifests/`
- `metrics/`

统一前门：

```bash
python tools/prepare_crg_experiment.py \
  experiment_name=smoke_splitlora \
  task_config=/abs/path/to/task.yaml \
  model_path=Qwen/Qwen3-4B \
  method=splitlora
```

随后执行：

```bash
python tools/run_prepared_experiment.py \
  run_root=/home/leadtek/Downloads/projects/crl-benchmark-workspace/运行产物/实验产物/continual-reasoning-gym/runs/splitlora/smoke_splitlora
```

prepare 后会写：

- `manifests/launch.json`
- `manifests/command.sh`
- `manifests/eval.json`（若该方法接好统一评测）
- `manifests/eval-command.sh`

执行后会补：

- `manifests/run-status.json`
- `logs/run.log`

评测完成后会补：

- `manifests/eval-status.json`
- `eval/<method>_raw_cl_eval.json`
- `metrics/benchmark_result.json`
- `metrics/benchmark_summary.json`

如果要统一看当前 run 列表，可执行：

```bash
python tools/summarize_crg_runs.py --format markdown
```

补充边界：

- 真实 run roots / checkpoint / eval 结果放 workspace `运行产物/实验产物/`
- workspace 级 results-board / live-monitor / queue tracker 放 `运行产物/`
- repo 内只保留代码、长期 docs、以及必要的轻量 test fixtures
