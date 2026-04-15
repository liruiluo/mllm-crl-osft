# results/runs

这里放 Continual Reasoning Gym 的统一实验入口产物。

约定目录：

- `results/runs/<method>/<experiment_name>/checkpoints/`
- `results/runs/<method>/<experiment_name>/eval/`
- `results/runs/<method>/<experiment_name>/hydra/`
- `results/runs/<method>/<experiment_name>/logs/`
- `results/runs/<method>/<experiment_name>/manifests/`
- `results/runs/<method>/<experiment_name>/metrics/`

使用方式：

```bash
python scripts/prepare_crg_experiment.py   --method splitlora   --experiment-name smoke_splitlora   --task-config /abs/path/to/task.yaml   --model-path Qwen/Qwen3-4B   --extra-override data.train_batch_size=8
```

脚本会生成：

- `manifests/launch.json`
- `manifests/command.sh`
- `manifests/eval.json`（若该方法已接好统一评测）
- `manifests/eval-command.sh`

然后可执行：

```bash
python scripts/run_prepared_experiment.py \
  --run-root results/runs/splitlora/smoke_splitlora
```

执行后会补：

- `manifests/run-status.json`
- `logs/run.log`

如果只跑统一评测：

```bash
python scripts/run_prepared_experiment.py \
  --run-root results/runs/splitlora/smoke_splitlora \
  --stage eval
```

如果要一次跑完整闭环：

```bash
python scripts/run_prepared_experiment.py \
  --run-root results/runs/splitlora/smoke_splitlora \
  --stage all
```

评测完成后会额外补：

- `manifests/eval-status.json`
- `eval/<method>_raw_cl_eval.json`
- `metrics/benchmark_result.json`
- `metrics/benchmark_summary.json`

要统一看当前 run 列表，可执行：

```bash
python scripts/summarize_crg_runs.py --format markdown
```

如果某个方法当前仍需从 snapshot worktree 启动，manifest 里的 `source` 会写成 `snapshot`，并把 `repo_root` 指向对应 worktree。

当前统一评测已经接通的方法：

- `osft`
- `splitlora`
- `ewc`
- `redo`
- `fire`
- `muon`
- `prompt_replay`

其中：

- `osft` 走本地 `offline-HF` 评测适配
- `splitlora` 和其余 checkpoint 型 baseline 统一走
  `scripts/evaluate_checkpoint_cl.py`
- `osft` 的训练启动也已经切到主仓 launcher：
  `scripts/train_osft_method.py`
  ，由主仓负责补 runtime 路径和启动参数，再进入 snapshot runtime
- `splitlora` 的训练启动也已经切到主仓 launcher：
  `scripts/train_splitlora_method.py`
  ，由主仓负责补 runtime 路径和启动参数，再进入 snapshot runtime

额外约定：

- `splitlora` 的统一评测 manifest 默认带
  `--rollout-gpu-memory-utilization 0.35`
  ，这是为了避免已知的 eval 阶段 vLLM/KV cache 唤醒 OOM。
