# reasoning_gym example scripts

这个目录只放 **人直接运行的 shell 启动配方**。

设计目标：
- 尽量像上游 `mllm-crl/example_scripts/reasoning_gym/*.sh` 一样薄
- 通过少量固定参数选择不同方法
- 真正的 benchmark 核心逻辑仍在 `continual_reasoning_gym/`
- 真正的 Python CLI 前门仍在 `tools/`

当前这些脚本默认只是为某个方法准备 canonical500 run roots：

```bash
./example_scripts/reasoning_gym/canonical500_prompt_replay.sh   --output-root /abs/path/to/运行产物/实验产物/continual-reasoning-gym   --label canonical500_20260416_8gpu   --gpu-count 8   --cpu-count 128
```

准备完以后，再用：

```bash
python3 tools/run_prepared_experiment.py   run_root=/abs/path/to/运行产物/实验产物/continual-reasoning-gym/prompt_replay/prompt_replay_<label>   stage=train
```

常用可透传参数：
- `--output-root`
- `--label`
- `--gpu-count`
- `--cpu-count`
- `--runtime-profile`
- `--base-ability-enabled`
- `--disable-wandb`
