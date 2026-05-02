# Canonical protocol ledger

## Scope

This note records **script-backed canonical protocol evidence**. It should be treated as stronger than temporary live-lane parameters.

## Key correction

- Current live accelerator runs are **not** automatically the benchmark canonical protocol.
- Canonical protocol must be anchored to the relevant `example_scripts/reasoning_gym/*.sh` files in the source substrate repo, not temporary port repos or live longrun artifacts.

## Confirmed script-backed no-algorithm baseline protocol

Primary canonical script:

- sibling substrate repo `mllm-crl/example_scripts/reasoning_gym/crl_tasks_algorithmic_qwen3_4b_grpo_fsdp_vllm_910b.sh`

### Confirmed defaults from the script

### Local canonical-config mirror

- 这批稳定公共默认值现在已镜像进主仓 `conf/common/`，按 `data / model / actor / rollout / ref / algorithm / trainer / fsdp` 分层。
- 主仓 `continual_reasoning_gym/core/protocol.py` 现在从这些 Hydra config 读取并生成 benchmark-owned canonical defaults manifest，而不是再手写一整份平铺常量。

- model: `/models/zhangguoxi/Qwen3-4B`
- task config: `crl_tasks_algorithmic.yaml`
- algorithm: `grpo`
- actor strategy: `fsdp`
- rollout backend: `vllm`
- `steps_per_task = 50`
- `total_training_steps = 500`
- `total_epochs = 13`
- `save_freq = steps_per_task = 50`
- `test_freq = steps_per_task = 50`
- `actor_rollout_ref.rollout.gpu_memory_utilization = 0.55`
- `actor_rollout_ref.rollout.n = 5`
- `data.train_batch_size = 512`
- `actor_rollout_ref.actor.ppo_mini_batch_size = 256`
- `actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu = 10`
- `actor_lr = 1e-6`

### Runtime-context note

- The upstream script currently defaults to `n_gpu=4` (and the local launcher
  historically paired that with `num_cpus=96`), but **hardware card/CPU count
  is runtime context rather than canonical benchmark protocol**.
- For the benchmark result definition, changing card count to match available
  accelerator hardware is allowed as long as the algorithmic/training protocol
  above stays unchanged.

### Baseline-derivation note

This script is the **no-algorithm baseline** for the reasoning_gym
algorithmic CRL setting. Implemented benchmark methods such as OSFT,
SplitLoRA, EWC, FIRE, ReDo, Muon, and Prompt Replay should inherit this
500-step configuration and only layer method-specific overrides on top.

### Checkpoint-eval baseline reuse note

- In checkpoint-based continual eval, the per-task pre-CL `baseline` should be treated as a **shared initial-model artifact**, not a method-private rerun.
- If multiple methods start from the same initial model and use the same task/eval contract, they should reuse one shared per-task baseline cache/result across methods.
- Only break this sharing when the initial model or actual eval contract changes.

### Checkpoint-eval closure mode note

- The default benchmark-owned checkpoint eval path is now `eval_mode=closure`, not a square full matrix.
- `closure` evaluates only:
  1. the **task-aligned diagonal** (`task_i @ checkpoint_i`)
  2. the **final row** (`all tasks @ final checkpoint`)
- Default `closure` leaves `baseline` off unless explicitly requested.
- `full_matrix` remains available, but only as an explicit research-analysis mode.
- Current official closure therefore prioritizes:
  - `R_ii`
  - `ACC`
  - `BWT`
- `FWT` is not part of the default closure bar until a stable **non-CRL single-task reference suite** exists; without that reference, forcing `FWT` into default closure only bloats eval wall-clock without improving protocol clarity.

### Related script note

The substrate repo currently exposes a small `example_scripts/reasoning_gym/`
surface (for example `algorithmic_*`, `crl_tasks_*`, `single_tasks_*`), while
benchmark-owned smoke/longrun launchers may live elsewhere in CRG. Those
benchmark-owned launchers are useful operationally, but they should **not**
silently replace the canonical `*_910b.sh` baseline source script when
discussing the benchmark protocol.

## Current boundary note

The local benchmark repo has now been cleaned of vendored `mllm_crl/` drift, but the canonical protocol source of truth should still remain the script-backed evidence above rather than temporary live-lane defaults.

## Runtime-path closure note

- `hydra.searchpath` in a generated `launch.json` / `eval.json` is a **runtime-substrate path**, not the canonical protocol itself.
- In local workspace runs, generated manifests may legitimately point at the reachable workspace-level VERL config under `code/verl/verl/...` because that is the actual runtime context available there.
- Protocol closure therefore requires two separate fields in benchmark-owned manifests:
  1. `protocol_reference` — the canonical script-backed benchmark reference
  2. `runtime_context` — the concrete Hydra/VERL searchpath actually used for this run
- Do **not** read a local runtime path back as evidence that the benchmark's canonical protocol has moved to that path.
