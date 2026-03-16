# mllm-crl-osft

`mllm-crl-osft` is a wrapper project around the read-only upstream
[`mllm-crl`](../rlvr-crl-4npu/mllm-crl) and
[`verl`](../rlvr-crl-4npu/verl) codebases.

The goal is to experiment with `OSFT` on top of the reference
`GRPO + CRL + vLLM + FSDP` stack without modifying the upstream project.

## Design

- Upstream `mllm-crl` remains read-only.
- Upstream `verl` remains read-only.
- This project provides:
  - a custom train entrypoint
  - a custom `ReasoningGym` task runner
  - a custom FSDP actor worker
  - an actor-only `OSFT` model construction patch
- The current integration reuses the existing `mini_trainer` OSFT wrapper
  code as a local dependency source instead of copying that code again.

## Current Scope

- Supports the `ReasoningGym` training entrypoint.
- Supports actor-side `OSFT` injection only.
- Targets the legacy `verl.workers.fsdp_workers.AsyncActorRolloutRefWorker`
  path.
- Does not modify upstream packages on disk.

## Paths

By default the project resolves these sibling paths:

- `../rlvr-crl-4npu/mllm-crl`
- `../rlvr-crl-4npu/verl`
- `../mini_trainer/src`

You can override them with:

- `MLLM_CRL_UPSTREAM_ROOT`
- `VERL_UPSTREAM_ROOT`
- `MINI_TRAINER_SRC_ROOT`

## Example

See:

- [`example_scripts/reasoning_gym/crl_tasks_algorithmic_qwen3_4b_grpo_fsdp_vllm_osft_910b.sh`](/mnt/luolirui/projects/mllm-crl-osft/example_scripts/reasoning_gym/crl_tasks_algorithmic_qwen3_4b_grpo_fsdp_vllm_osft_910b.sh)
- [`docs/architecture.zh-CN.md`](/mnt/luolirui/projects/mllm-crl-osft/docs/architecture.zh-CN.md)
- [`docs/usage.zh-CN.md`](/mnt/luolirui/projects/mllm-crl-osft/docs/usage.zh-CN.md)
