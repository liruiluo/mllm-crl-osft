# External base-ability correctness audit

## Scope

This audit covers the **benchmark-owned external/base-ability evaluation chain**:

- suite canonicalization in `continual_reasoning_gym/base_ability_suites.py`
- run-spec generation in `continual_reasoning_gym/external_base_ability_eval.py`
- lm-eval planning in `continual_reasoning_gym/external_backends/lm_eval_harness.py`
- execution entrypoints:
  - `tools/prepare/prepare_external_base_ability_run.py`
  - `tools/prepare/prepare_lm_eval_harness_external_eval.py`
  - `tools/run/run_lm_eval_harness_external_eval.py`
  - `tools/run/run_external_checkpoint_exports.py`
  - `tools/metrics/build_external_base_ability_payload.py`
  - `tools/metrics/normalize_external_base_ability.py`

The goal is not merely “the CLI runs”, but whether the pipeline preserves the
correct checkpoint ordering, suite ordering, checkpoint-selection contract, and
raw lm-eval result materialization.

## Key findings

### 1. Checkpoint ordering was under-specified

Two places were sensitive to checkpoint order:

- `list_checkpoint_entries(...)` iterated over `sorted(exp_dir.glob('global_step_*'))`,
  which is lexicographic and therefore vulnerable to `global_step_10`
  appearing before `global_step_2`.
- `build_external_base_ability_payload(...)` used the insertion order of the
  input `checkpoint_scores` mapping to determine `checkpoint_labels` and the
  implicit final checkpoint when `final_checkpoint_label` is omitted.

That means an apparently valid payload could silently use the wrong “final”
checkpoint if the dictionary was assembled in non-canonical order.

### 2. Checkpoint-selection CLIs could silently skip work

Both execution helpers:

- `tools/run/run_lm_eval_harness_external_eval.py`
- `tools/run/run_external_checkpoint_exports.py`

previously filtered plans with a set-membership selection and returned an empty
or partial list when the user requested unknown checkpoint labels. That is a
bad correctness contract: a mistyped label should fail fast, not silently do
nothing and exit successfully.

### 3. The raw lm-eval → `external_base_ability.json` seam was missing

Before this wave, the repo had:

- run-spec generation
- lm-eval/export planning
- raw payload builders / normalizers

but no benchmark-owned helper that would:

1. read the real `eval/external_runs/lm_eval_harness/<checkpoint>/...` output
2. extract the correct suite metric for each checkpoint
3. build the merged `eval/external_base_ability.json`

That meant the final external base-ability file could exist in tests, but the
real end-to-end materialization seam was under-specified.

## Fixes applied

### Canonical checkpoint ordering

`continual_reasoning_gym/external_base_ability_eval.py` now defines a canonical
checkpoint label order:

1. `baseline`
2. `global_step_<n>` in numeric ascending order
3. any residual nonstandard labels after that

This ordering is now used for:

- discovered checkpoint specs from `exp_dir`
- normalized `checkpoint_labels` in external base-ability payloads
- implicit final-checkpoint selection when no explicit final label is provided

### Fail-fast checkpoint selection

Both execution helpers now build an explicit checkpoint index and raise:

- `ValueError("unknown checkpoint labels requested: ...")`

when the caller requests labels not present in the plan.

### Raw lm-eval result materialization

The repo now has an explicit benchmark-owned materialization path:

- `continual_reasoning_gym/external_backends/lm_eval_harness.py`
  - resolves canonical task names
  - resolves canonical metric keys per suite
  - finds the unique lm-eval summary JSON under a checkpoint results dir
  - extracts a checkpoint-local suite→score map
- `continual_reasoning_gym/external_base_ability_eval.py`
  - collects per-checkpoint score maps from raw lm-eval outputs
  - writes `external_checkpoint_scores.json`
  - builds and writes `external_base_ability.json`
- `tools/metrics/materialize_lm_eval_harness_external_base_ability.py`
  - exposes the end-to-end merge as a repo-owned CLI

This closes the missing seam between raw lm-eval outputs and the file consumed
by unified checkpoint eval / benchmark-result normalization.

### Live checkpoint-root fallback for checkpoint-based methods

Fresh live canonical500 runs exposed one more execution-contract seam:

- some prepared `eval.json` files for checkpoint-based methods still point
  `exp_dir` at `run_root/eval/upstream_exp`
- while the real live checkpoints already live under `run_root/checkpoints/`

If the external base-ability sidecar blindly trusts the empty `upstream_exp`
path, the regenerated `external_base_ability_run_spec.json` silently degrades to
baseline-only, even though real `global_step_*` checkpoints already exist.

The repo now treats this as a correctness-sensitive fallback:

- `continual_reasoning_gym/external_base_ability_eval.py`
  - falls back from an empty `exp_dir` to `run_root/checkpoints/` when live
    `global_step_*` checkpoints are present there
- `tools/eval/refresh_external_base_ability_sidecars.py`
  - regenerates `external_base_ability_run_spec.json` and
    `lm_eval_harness_plan.json` together so the plan does not drift behind the
    spec
- optional `base_ability_*_path = null` manifest fields now resolve to the
  canonical `run_root/eval/...` defaults instead of being stringified into a
  bogus `.../None` path

The metric-key policy is intentionally split into two layers:

- **official primary metric** per suite
- **compatibility fallbacks** for nearby lm-eval output variants

For the current external six-pack, the intended primary keys are:

- `hellaswag` → `acc_norm,none`
- `truthfulqa_mc2` → `acc_norm,none`
- `mmlu` → `acc,none`
- `ifeval` → `prompt_level_strict_acc,none`
- `winogrande` → `acc,none`
- `humaneval` → `pass@1,create_test`

Later fallback keys in code are there to keep the benchmark-owned parser from
breaking across nearby lm-eval result variants; they should not be described as
the official primary metric contract.

## Verification evidence

### Targeted local verification

- `uvx ruff check`
  - `continual_reasoning_gym/external_base_ability_eval.py`
  - `tools/run/run_lm_eval_harness_external_eval.py`
  - `tools/run/run_external_checkpoint_exports.py`
  - `tests/pipeline/test_external_base_ability_eval.py`
  - `tests/pipeline/test_run_lm_eval_harness_external_eval.py`
  - `tests/pipeline/test_run_external_checkpoint_exports.py`
- `python -m unittest -q`
  - `tests.pipeline.test_external_base_ability_eval`
  - `tests.quality.test_lm_eval_harness_adapter`
  - `tests.pipeline.test_run_lm_eval_harness_external_eval`
  - `tests.pipeline.test_run_external_checkpoint_exports`
  - `tests.pipeline.test_normalize_external_base_ability_cli`
  - `tests.pipeline.test_checkpoint_eval_base_ability`
  - `tests.pipeline.test_base_ability_suites`
  - `tests.pipeline.test_base_ability_cli`

Result:

- `Ran 33 tests, OK`

### Full repo gate after the fix

- `uvx ruff check .` → passed
- `python3 tools/run_repo_unittest_suite.py -q` → passed

Result at audit time:

- `Ran 194 tests, OK (skipped=45)`

## New regression coverage added in this wave

### `tests/pipeline/test_external_base_ability_eval.py`

- `test_build_external_base_ability_run_spec_sorts_global_steps`
  - verifies `global_step_2` comes before `global_step_10`
- `test_build_external_base_ability_payload_uses_latest_global_step`
  - verifies the default final checkpoint is selected from canonical numeric
    order rather than raw dictionary insertion order

### `tests/pipeline/test_run_lm_eval_harness_external_eval.py`

- `test_cli_fails_for_unknown_checkpoint_label`
  - verifies unknown labels fail loudly instead of silently skipping

### `tests/pipeline/test_run_external_checkpoint_exports.py`

- `test_cli_fails_for_unknown_checkpoint_label`
  - verifies the export runner has the same fail-fast contract

### `tests/quality/test_lm_eval_harness_adapter.py`

- `test_load_lm_eval_suite_scores_uses_canonical_metric_keys`
  - verifies the materializer picks the intended lm-eval metric field for each
    suite rather than silently taking the wrong numeric field

### `tests/pipeline/test_external_base_ability_eval.py`

- `test_collect_lm_eval_harness_checkpoint_scores`
  - verifies raw lm-eval result dirs become canonical per-checkpoint score maps
- `test_materialize_external_base_ability_from_lm_eval_harness`
  - verifies raw results materialize into `external_base_ability.json`
- `test_materialize_lm_eval_harness_external_base_ability_cli`
  - verifies the repo-owned CLI materializes both merged payload and the
    intermediate checkpoint-score artifact

### `tests/pipeline/test_checkpoint_eval_base_ability.py`

- `test_lm_eval_materialization_round_trips_into_benchmark_result`
  - verifies a materialized external-base-ability payload survives the final
    checkpoint-eval → benchmark-result merge path

## Current verdict

For the current benchmark-owned **external/base-ability testing pipeline**:

- suite canonicalization: **verified**
- checkpoint discovery / ordering: **verified**
- lm-eval/export checkpoint selection contract: **verified**
- raw lm-eval result materialization: **verified**
- payload normalization / summary merge path: **verified**

This verdict is bounded to the current CRG-owned pipeline and its unittest
coverage. It does **not** claim that every external backend or future payload
schema variant is automatically correct.
