# CRG repo tests

这个目录只放 **benchmark core contract** 对应的测试。

## 当前结构

- `tests/algorithms/`
  - 算法正确性 / seam audit
- `tests/runtime/`
  - runtime / worker / import boundary
- `tests/pipeline/`
  - prepare / run / eval / metrics contract
- `tests/quality/`
  - registry / bootstrap / entrypoint quality
- `tests/fixtures/eval_payloads/`
  - 最小固定 eval payload fixtures，不承载真实 run roots，也不伪装成正式 benchmark results；如果某个夹具只是锁通用指标/解析兼容性，就优先用方法无关的通用命名，而不是保留某个方法专属文件名

`tools/run_repo_unittest_suite.py` 仍以：

```bash
python -m unittest discover -s tests -p 'test*.py' -t .
```

作为 canonical full-suite gate，所以子目录保持 importable package 结构。

## 当前测试大类

### 1. 算法正确性 / seam audit
- `tests/algorithms/test_osft_algorithm_audit.py`
- `tests/algorithms/test_splitlora_algorithm_audit.py`
- `tests/algorithms/test_splitlora_runtime_checkpoint.py`
- `tests/algorithms/test_ewc_runtime.py`
- `tests/algorithms/test_fire_runtime.py`
- `tests/algorithms/test_redo_runtime.py`
- `tests/algorithms/test_muon_optimizer.py`
- `tests/algorithms/test_prompt_replay.py`

### 2. runtime / worker / import boundary
- `tests/runtime/test_fire_redo_worker_runtime.py`
- `tests/runtime/test_splitlora_worker_runtime.py`
- `tests/runtime/test_harmony_bootstrap.py`
- `tests/runtime/test_osft_runtime_upstream_lazy_import.py`
- `tests/runtime/test_runtime_context_paths.py`
- `tests/runtime/test_runtime_subpackage_lazy_import.py`
- `tests/runtime/test_package_lazy_import.py`
- `tests/runtime/test_task_package_lazy_import.py`
- `tests/runtime/test_optim_package_lazy_import.py`
- `tests/runtime/test_mllm_crl_train_boundary.py`
- `tests/runtime/test_reward_bridge.py`
- `tests/runtime/test_train_entrypoint.py`
- `tests/runtime/test_upstream_guard.py`

### 3. prepare / run / eval / metrics contract
- `tests/pipeline/test_prepare_canonical500_matrix.py`
- `tests/pipeline/test_prepare_and_run_experiment.py`
- `tests/pipeline/test_orchestration_prepare.py`
- `tests/pipeline/test_checkpoint_eval_base_ability.py`
- `tests/pipeline/test_external_base_ability_eval.py`
- `tests/pipeline/test_normalize_external_base_ability_cli.py`
- `tests/pipeline/test_base_ability.py`
- `tests/pipeline/test_base_ability_cli.py`
- `tests/pipeline/test_base_ability_suites.py`
- `tests/pipeline/test_run_external_base_ability_followup.py`
- `tests/pipeline/test_run_external_checkpoint_exports.py`
- `tests/pipeline/test_run_lm_eval_harness_external_eval.py`
- `tests/pipeline/test_run_repo_unittest_suite.py`
- `tests/pipeline/test_evaluate_osft_offline_cpu_env.py`
- `tests/pipeline/test_audit_training_progress.py`
- `tests/pipeline/test_live_curve_audit.py`
- `tests/pipeline/test_audit_canonical500_live_curves.py`
- `tests/pipeline/test_audit_canonical500_matrix.py`

### 4. registry / bootstrap / entrypoint quality
- `tests/quality/test_methods_registry.py`
- `tests/quality/test_hydra_script_help.py`
- `tests/quality/test_lm_eval_harness_adapter.py`
- `tests/quality/test_tools_bootstrap_collision.py`
- `tests/quality/test_osft_eval_cache.py`
- `tests/quality/test_splitlora_sync_hooks.py`

## 不该继续放这里的

下面这些属于 **workspace ops tests**，已经迁到：

- `/home/leadtek/Downloads/projects/crl-benchmark-workspace/工具/canonical500/tests/`

例如：
- results-board / sidecar / external-followup refresh
- method-overall renderer
- authoritative queue registry
- local queue runner
- 8GPU OSFT longrun launcher / deploy glue

## 命名规则

- `test_*.py`
- 名字要反映稳定 contract，不要用 `debug` / `tmp` / `adhoc`
- 如果测试的是 instrumentation / hooks / seam，就直接写 contract 名
  - 例如：`test_splitlora_sync_hooks.py`
