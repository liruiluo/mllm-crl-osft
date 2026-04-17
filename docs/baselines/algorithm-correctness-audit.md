# Algorithm correctness audit

## Goal

This note records a **reference-backed algorithm audit**, not a smoke-run summary.

The bar here is:

1. identify the baseline's reference source;
2. identify the CRG implementation entrypoint;
3. extract the baseline's key algorithmic invariants;
4. list the tests or contract checks that currently verify those invariants;
5. record an honest verdict: `verified`, `stronger`, `partial`, or `gap`.

`verified` means the benchmark-owned implementation has direct evidence for the
relevant algorithmic core in this repo.
`partial` means we only verified wrappers / lifecycle / contract, or we still
lack a strong comparison against the reference algorithm.

---

## Summary table

| baseline | reference source | local entrypoint | current verdict | key reason |
| --- | --- | --- | --- | --- |
| OSFT | `osft-mini_trainer/src/mini_trainer/osft_utils.py` + canonical `*_910b.sh` no-algorithm baseline script + `mllm_crl_osft/workers/fsdp_workers.py` | `continual_reasoning_gym/core/adapters/osft/*`, `core/adapters/osft/utils.py` | **verified (benchmark-native scope)** | CRG still delegates math-core ops to upstream, but the benchmark-owned route is now checked at every important seam: worker-loaded `create_svd_dict(...)`, reconstruction, gradient projection, placeholder materialization semantics, checkpoint-factor-load → rollout-sync dense reconstruction, the lazy builder's resume-placeholder-before-FSDP seam, a two-rank distributed placeholder-broadcast slice, a two-rank sharded tiny-model state/optimizer round-trip under the canonical raw-optimizer contract, and a single end-to-end lazy-resume cycle that composes pre-FSDP lazy-init prep, placeholder materialization, sharded actor restore, and sharded optimizer-state restore. The audit also caught and removed a CRG-only drift: actor optimizer wrapping with upstream `optim_wrapper(...)` was **not** part of the canonical `fsdp` worker route and breaks the sharded tiny-model seam. |
| SplitLoRA | `splitlora-official/lora/layers.py` + paper lifecycle | `core/adapters/splitlora/*` | **verified (benchmark-native scope)** | lifecycle/checkpoint wiring is audited, and the official post-train split rule, pre-train feature-basis init rule, running-average feature accumulation, benchmark-owned layer cycle, real PEFT-wrapped `transition_task -> optimizer step -> next-task transition`, **and a worker-path multi-module repeated-step checkpoint round-trip** are all checked against torch-backed reference formulas plus benchmark-specific cap-policy invariants |
| EWC | online EWC concept + `kuc2477/pytorch-ewc` small reference | `regularization/ewc.py`, `core/adapters/ewc/*` | **verified (benchmark-native scope)** | direct formula checks now extend into the benchmark-owned actor/worker seam: exact decay-weighted Fisher / mean updates, manual penalty matching, actor-side `estimate_ewc_penalty(...)` Fisher accumulation, worker `consolidate_ewc_task(...)` task-switch behavior, **and runtime-state checkpoint/load round-trip** are all exercised. The audit also caught a runtime-compat drift: a missing optional `compute_rollout_corr_metrics_from_logprobs` helper in the remote `verl` build should not collapse the whole EWC worker import path |
| FIRE | `fire-official/language/interventions/fire.py` | `reset/fire.py`, `methods/fire/*` | **verified (benchmark-native scope)** | Newton–Schulz reset math matches a direct reference implementation, `lm_head` exclusion is explicit, and the benchmark-owned worker task-switch path is now tested end to end for the current transformer-`nn.Linear` scope |
| ReDo | `redo-official/src/redo.py` | `reset/redo.py`, `core/adapters/redo/*` | **verified (benchmark-native scope)** | dormant-unit thresholding, row reset, outgoing zeroing, optimizer-state clearing, and the benchmark-owned worker task-switch path are all directly exercised for the transformer adaptation CRG actually runs |
| Muon | workspace-local PAPO `papo/optim/muon.py` as source of truth, checked against external repos | `optim/muon.py`, `methods/muon/*` | **verified (benchmark-native scope)** | param grouping, Muon-vs-AdamW split, optimizer stepping, direct `muon_update(...)` equivalence, a mixed optimizer-object two-step reference check, **and a checkpoint/resume next-step round-trip** across the combined Muon + aux-AdamW optimizer state all have explicit tests |
| Prompt Replay | `open_instruct/grpo_fast.py` prompt replay logic | `replay/prompt_replay.py`, `methods/prompt_replay/*` | **verified (benchmark-native invariants)** | stable prompt identity, cooldown, UID-grouped pass-rate aggregation, replay priority ordering, and a deeper multi-step cross-task replay cycle with reuse eviction are directly tested |

---

## 1. OSFT

### Reference source

- cached upstream source:
  - `osft-mini_trainer/src/mini_trainer/osft_utils.py`
- canonical protocol script:
  - sibling substrate repo `mllm-crl/example_scripts/reasoning_gym/crl_tasks_algorithmic_qwen3_4b_grpo_fsdp_vllm_910b.sh`

### CRG implementation surface

- `continual_reasoning_gym/core/adapters/osft/utils.py`
- `continual_reasoning_gym/core/adapters/osft/auto_model_patch.py`
- `continual_reasoning_gym/core/adapters/osft/workers_fsdp.py`
- `continual_reasoning_gym/core/adapters/osft/task_runner.py`

### Key invariants we should care about

1. **canonical protocol is script-backed**, not inferred from temporary live lanes;
2. **AutoModel patching must really intercept actor model construction** and
   forward OSFT config (`rank_ratio`, `target_patterns`, `initialize_osft`,
   lazy-init toggles, dtype projection);
3. **lazy-resume placeholder materialization must delegate SVD creation to the
   upstream OSFT implementation**, not invent a different factorization path;
4. **rollout sync must strip OSFT factor keys** before HF export / evaluation;
5. resume-aware CRL dataloader state repair must reconstruct the expected
   dataset progress from `global_step`.
6. benchmark-owned optimizer construction must match the **canonical
   `*_910b.sh` + `mllm_crl_osft/workers/fsdp_workers.py` actor path**,
   rather than a generic upstream helper from another setup route.

### Current verification evidence

- existing:
  - `tests/quality/test_osft_eval_cache.py`
  - `tests/pipeline/test_evaluate_osft_offline_cpu_env.py`
- added in this audit wave:
  - `tests/algorithms/test_osft_algorithm_audit.py`
    - verifies resume config propagation into `actor_rollout_ref.osft`
    - verifies CRL dataloader state repair against expected task progress
    - verifies `patch_auto_model_classes_for_osft(...)` really forwards OSFT
      contract values under a fake stripped environment
    - verifies `workers_fsdp.py` still delegates placeholder SVD creation to
      upstream `mini_trainer.osft_utils.create_svd_dict`
    - verifies `prepare_osft_state_dict_for_rollout_sync(...)` still guards
      against leaked `.osft_` factor keys
  - `tests/algorithms/test_algorithm_reference_audit.py`
    - verifies worker-loaded `create_svd_dict(...)` splits high/low factors the
      same way as a manual truncated SVD on a tiny matrix
    - verifies worker-loaded `reconstruct_weight_matrix(...)` exactly rebuilds
      that matrix from the factorized form
    - verifies `project_gradient_to_orthogonal_space(...)` removes the frozen
      subspace component from `U_low` / `V_low` gradients and honors `skip_u`
    - verifies `build_placeholder_osft_state_dict(...)` plus
      `materialize_lazy_osft_actor_for_resume(...)` populate the expected
      placeholder factors and mark a fake actor module initialized
    - verifies the deeper resume seam explicitly: placeholder factors are
      expected to stay zero until checkpoint load, and once a checkpoint-like
      factor set is injected, `prepare_osft_state_dict_for_rollout_sync(...)`
      reconstructs the original dense weight within numerical tolerance
    - verifies the lazy builder's resume path explicitly: when
      `skip_svd_on_resume=true`,
      `build_actor_model_optimizer_with_lazy_osft(...)` still materializes
      placeholder factors before FSDP wrapping and preserves the wrapped module
      through the FSDP constructor
    - verifies a real distributed resume-materialization slice: under a
      two-rank `gloo` process group,
      `materialize_lazy_osft_actor_for_resume(...)` broadcasts the rank-0
      placeholder factors to the second rank and both ranks land on the same
      factor tensors instead of diverging silently
    - verifies the benchmark-owned
      `OSFTAsyncActorRolloutRefWorker.build_actor_optimizer_components(...)`
      path now matches the reference `mllm_crl_osft/workers/fsdp_workers.py`
      contract and **does not** inject an extra
      `mini_trainer.osft_utils.optim_wrapper(...)`
    - verifies a real two-rank sharded tiny-model round-trip under the
      canonical `fsdp`-style raw-optimizer contract: initialize OSFT on a tiny
      linear model, run a real optimizer step, collect full model/optimizer
      state dicts, restore a fresh sharded actor, and confirm both factors and
      optimizer state survive the round-trip
    - verifies the deeper **single-cycle** lazy-resume seam under the canonical
      `fsdp` contract: before resume placeholder materialization, the test first
      runs `_pre_fsdp2_wrap_initialize_lazy_osft()` and
      `_pre_fsdp2_wrap_synchronize_buffers()` exactly as the upstream lazy-init
      path requires; only then does it call
      `materialize_lazy_osft_actor_for_resume(...)`, wrap the actor with FSDP,
      restore full model state plus optimizer state, and confirm the restored
      sharded actor matches the trained source factors/optimizer state

### Verdict

**Verified (benchmark-native scope).**

CRG still delegates the OSFT mathematical core to upstream `mini_trainer`, so
this is not a claim of independent re-derivation. But the benchmark-owned OSFT
route is now covered at the seams that actually decide correctness here:
worker-loaded factor split / reconstruction / orthogonal projection, actor-side
resume placeholder semantics, checkpoint-factor-load → rollout-sync dense
reconstruction, the lazy builder's `skip_svd_on_resume=true` seam, a two-rank
distributed placeholder broadcast, a two-rank sharded tiny-model
actor/optimizer round-trip under the canonical raw-optimizer contract, **and**
the fully composed lazy-resume cycle that first runs
`_pre_fsdp2_wrap_initialize_lazy_osft()` +
`_pre_fsdp2_wrap_synchronize_buffers()`, then
`materialize_lazy_osft_actor_for_resume(...)`, then restores sharded actor and
optimizer state. This audit also surfaced and removed a benchmark-only drift:
CRG had added `optim_wrapper(...)` to the actor optimizer even though the
canonical `fsdp` worker does not, and the wrapped two-rank sharded tiny-model
seam fails exactly there.

### Remaining gap

- if CRG later changes lazy materialization ordering, projection batching, or
  FSDP sharding mode, rerun the full OSFT audit slice before reusing this
  verdict;
- this verdict is intentionally bounded to the **benchmark-native OSFT route**
  anchored by the canonical `*_910b.sh` script and
  `mllm_crl_osft/workers/fsdp_workers.py`, not every generic OSFT helper path.

---

## 2. SplitLoRA

### Reference source

- cached official code:
  - `splitlora-official/lora/layers.py`

### CRG implementation surface

- `continual_reasoning_gym/core/adapters/splitlora/utils.py`
- `continual_reasoning_gym/core/adapters/splitlora/layer.py`
- `continual_reasoning_gym/core/adapters/splitlora/model.py`
- `continual_reasoning_gym/core/adapters/splitlora/checkpoint.py`

### Key invariants we should care about

1. benchmark task switching must finalize the previous task exactly once;
2. finalized tasks must record basis summaries into the benchmark-owned tracker;
3. revisiting a finalized task must fail unless `allow_task_reuse=true`;
4. explicit task reuse must resume the adapter without reinitializing it;
5. checkpoint priming must restore basis-shaped runtime state before weight load.
6. a real PEFT-wrapped training path must still respect the SplitLoRA contract:
   current-task adapter updates should flow through trainable `lora_B`, feature
   accumulation should keep running, task finalization should merge the adapter
   into the base weight exactly once, and the next task should reinitialize from
   the finalized feature basis rather than a fresh random adapter.

### Current verification evidence

- existing:
  - `tests/algorithms/test_splitlora_runtime_checkpoint.py`
    - verifies runtime-state priming restores basis-shaped state before loading
      a state dict
- added in this audit wave:
  - `tests/algorithms/test_splitlora_algorithm_audit.py`
    - verifies `transition_task(...)` finalizes the previous task and records
      tracker snapshots
    - verifies finalized-task revisit fails by default
    - verifies `allow_task_reuse=true` resumes the task without resetting the
      adapter again
  - `tests/algorithms/test_algorithm_reference_audit.py`
    - verifies `compute_splitlora_basis(...)` matches the official
      `update_grad_after_train(...)` split rule on a tiny diagonal activation
      matrix when no benchmark-only cap is applied
    - verifies `head` vs `tail` cap policy preserves the official basis order
      and keeps the returned basis orthonormal
    - verifies `_initialize_from_feature_basis(...)` matches the official
      `update_grad_before_train(...)` initialization rule under a shared RNG
      seed
    - verifies `_maybe_collect_features(...)` matches the official running
      average feature accumulator semantics for matrix, sample-count, and
      seen-token state
    - verifies a full benchmark-owned layer cycle: task-0 `prepare` +
      feature collection + `finalize` produces the expected merged dense
      update and official basis summary, and task-1 `prepare` re-initializes
      from that basis with the official scaling rule while zeroing the trainable
      adapter path again
    - verifies the same lifecycle survives a real PEFT-wrapped tiny training
      graph: `enable_splitlora(...)` + `peft.get_peft_model(...)` yields a real
      `SplitLoRALinear`, task-0 training updates only the trainable adapter
      path, and `transition_task(model, 'task_b')` merges the learned delta
      into the base weight before reinitializing task-1 from the finalized
      feature basis
    - verifies the broader worker-path seam: on a real wrapped model with
      multiple target modules (`q_proj` + `v_proj`), repeated optimizer steps,
      and worker `save_checkpoint(...)` / `load_checkpoint(...)`, the restored
      worker preserves runtime state and a post-reload next-task transition
      finalizes the prior task exactly once for every target module

### Verdict

**Verified (benchmark-native scope).**

For the SplitLoRA surface that CRG actually owns, the evidence is now broader
than helper math or a single wrapped step: the official post-train split rule,
pre-train feature-basis initialization rule, and running-average feature
accumulation rule are all checked directly; the benchmark-owned layer lifecycle
is checked as an integrated `prepare -> collect -> finalize -> next-task`
cycle; the wrapped PEFT training graph is checked through a real
`transition_task -> optimizer step -> next-task transition` seam; and the
benchmark worker's own checkpoint round-trip now covers multiple target
modules, repeated optimizer steps, worker `save_checkpoint(...)` /
`load_checkpoint(...)`, and the post-reload next-task transition. That is
enough to call the current benchmark-native SplitLoRA implementation verified,
while still keeping broader distributed/runtime concerns out of scope.

### Remaining gap

- broader distributed/runtime concerns such as multi-rank checkpoint exchange
  or future non-PEFT target-module policies are still outside this written
  scope; if CRG later expands beyond the current benchmark-native wrapped
  worker path, audit that new surface before reusing this verdict;
- if benchmark policy around capped bases, feature accumulation, or
  initialization ordering changes, rerun the retained-energy, init, and
  accumulator audits rather than assuming the old result still applies.

---

## 3. EWC

### Reference source

- benchmark-native online EWC
- small external reference:
  - `.../code/ewc-reference`

### Current verification evidence

- `tests/algorithms/test_ewc_runtime.py`
  - `test_online_ewc_penalty_grows_after_consolidation`
  - benchmark runtime manifest check
- added in this audit wave:
  - `tests/algorithms/test_algorithm_reference_audit.py`
    - exact decay-weighted Fisher merge against a manual reference
    - exact quadratic penalty match against manual `Σ F · (θ−θ*)²`
    - actor-side `estimate_ewc_penalty(...)` accumulation against a manual
      Fisher reference for the current task
    - benchmark-owned worker `consolidate_ewc_task(...)` task-switch seam:
      consolidation summary, next-task activation, and post-switch penalty
      growth on a toy actor
    - `OnlineEWCState.state_dict()` / `load_state_dict(...)` round-trip,
      including preserved reference means, reference Fishers, pending Fisher
      sums, pending task name, and sample count
    - worker checkpoint seam: `EWCActorRolloutRefWorker.save_checkpoint(...)`
      / `load_checkpoint(...)` preserve EWC runtime state across a fresh actor,
      and the restored actor produces the same penalty as the pre-save actor
  - `tests/algorithms/test_ewc_runtime.py`
    - import-compat regression: if `verl.trainer.ppo.core_algos` lacks the
      optional `compute_rollout_corr_metrics_from_logprobs`, the EWC worker
      module must still expose `EWCDataParallelPPOActor` /
      `EWCActorRolloutRefWorker` and only treat rollout-correlation metrics as
      unavailable

### Verdict

**Verified (benchmark-native scope).**

The main online EWC invariants in CRG are now covered both at the formula layer
and at the benchmark-owned runtime seam: Fisher accumulation, consolidation,
penalty growth after consolidation, actor-side `estimate_ewc_penalty(...)`
behavior, worker `consolidate_ewc_task(...)` task switching, and the EWC
runtime state's own checkpoint/load round-trip all have direct tests. The
runtime path is also hardened against a real compatibility drift: missing
optional rollout-correlation helpers in the active `verl` build must not
silently demote the whole EWC worker stack to its fallback `object` path.

---

## 4. FIRE

### Reference source

- `.../code/fire-official/language/interventions/fire.py`

### Current verification evidence

- `tests/algorithms/test_fire_runtime.py`
  - `test_apply_fire_reset_changes_linear_weight`
  - benchmark runtime manifest check
- added in this audit wave:
  - `tests/algorithms/test_algorithm_reference_audit.py`
    - direct equivalence of `newton_schulz_orthogonalize(...)` against a
      reference implementation for tall/wide matrices
    - explicit `lm_head` exclusion check under `include_lm_head=false`
    - real `FIREActorRolloutRefWorker.apply_fire_task_switch(...)` path on a
      toy actor model, proving the benchmark-owned task-switch worker still
      preserves FIRE reset semantics and task metadata

### Verdict

**Verified for the benchmark-native scope.**

CRG covers the benchmark-native reset math for transformer `nn.Linear` modules,
including Newton–Schulz orthogonalization, scale handling, `lm_head` gating,
and the benchmark-owned worker task-switch path that actually applies the
reset. The official code still includes special `c_attn` handling that CRG
does not currently mirror, so the verification claim remains scoped to the
current benchmark-native transformer surface.

### Remaining caveat

- if future benchmark targets use fused QKV modules, FIRE should either add an
  explicit `c_attn`-style branch or document that the benchmark scope excludes
  fused-QKV resets.

---

## 5. ReDo

### Reference source

- `.../code/redo-official/src/redo.py`

### Current verification evidence

- `tests/algorithms/test_redo_runtime.py`
  - dormant-row reinitialization
  - task-switch batch forwarding
  - multimodal input extraction edge cases
  - benchmark runtime manifest check
- added in this audit wave:
  - `tests/algorithms/test_algorithm_reference_audit.py`
    - exact normalized dormant-mask threshold semantics
    - exact optimizer-state zeroing for ingoing/outgoing parameters after reset
    - real `REDOActorRolloutRefWorker.apply_redo_task_switch(...)` path on a
      toy actor model + optimizer, proving the benchmark-owned task-switch
      worker preserves dormant detection, reset application, and optimizer-state
      clearing

### Verdict

**Verified for the benchmark-native scope.**

CRG's transformer-specific adaptation now has direct tests for the benchmark
relevant pieces: dormant detection path, reset scope, outgoing zeroing,
optimizer-state clearing, batch forwarding at task boundaries, and the actual
benchmark-owned worker task-switch path that wires those pieces together.

---

## 6. Muon

### Reference source

- primary source of truth:
  - `papo/optim/muon.py`
- checked against external Muon references in the cached source map

### Current verification evidence

- `tests/algorithms/test_muon_optimizer.py`
  - param grouping recovers named parameters
  - optimizer step updates params
  - error message includes parameter summary
  - manifest/runtime defaults
  - Ascend ATB runtime preparation
  - eval runtime prep
- added in this audit wave:
  - `tests/algorithms/test_algorithm_reference_audit.py`
    - direct `muon_update(...)` equivalence against a manual reference
      construction for both matrix and conv-kernel-shaped gradients
    - mixed optimizer-object audit: on a named-parameter toy module with a
      Muon-eligible linear weight plus AdamW-routed embedding / bias /
      `lm_head`, two real `Muon.step()` calls now match a manual reference for
      **both** the Muon update path and the auxiliary AdamW path, including the
      momentum / `exp_avg` / `exp_avg_sq` state tensors
    - checkpoint/resume next-step audit: after one real `Muon.step()`, a fresh
      optimizer restored from a **deep-copied checkpoint-style optimizer state**
      matches the original optimizer on the very next step for both parameter
      values and state tensors across the Muon and auxiliary AdamW groups

### Verdict

**Verified (benchmark-native scope).**

The benchmark-owned optimizer surface is directly tested, including the Muon vs
aux-AdamW split, exact `muon_update(...)` math, and now a deeper mixed
optimizer-object seam where Muon and AdamW parameter groups co-evolve for two
real optimizer steps against a manual reference. The audit now also covers a
checkpoint/resume seam for the combined optimizer object. One fresh false alarm
was ruled out during this audit: using the raw `optimizer.state_dict()` object
directly for both the source and restored optimizers can alias the same state
tensors, creating fake resume drift when the first optimizer mutates them. The
resume audit therefore uses a real checkpoint boundary (`copy.deepcopy(...)`
inside the test) before `load_state_dict(...)`. The runtime preparation that
matters on NPU lanes is still covered separately by the manifest / ATB tests.

---

## 7. Prompt Replay

### Reference source

- `.../code/prompt-replay-official/open-instruct/open_instruct/grpo_fast.py`

### Current verification evidence

- `tests/algorithms/test_prompt_replay.py`
  - stable prompt identity across task switches
  - replay cooldown + eligibility
  - checkpoint eval disabling replay sampler
  - runtime manifest / sampler overrides
- added in this audit wave:
  - `tests/algorithms/test_algorithm_reference_audit.py`
    - UID-grouped pass-rate aggregation in `build_entries_from_batch(...)`
    - replay-heap priority ordering toward prompts closest to `0.5`
    - explicit `max_reuse` enforcement in replay selection
    - a deeper multi-step cross-task replay cycle: task-a prompts become
      replay candidates, survive a task switch into task-b, are replayed again
      with their original `crg_task` / `prompt_replay_key` metadata intact,
      hit the configured `max_reuse` limit, and then yield replay budget to the
      next eligible task-b prompt after the dataset switches again to task-c
    - sampler `get_state()` / `set_state()` round-trip now preserves the
      replay schedule after task switches: after restoring into a fresh sampler
      with a different seed, the next emitted batch matches the original
      sampler's replay/base split, source-task metadata, reuse counters, and
      prompt registry state instead of silently restarting replay bookkeeping

### Verdict

**Verified (benchmark-native invariants).**

The key benchmark-specific risk—numeric dataset indices becoming unstable across
CRL task switches—is directly covered by prompt-key tests and replay-dataset
wrapping tests, and the deeper sampler state-machine is now checked through a
multi-step cross-task cycle where replayed prompts preserve their original task
identity, respect cooldown / priority / `max_reuse`, hand replay budget off to
the next eligible prompt after later task switches, and keep that replay
schedule intact across sampler `get_state()` / `set_state()` restore.

---

## Bottom line

It is now honest to say:

> **all seven benchmark baselines are verified in the benchmark-native scope.**

That claim is still intentionally scoped:

- **OSFT / SplitLoRA / FIRE / ReDo** are verified for the seams CRG actually
  executes, not for every possible upstream variant or wider surface that the
  official repos might support;
- **EWC / Muon / Prompt Replay** are also verified on the benchmark-native
  seams CRG actually owns, including deeper worker / optimizer / sampler
  restore paths beyond runtime smoke;
- none of these verdicts should be stretched into “all generic upstream helper
  routes are universally proven correct.”

Fresh evidence for this note comes from two routes:

1. **local stripped-env / static contract tests** for wrapper surfaces,
   lazy-import behavior, and lightweight invariant checks;
2. **torch-backed remote container replays on 8GPU `crl`** for the deeper
   algorithm-audit slices, so the heavier runtime seams are not being declared
   correct only because local torch-backed paths were skipped.
