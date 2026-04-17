# Baseline source map and implementation notes

This note records the **reference surfaces and benchmark-owned landing rules**
for each baseline. It intentionally avoids machine-specific cache paths.

## Baseline source map

| baseline | paper | external code | cached source label | implementation note |
|---|---|---|---|---|
| `osft` | *Sculpting Subspaces: Constrained Full Fine-Tuning in LLMs for Continual Learning* (arXiv:2504.07097) | `Red-Hat-AI-Innovation-Team/mini_trainer` | `osft-mini_trainer` | **already largely ported** into `continual_reasoning_gym/core/adapters/osft/`; future work should stay aligned with upstream `mini_trainer/src/mini_trainer/osft_utils.py` rather than inventing a second OSFT design |
| `splitlora` | *SplitLoRA: Balancing Stability and Plasticity in Continual Learning Through Gradient Space Splitting* (arXiv:2505.22370 / OpenReview) | `iLearn-Lab/ICLR26-SplitLoRA` | `splitlora-official` | **already largely ported** into `continual_reasoning_gym/core/adapters/splitlora/`; remaining work is RLVR/ReasoningGym-specific adaptation, not re-copying the whole vision CL codebase |
| `ewc` | *Overcoming Catastrophic Forgetting in Neural Networks* (PNAS 2017 / arXiv:1612.00796) | no clear author-official repo found; using `kuc2477/pytorch-ewc` as small reference | `ewc-reference` | **main-repo static integration is now in place** under `continual_reasoning_gym/core/mechanisms/regularization/ewc.py` and `continual_reasoning_gym/core/adapters/ewc/`; current shape is a benchmark-native regularization baseline with task-end Fisher consolidation + actor loss penalty, not a vendored supervised-MNIST loop |
| `redo` | *The Dormant Neuron Phenomenon in Deep Reinforcement Learning* (arXiv:2302.12902) | `timoklein/redo` | `redo-official` | **main-repo static integration is now in place** under `continual_reasoning_gym/core/mechanisms/reset/redo.py` and `continual_reasoning_gym/core/adapters/redo/`; current shape is a benchmark-native dormant-unit reset policy for transformer MLP blocks, porting dormant-score/recycle logic from `src/redo.py` without dragging in the DQN trainer shell |
| `fire` | *FIRE: Frobenius-Isometry Reinitialization for Balancing the Stability-Plasticity Tradeoff* (arXiv:2602.08040 / ICLR 2026) | `isaac7778/FIRE` | `fire-official` | use `language/interventions/fire.py` as the main algorithm reference; this is the cleanest direct source for an LLM-oriented reset baseline |
| `muon` | *Muon is Scalable for LLM Training* (arXiv:2502.16982) + original Muon writeup/repo | `KellerJordan/Muon`, `MoonshotAI/Moonlight` | `muon-official`, `muon-moonlight` | **primary benchmark implementation should reuse the already-correct workspace-local PAPO logic** in `papo/optim/muon.py`; external repos are reference/validation, not the first implementation source |
| `prompt_replay` | *Prompt Replay: Speeding Up GRPO with On-Policy Reuse of High-Signal Prompts* (arXiv:2603.21177) | `baroian/GRPO_prompt_replay` | `.../code/prompt-replay-official` | port the prompt-only replay logic from `open-instruct/open_instruct/grpo_fast.py`; in CRG this must be implemented as a **benchmark-layer runtime + sampler + payload cache**, because CRL task-switching makes bare numeric dataset indices unstable across tasks |

## Fine-grained implementation guidance

### 1. Methods already mostly owned by CRG main repo

These should **not** be re-downloaded and re-copied wholesale:

- `osft`
- `splitlora`

What remains is:

- audit the new official upstream repos against our current CRG port
- check whether any newer factorization / target-pattern / resume-path fixes are missing
- keep CRG runtime aligned with the upstream method logic, but do not regress into snapshot-owned orchestration

### 2. Prompt Replay architecture constraint (important)

For Continual Reasoning Gym, prompt replay **cannot** be reduced to `replay old dataset indices` when CRL task switching is enabled. The current CRL datasets reuse numeric indices after each task switch, so `index=5` in task A and `index=5` in task B are different prompts.

Therefore the correct CRG implementation shape is:

- stable prompt identity = `task_name + dataset_index`
- benchmark-layer prompt payload cache
- benchmark-layer replay dataset wrapper that can inject cached prompts back into normal dataloader slots
- custom sampler that schedules replays without patching `mllm_crl/`

This is now the preferred prompt-replay architecture for this repo.

### 3. Porting boundary rules

For all new baselines:

- keep `mllm_crl/` as substrate; do **not** push baseline logic there
- implement method-specific logic under `continual_reasoning_gym/`
- use Hydra config under `conf/method/*.yaml` as the authoring layer
- if the external repo has a full trainer stack, port only the algorithmic core, not the entire training framework

### 4. Audit alignment targets

- `osft`: compare our `continual_reasoning_gym/core/adapters/osft/*` against `osft-mini_trainer/src/mini_trainer/osft_utils.py` and related tests
- `splitlora`: compare our `continual_reasoning_gym/core/adapters/splitlora/*` against `splitlora-official/lora/layers.py`, `train_splitlora.py`
- `prompt_replay`: inspect `open-instruct/open_instruct/grpo_fast.py` and `ENABLE_PROMPT_REPLAY_EXPLANATION.md`
- `muon`: inspect `papo/optim/muon.py` against `muon-official/muon.py` and `muon-moonlight`
- `ewc`: keep config/static wiring importable without forcing a local `torch` install for orchestration-only tests; fail fast only when `OnlineEWCState` or runtime code is actually instantiated

### 5. Muon integration rule (important)

For the current `verl` stack on remote training hosts, the cleanest Muon route is
**config-native**, not monkey-patching:

- keep the optimizer implementation in `continual_reasoning_gym/core/mechanisms/optim/muon.py`
- set
  - `actor_rollout_ref.actor.optim.optimizer_impl=continual_reasoning_gym.core.mechanisms.optim.muon`
  - `actor_rollout_ref.actor.optim.optimizer=Muon`
- pass Muon-specific kwargs through
  `actor_rollout_ref.actor.optim.override_optimizer_config.*`
- but do **not** reuse the OSFT-side `use_orig_params=true` rule here. On the
  current 8NPU `verl` runtime, the working Muon path should follow the already
  correct PAPO-style runtime:
  - `actor_rollout_ref.actor.strategy=fsdp2`
  - `actor_rollout_ref.actor.fsdp_config.param_offload=false`
  - `actor_rollout_ref.actor.fsdp_config.optimizer_offload=false`
  - `actor_rollout_ref.actor.fsdp_config.offload_policy=false`
  - `actor_rollout_ref.actor.fsdp_config.use_orig_params=false`

Fresh 8NPU worker evidence: plain `fsdp + use_orig_params=true` exposes Muon to
**1D-sharded named params** (`ndim_counts=1:*`) during `actor_rollout_init_model`,
so that route fails before Muon ever sees eligible 2D hidden matrices.

Also keep the Harmony vocab bootstrap in the benchmark layer. On the current
8NPU `fsdp2 + vllm_async_server` lane, a later blocker came from
`openai_harmony` failing to populate its `HarmonyGptOss` vocab cache even
though the blob URL was reachable with plain `curl`. The current benchmark-side
fix is:

- benchmark-owned launcher: `continual_reasoning_gym.core.adapters.muon.train`
- benchmark-owned cache helper: `continual_reasoning_gym.core.adapters.muon.harmony_cache`
- pre-seed `TIKTOKEN_RS_CACHE_DIR` with `o200k_base.tiktoken`
- use the `tiktoken-rs` cache key convention `sha1(url)` for the cached file
- fail fast by loading `HarmonyEncodingName.HARMONY_GPT_OSS` before delegating to
  `mllm_crl.train`

After that, the next 8NPU live blocker is **NNAL / `libatb.so` environment
propagation**. `source /usr/local/Ascend/ascend-toolkit/set_env.sh` alone does
not add the ATB runtime library path, so vLLM engine workers can still fail
with `OSError: libatb.so: cannot open shared object file`. The benchmark-owned
Muon launcher should therefore also:

- resolve `ATB_HOME_PATH` from the current env or from
  `/usr/local/Ascend/nnal/atb/latest/atb/cxx_abi_{0|1}`
- choose the ABI branch using `torch.compiled_with_cxx11_abi()` unless a
  benchmark override is set
- prepend `ATB_HOME_PATH/lib`, examples, and tests into `LD_LIBRARY_PATH`
- prepend `ATB_HOME_PATH/bin` into `PATH`
- set the standard ATB/LCCL env defaults from `nnal/atb/set_env.sh`
- perform this setup before importing `mllm_crl.train`, so Ray/vLLM child
  processes inherit the corrected runtime environment

This rule comes from a fresh remote inspection of
`.../verl/workers/config/optimizer.py`, whose `build_optimizer(...)` already
supports `importlib`-based optimizer loading.

### Papers

- `papers/osft-2504.07097.pdf`
- `papers/splitlora-2505.22370.pdf`
- `papers/ewc-1612.00796.pdf`
- `papers/redo-2302.12902.pdf`
- `papers/fire-2602.08040.pdf`
- `papers/muon-moonlight-2502.16982.pdf`
- `papers/prompt-replay-2603.21177.pdf`

### Code

- `code/osft-mini_trainer/`
- `code/splitlora-official/`
- `code/ewc-reference/`
- `code/redo-official/`
- `code/fire-official/`
- `code/muon-official/`
- `code/muon-moonlight/`
- `code/prompt-replay-official/`
