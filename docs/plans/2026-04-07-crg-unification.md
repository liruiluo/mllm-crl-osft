# Continual Reasoning Gym Unification Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a unified Continual Reasoning Gym codebase on top of `mllm-crl` without modifying upstream `mllm_crl/`, while integrating OSFT and SplitLoRA snapshots and standardizing baselines, metrics, and experiment outputs.

**Architecture:** Keep `mllm_crl/` as the upstream substrate, add a new `continual_reasoning_gym/` package for the benchmark layer, and use worktree snapshots to port method-specific code. Metrics and method catalog live in the new package; method implementations are migrated in small, verifiable steps.

**Tech Stack:** Python 3.11, Hydra, verl, Reasoning Gym, git worktree.

---

### Task 1: Build the benchmark-layer package

**Files:**
- Create: `continual_reasoning_gym/__init__.py`
- Create: `continual_reasoning_gym/base_probes.py`
- Create: `continual_reasoning_gym/methods.py`
- Create: `continual_reasoning_gym/metrics.py`
- Create: `continual_reasoning_gym/protocol.py`
- Create: `continual_reasoning_gym/results.py`
- Modify: `pyproject.toml`

- [ ] Add the new package without changing `mllm_crl/`
- [ ] Register the baseline families and methods
- [ ] Implement standard CL metrics and base-capability forgetting
- [ ] Verify imports from the new package succeed

### Task 2: Rewrite repo-facing docs for the new base strategy

**Files:**
- Modify: `README.md`
- Create: `docs/architecture.zh-CN.md`

- [ ] Rewrite README around `mllm-crl` as immutable substrate
- [ ] Document the worktree import workflow for OSFT and SplitLoRA
- [ ] Document the method list and standard metrics

### Task 3: Port snapshot code into reusable integrations

**Files:**
- Source reference: `../continual-reasoning-gym-port-osft/`
- Source reference: `../continual-reasoning-gym-port-splitlora/`
- Target: new integration files on `crg/main`

- [ ] Extract OSFT-specific reusable runner/eval logic
- [ ] Extract SplitLoRA-specific reusable runner/eval logic
- [ ] Keep upstream `mllm_crl/` untouched

### Task 4: Prepare first unified result path

**Files:**
- Create: `scripts/compute_crg_metrics.py`
- Create/Modify: result normalization files under benchmark package

- [ ] Normalize existing OSFT / SplitLoRA outputs into one result schema
- [ ] Compute unified `R_{i,i}`, `ACC`, `BWT`, `FWT`, `F_i^{base}`
- [ ] Produce the first comparable summary JSON

### Task 5: Update skill

**Files:**
- Modify: `/home/leadtek/myagent/skills/llm-rlvr-benchmark/SKILL.md`

- [ ] Add the `mllm-crl as immutable substrate` rule
- [ ] Add the `worktree snapshot import` workflow
- [ ] Add the baseline and metric defaults now fixed for Continual Reasoning Gym
