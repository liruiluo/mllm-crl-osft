#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="${WORKSPACE_ROOT:-/root/Downloads/projects/crl-benchmark-workspace}"
INPUT_JSONL="${INPUT_JSONL:-${WORKSPACE_ROOT}/external-data/VisuLogic-Train/derived/visulogic_train_qwen_tagged_heuristic_v1.jsonl}"
STAGE_ID="${STAGE_ID:-quantitative_reasoning}"
STAGE_TAG="${STAGE_TAG:-Quantitative Reasoning}"
RUN_ROOT="${RUN_ROOT:-${WORKSPACE_ROOT}/runs/vlm_verl/visulogic_verl_singletask_npu/${STAGE_ID}}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-vlm_vanilla_singletask_${STAGE_ID}_verl_npu}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-999}"
INPUT_JSONL="$INPUT_JSONL" \
BASELINE_KIND="vanilla-singletask" \
TAXONOMY="VLM vanilla-singletask" \
INCLUDE_TAGS="${STAGE_TAG}" \
RUN_ROOT="$RUN_ROOT" \
EXPERIMENT_NAME="$EXPERIMENT_NAME" \
TOTAL_EPOCHS="$TOTAL_EPOCHS" \
"$SCRIPT_DIR/run_visulogic_verl_vanilla_multitask_8npu.sh" "$@"
