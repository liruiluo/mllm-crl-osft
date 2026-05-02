#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="${WORKSPACE_ROOT:-/root/Downloads/projects/crl-benchmark-workspace}"
INPUT_JSONL="${INPUT_JSONL:-${WORKSPACE_ROOT}/external-data/VisuLogic-Train/derived/visulogic_train_qwen_tagged_heuristic_v1.jsonl}"
RUN_ROOT="${RUN_ROOT:-${WORKSPACE_ROOT}/runs/vlm_verl/visulogic_verl_crl_npu}"
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d-%H%M%S)}"
STAGE_IDS="${STAGE_IDS:-quantitative_reasoning|spatial_reasoning|positional_reasoning}"
STAGE_TAGS="${STAGE_TAGS:-Quantitative Reasoning|Spatial Reasoning|Positional Reasoning}"
STEPS_PER_STAGE="${STEPS_PER_STAGE:-80}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-999}"
PRINT_COMMAND=0
FOREGROUND=0
PASSTHROUGH=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --print-command)
      PRINT_COMMAND=1
      PASSTHROUGH+=("$1")
      shift
      ;;
    --foreground)
      FOREGROUND=1
      PASSTHROUGH+=("$1")
      shift
      ;;
    --run-root)
      RUN_ROOT="$2"
      shift 2
      ;;
    --run-tag)
      RUN_TAG="$2"
      shift 2
      ;;
    --steps-per-stage)
      STEPS_PER_STAGE="$2"
      shift 2
      ;;
    *)
      PASSTHROUGH+=("$1")
      shift
      ;;
  esac
done

IFS='|' read -r -a stage_ids <<< "$STAGE_IDS"
IFS='|' read -r -a stage_tags <<< "$STAGE_TAGS"
if [[ "${#stage_ids[@]}" -ne "${#stage_tags[@]}" ]]; then
  echo 'STAGE_IDS and STAGE_TAGS must have the same | separated length' >&2
  exit 2
fi

prev_ckpt=''
for idx in "${!stage_ids[@]}"; do
  stage_num=$((idx + 1))
  stage_id="${stage_ids[$idx]}"
  stage_tag="${stage_tags[$idx]}"
  total_steps=$((stage_num * STEPS_PER_STAGE))
  stage_root="${RUN_ROOT}/stage_${stage_num}_${stage_id}"
  stage_result_root="${stage_root}/results/qwen2_5vl7b_${RUN_TAG}"
  args=(
    --run-root "$stage_root"
    --run-tag "$RUN_TAG"
    --include-tag "$stage_tag"
    --baseline-kind vanilla-crl
    --taxonomy 'VLM vanilla-crl'
    --experiment-name "vlm_vanilla_crl_stage${stage_num}_${stage_id}_verl_npu"
    --total-training-steps "$total_steps"
  )
  if [[ -n "$prev_ckpt" ]]; then
    args+=(--resume-from-path "$prev_ckpt")
  else
    args+=(--resume-mode disable)
  fi
  INPUT_JSONL="$INPUT_JSONL" BASELINE_KIND=vanilla-crl TOTAL_EPOCHS="$TOTAL_EPOCHS" "$SCRIPT_DIR/run_visulogic_verl_vanilla_multitask_8npu.sh" "${args[@]}" "${PASSTHROUGH[@]}"
  # VERL's global step counter is cumulative across resumed stages.
  # Stage 2 should therefore expect global_step_160 when STEPS_PER_STAGE=80,
  # not a second global_step_80.  Keeping this cumulative also makes
  # resume/next-stage handoff match trainer.total_training_steps.
  prev_ckpt="${stage_result_root}/global_step_${total_steps}"
  if [[ "$PRINT_COMMAND" != 1 && "$FOREGROUND" == 1 && ! -d "$prev_ckpt" ]]; then
    echo "expected checkpoint missing after stage ${stage_num}: $prev_ckpt" >&2
    exit 1
  fi
done
