#!/usr/bin/env bash
set -euo pipefail

WORKSPACE_ROOT="${WORKSPACE_ROOT:-/root/Downloads/projects/crl-benchmark-workspace}"
CRG_ROOT="${CRG_ROOT:-${WORKSPACE_ROOT}/continual-reasoning-gym}"
VERL_ROOT="${VERL_ROOT:-${WORKSPACE_ROOT}/verl}"
INPUT_JSONL="${INPUT_JSONL:-${WORKSPACE_ROOT}/external-data/VisuLogic-Train/visulogic_train_qwen.jsonl}"
IMAGE_ROOT="${IMAGE_ROOT:-${WORKSPACE_ROOT}/external-data/VisuLogic-Train/images}"
IMAGE_URI_ROOT="${IMAGE_URI_ROOT:-file://${WORKSPACE_ROOT}/external-data/VisuLogic-Train/images}"
MODEL_PATH="${MODEL_PATH:-${WORKSPACE_ROOT}/models/Qwen2.5-VL-7B-Instruct}"
RUN_ROOT="${RUN_ROOT:-${WORKSPACE_ROOT}/runs/vlm_verl/visulogic_verl_multitask_npu}"
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d-%H%M%S)}"
DATA_ROOT="${DATA_ROOT:-${RUN_ROOT}/data}"
RESULT_ROOT="${RESULT_ROOT:-${RUN_ROOT}/results/qwen2_5vl7b_${RUN_TAG}}"
TIKTOKEN_ENCODINGS_BASE="${TIKTOKEN_ENCODINGS_BASE:-${RUN_ROOT}/tiktoken_cache}"
ASCEND_VISIBLE_DEVICES="${ASCEND_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
N_GPUS_PER_NODE="${N_GPUS_PER_NODE:-8}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-128}"
VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-128}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-32}"
PPO_MICRO_BATCH_SIZE_PER_GPU="${PPO_MICRO_BATCH_SIZE_PER_GPU:-2}"
ROLLOUT_N="${ROLLOUT_N:-5}"
ROLLOUT_TENSOR_MODEL_PARALLEL_SIZE="${ROLLOUT_TENSOR_MODEL_PARALLEL_SIZE:-4}"
ROLLOUT_GPU_MEMORY_UTILIZATION="${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.5}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-1}"
SAVE_FREQ="${SAVE_FREQ:-10}"
TEST_FREQ="${TEST_FREQ:-10}"
if [[ -z "${PYTHON_BIN+x}" ]]; then
  if [[ -x "${CRG_ROOT}/.venv/bin/python" ]]; then
    PYTHON_BIN="${CRG_ROOT}/.venv/bin/python"
  else
    PYTHON_BIN="python3"
  fi
fi

PRINT_COMMAND=0
CHECK_READY=0
PREPARE_DATA=0
SMOKE=0
FOREGROUND=0
ALLOW_BUSY_NPU=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --print-command)
      PRINT_COMMAND=1
      shift
      ;;
    --check-ready)
      CHECK_READY=1
      shift
      ;;
    --prepare-data)
      PREPARE_DATA=1
      shift
      ;;
    --smoke)
      SMOKE=1
      shift
      ;;
    --foreground)
      FOREGROUND=1
      shift
      ;;
    --allow-busy-npu)
      ALLOW_BUSY_NPU=1
      shift
      ;;
    --run-tag)
      RUN_TAG="$2"
      RESULT_ROOT="${RUN_ROOT}/results/qwen2_5vl7b_${RUN_TAG}"
      shift 2
      ;;
    --run-root)
      RUN_ROOT="$2"
      DATA_ROOT="${RUN_ROOT}/data"
      RESULT_ROOT="${RUN_ROOT}/results/qwen2_5vl7b_${RUN_TAG}"
      shift 2
      ;;
    *)
      echo "unknown arg: $1" >&2
      exit 2
      ;;
  esac
done

if [[ "$SMOKE" == 1 ]]; then
  TRAIN_BATCH_SIZE=8
  VAL_BATCH_SIZE=8
  PPO_MINI_BATCH_SIZE=8
  PPO_MICRO_BATCH_SIZE_PER_GPU=1
  ROLLOUT_N=2
  SAVE_FREQ=1
  TEST_FREQ=1
fi

source_ascend_env() {
  set +u
  if [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
    # shellcheck disable=SC1091
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
  fi
  if [[ -f /usr/local/Ascend/nnal/atb/set_env.sh ]]; then
    # shellcheck disable=SC1091
    source /usr/local/Ascend/nnal/atb/set_env.sh
  fi
  set -u
  export USE_OPTIMIZED_MODEL="${USE_OPTIMIZED_MODEL:-0}"
  export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
  export ASCEND_RT_VISIBLE_DEVICES="$ASCEND_VISIBLE_DEVICES"
  export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-61000-61050}"
  export TIKTOKEN_ENCODINGS_BASE="$TIKTOKEN_ENCODINGS_BASE"
}

bootstrap_harmony_cache() {
  mkdir -p "$TIKTOKEN_ENCODINGS_BASE"
  PYTHONPATH="${CRG_ROOT}:${VERL_ROOT}:${PYTHONPATH:-}" "$PYTHON_BIN" - <<PY
from continual_reasoning_gym.integration.harmony_bootstrap import ensure_harmony_runtime_ready
cache_dir = ensure_harmony_runtime_ready("$TIKTOKEN_ENCODINGS_BASE")
print(f"OK harmony_cache={cache_dir}")
PY
}

require_path() {
  local path="$1"
  if [[ ! -e "$path" ]]; then
    echo "missing required path: $path" >&2
    return 1
  fi
}

check_import() {
  local module="$1"
  PYTHONPATH="${CRG_ROOT}:${VERL_ROOT}:${PYTHONPATH:-}" "$PYTHON_BIN" - <<PY
import importlib
importlib.import_module("$module")
print("OK $module")
PY
}

run_prepare_data() {
  source_ascend_env
  mkdir -p "$DATA_ROOT"
  PYTHONPATH="${CRG_ROOT}:${VERL_ROOT}:${PYTHONPATH:-}" \
    "$PYTHON_BIN" "$CRG_ROOT/tools/prepare/prepare_visulogic_verl_dataset.py" \
      --input-jsonl "$INPUT_JSONL" \
      --image-root "$IMAGE_ROOT" \
      --image-uri-root "$IMAGE_URI_ROOT" \
      --out-dir "$DATA_ROOT" \
      --val-ratio 0.02 \
      --seed 20260430
}

check_ready() {
  source_ascend_env
  require_path "$CRG_ROOT"
  require_path "$VERL_ROOT"
  require_path "$INPUT_JSONL"
  require_path "$IMAGE_ROOT"
  require_path "$MODEL_PATH/config.json"
  PYTHONPATH="${CRG_ROOT}:${VERL_ROOT}:${PYTHONPATH:-}" \
    "$PYTHON_BIN" "$CRG_ROOT/tools/prepare/prepare_visulogic_verl_dataset.py" \
      --self-test >/tmp/visulogic_verl_npu_self_test.json
  bootstrap_harmony_cache
  check_import datasets
  check_import pyarrow
  check_import qwen_vl_utils
  check_import torch_npu
  check_import verl.trainer.main_ppo
  if command -v npu-smi >/dev/null 2>&1; then
    npu-smi info | sed -n '1,80p'
    if [[ "$ALLOW_BUSY_NPU" != 1 ]] && npu-smi info | grep -q 'Process id'; then
      if ! npu-smi info | grep -q 'No running processes found'; then
        echo 'NPU appears busy; pass --allow-busy-npu to override' >&2
        return 1
      fi
    fi
  fi
}

smoke_overrides() {
  if [[ "$SMOKE" == 1 ]]; then
    cat <<'EOF'
 \
  data.train_max_samples=8 \
  data.val_max_samples=8 \
  trainer.total_training_steps=1
EOF
  fi
}

build_command() {
  cat <<EOF
source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1 || true
source /usr/local/Ascend/nnal/atb/set_env.sh >/dev/null 2>&1 || true
export USE_OPTIMIZED_MODEL="\${USE_OPTIMIZED_MODEL:-0}"
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export ASCEND_RT_VISIBLE_DEVICES="$ASCEND_VISIBLE_DEVICES"
export HCCL_NPU_SOCKET_PORT_RANGE="\${HCCL_NPU_SOCKET_PORT_RANGE:-61000-61050}"
export TIKTOKEN_ENCODINGS_BASE="$TIKTOKEN_ENCODINGS_BASE"
cd "$VERL_ROOT"
PYTHONPATH="$CRG_ROOT:$VERL_ROOT:\${PYTHONPATH:-}" "$PYTHON_BIN" -m verl.trainer.main_ppo \\
  algorithm.adv_estimator=grpo \\
  data.train_files="$DATA_ROOT/train.parquet" \\
  data.val_files="$DATA_ROOT/val.parquet" \\
  data.train_batch_size=$TRAIN_BATCH_SIZE \\
  data.val_batch_size=$VAL_BATCH_SIZE \\
  data.train_max_samples=-1 \\
  data.val_max_samples=-1 \\
  data.max_prompt_length=1024 \\
  data.max_response_length=3000 \\
  data.filter_overlong_prompts=True \\
  data.truncation=error \\
  data.image_key=images \\
  data.return_multi_modal_inputs=True \\
  data.dataloader_num_workers=0 \\
  custom_reward_function.path="$CRG_ROOT/continual_reasoning_gym/integration/vlm_verl_reward.py" \\
  custom_reward_function.name=compute_score \\
  actor_rollout_ref.model.path="$MODEL_PATH" \\
  actor_rollout_ref.model.use_remove_padding=True \\
  actor_rollout_ref.model.enable_gradient_checkpointing=True \\
  actor_rollout_ref.actor.optim.lr=1e-6 \\
  actor_rollout_ref.actor.ppo_mini_batch_size=$PPO_MINI_BATCH_SIZE \\
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$PPO_MICRO_BATCH_SIZE_PER_GPU \\
  actor_rollout_ref.actor.use_kl_loss=False \\
  actor_rollout_ref.actor.use_torch_compile=False \\
  actor_rollout_ref.actor.fsdp_config.param_offload=False \\
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \\
  actor_rollout_ref.rollout.name=vllm \\
  actor_rollout_ref.rollout.tensor_model_parallel_size=$ROLLOUT_TENSOR_MODEL_PARALLEL_SIZE \\
  actor_rollout_ref.rollout.gpu_memory_utilization=$ROLLOUT_GPU_MEMORY_UTILIZATION \\
  actor_rollout_ref.rollout.n=$ROLLOUT_N \\
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \\
  actor_rollout_ref.rollout.enable_chunked_prefill=False \\
  actor_rollout_ref.rollout.enforce_eager=True \\
  actor_rollout_ref.rollout.free_cache_engine=True \\
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \\
  actor_rollout_ref.ref.fsdp_config.param_offload=True \\
  algorithm.use_kl_in_reward=False \\
  trainer.logger=console \\
  trainer.project_name=crl_benchmark_vlm \\
  trainer.experiment_name=vlm_vanilla_multitask_verl_npu \\
  trainer.device=npu \\
  trainer.n_gpus_per_node=$N_GPUS_PER_NODE \\
  trainer.nnodes=1 \\
  trainer.save_freq=$SAVE_FREQ \\
  trainer.test_freq=$TEST_FREQ \\
  trainer.total_epochs=$TOTAL_EPOCHS \\
  ++ray_kwargs.ray_init.runtime_env.env_vars.TIKTOKEN_ENCODINGS_BASE="$TIKTOKEN_ENCODINGS_BASE" \
  ++ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH="$CRG_ROOT:$VERL_ROOT:${PYTHONPATH:-}" \
  ++ray_kwargs.ray_init.runtime_env.env_vars.LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}" \
  ++ray_kwargs.ray_init.runtime_env.env_vars.PATH="${PATH:-}" \
  ++ray_kwargs.ray_init.runtime_env.env_vars.ASCEND_HOME_PATH="${ASCEND_HOME_PATH:-}" \
  ++ray_kwargs.ray_init.runtime_env.env_vars.ASCEND_OPP_PATH="${ASCEND_OPP_PATH:-}" \
  ++ray_kwargs.ray_init.runtime_env.env_vars.ATB_HOME_PATH="${ATB_HOME_PATH:-}" \
  trainer.default_local_dir="$RESULT_ROOT"$(smoke_overrides)
EOF
}

if [[ "$CHECK_READY" == 1 ]]; then
  check_ready
fi
if [[ "$PREPARE_DATA" == 1 ]]; then
  run_prepare_data
fi
if [[ "$PRINT_COMMAND" != 1 ]]; then
  bootstrap_harmony_cache
fi
COMMAND="$(build_command)"
if [[ "$PRINT_COMMAND" == 1 ]]; then
  printf '%s\n' "$COMMAND"
  exit 0
fi
if [[ "$FOREGROUND" != 1 ]]; then
  echo 'refusing to launch without --foreground; use --print-command for dry-run' >&2
  exit 2
fi
bash -lc "$COMMAND"
