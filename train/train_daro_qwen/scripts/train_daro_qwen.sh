#!/usr/bin/env bash
# DaRo post-training launcher for Qwen-Image (Qwen-Image + Qwen-Image-Lightning 8-step V2.0).
#
# Automatically detects all available GPUs on the machine and launches torchrun + DeepSpeed
# (ZeRO-2 + CPU AdamW by default; set ZERO_CONFIG=configs/zero3.json for lower VRAM).
#
# Key environment overrides:
#   MODEL_DIR, DATA_JSONL, OUTPUT_DIR, DINO_MODEL, TEXT_CACHE (optional; omit for online encoding)
#   ROLLOUT_MODE (1x1 | 4x1 | 4x4, default: 1x1), CANVAS (native | bucket, default: native)
#   GPUS, ZERO_CONFIG, PROMPTS_PER_RANK, MAX_TRAIN_STEPS, LR, CHECKPOINT_STEPS, SAVE_TRAINING_STATE
#   BENCHMARK_DIR, BENCHMARK_EVERY, BENCHMARK_SAMPLES, MAX_RESTARTS, PY, TORCHRUN
# Extra CLI flags are forwarded directly to train_daro_qwen.py.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CODE_DIR=$(cd "${SCRIPT_DIR}/.." && pwd)
PY=${PY:-python3}
TORCHRUN=${TORCHRUN:-torchrun}

MODEL_DIR=${MODEL_DIR:-./Qwen-Image-Combined}
OUTPUT_DIR=${OUTPUT_DIR:-./outputs/daro_qwen}
DATA_JSONL=${DATA_JSONL:-./data/train.jsonl}
read -r -a DATA_JSONLS <<< "${DATA_JSONL}"
TEXT_CACHE=${TEXT_CACHE:-}
DINO_MODEL=${DINO_MODEL:-facebook/dinov2-base}
ROLLOUT_MODE=${ROLLOUT_MODE:-1x1}
CANVAS=${CANVAS:-native}
ZERO_CONFIG=${ZERO_CONFIG:-configs/zero2.json}
PROMPTS_PER_RANK=${PROMPTS_PER_RANK:-4}
BENCHMARK_DIR=${BENCHMARK_DIR:-}
BENCHMARK_EVERY=${BENCHMARK_EVERY:-0}
MAX_RESTARTS=${MAX_RESTARTS:-3}

# ---- auto-detect GPUs ----------------------------------------------------------------------------
if [[ -z ${GPUS:-} ]]; then
    if [[ -n ${CUDA_VISIBLE_DEVICES:-} ]]; then
        GPUS="${CUDA_VISIBLE_DEVICES}"
    elif command -v nvidia-smi >/dev/null 2>&1; then
        GPUS=$(nvidia-smi --query-gpu=index --format=csv,noheader | tr -d ' ' | paste -sd, -)
    else
        echo "Cannot detect GPUs (nvidia-smi not found); set GPUS=0,1,... explicitly" >&2
        exit 1
    fi
fi

IFS=',' read -r -a GPU_LIST <<< "${GPUS}"
NUM_GPUS=${#GPU_LIST[@]}
if (( NUM_GPUS < 1 )); then
    echo "No GPUs detected (GPUS=${GPUS})" >&2
    exit 1
fi

seen=,
for gpu in "${GPU_LIST[@]}"; do
    if [[ -z ${gpu} || ${seen} == *,"${gpu}",* ]]; then
        echo "Empty or duplicate GPU index in GPUS=${GPUS}" >&2
        exit 1
    fi
    seen+="${gpu},"
done

# ---- sanity checks -------------------------------------------------------------------------------
if [[ ! -f "${MODEL_DIR}/transformer/config.json" || ! -f "${MODEL_DIR}/scheduler/scheduler_config.json" ]]; then
    echo "MODEL_DIR=${MODEL_DIR} must contain transformer/ and scheduler/; build it first with:" >&2
    echo "  BASE_MODEL_DIR=/path/to/Qwen-Image MERGED_MODEL_DIR=${MODEL_DIR} bash scripts/prepare_base_model.sh" >&2
    exit 1
fi
for _jsonl in "${DATA_JSONLS[@]}"; do
    if [[ ! -f "${_jsonl}" ]]; then
        echo "Missing training JSONL: ${_jsonl}" >&2
        exit 1
    fi
done
if [[ -n "${TEXT_CACHE}" && ! -f "${TEXT_CACHE}/index.json" ]]; then
    echo "Missing text cache ${TEXT_CACHE}/index.json; build it with scripts/precompute_text.sh or leave TEXT_CACHE empty for online encoding" >&2
    exit 1
fi
if [[ -d "${DINO_MODEL}" || "${DINO_MODEL}" == /* || "${DINO_MODEL}" == .* ]]; then
    if [[ ! -f "${DINO_MODEL}/config.json" ]]; then
        echo "Missing DINOv2 config.json at ${DINO_MODEL}" >&2
        exit 1
    fi
fi

# Verify Lightning 8-step scheduler before torchrun (avoid restart loops on misconfigured base).
"${PY}" - "${CODE_DIR}" "${MODEL_DIR}" "${NUM_STEPS:-8}" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
from qwen_model import verify_merged_schedule
verify_merged_schedule(sys.argv[2], num_steps=int(sys.argv[3]))
PY

if [[ -f "${ZERO_CONFIG}" ]]; then
    DS_CFG="${ZERO_CONFIG}"
else
    DS_CFG="${CODE_DIR}/${ZERO_CONFIG}"
fi

EXTRA=()
if [[ -n "${TEXT_CACHE}" ]]; then EXTRA+=(--text-cache "${TEXT_CACHE}"); fi
if [[ -n "${TEXT_CACHE_MODEL_DIR:-}" ]]; then EXTRA+=(--text-cache-model-dir "${TEXT_CACHE_MODEL_DIR}"); fi
if [[ "${SAVE_TRAINING_STATE:-0}" == "1" ]]; then EXTRA+=(--save-training-state); fi
if [[ -n "${BENCHMARK_DIR}" ]]; then EXTRA+=(--benchmark-dir "${BENCHMARK_DIR}"); fi
if [[ -n "${IMAGE_ROOT:-}" ]]; then EXTRA+=(--image-root "${IMAGE_ROOT}"); fi
if [[ -n "${IMAGE_CACHE_DIR:-}" ]]; then EXTRA+=(--image-cache-dir "${IMAGE_CACHE_DIR}"); fi

mkdir -p "${OUTPUT_DIR}"
echo "torchrun=$(command -v "${TORCHRUN}")  model=${MODEL_DIR}  out=${OUTPUT_DIR}"
echo "gpus=${GPUS} (${NUM_GPUS} ranks)  deepspeed=${DS_CFG}  rollout_mode=${ROLLOUT_MODE}  canvas=${CANVAS}"
echo "prompts_per_rank=${PROMPTS_PER_RANK}  pairs_per_update=$((PROMPTS_PER_RANK * NUM_GPUS))  text_cache=${TEXT_CACHE:-<online>}"
echo "data=${DATA_JSONLS[*]}  dino=${DINO_MODEL}"

export CUDA_VISIBLE_DEVICES="${GPUS}"
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export TOKENIZERS_PARALLELISM=false

exec "${TORCHRUN}" --standalone --nproc_per_node="${NUM_GPUS}" \
    --max-restarts="${MAX_RESTARTS}" \
    "${CODE_DIR}/train_daro_qwen.py" \
    --model-dir "${MODEL_DIR}" \
    --output-dir "${OUTPUT_DIR}" \
    --data-jsonl "${DATA_JSONLS[@]}" \
    --dino-model "${DINO_MODEL}" \
    --rollout-mode "${ROLLOUT_MODE}" \
    --canvas "${CANVAS}" \
    --deepspeed-config "${DS_CFG}" \
    --prompts-per-rank "${PROMPTS_PER_RANK}" \
    --max-train-steps "${MAX_TRAIN_STEPS:-2000}" \
    --lr "${LR:-1e-6}" \
    --checkpointing-steps "${CHECKPOINT_STEPS:-100}" \
    --benchmark-every "${BENCHMARK_EVERY}" \
    --benchmark-samples "${BENCHMARK_SAMPLES:-50}" \
    ${EXTRA[@]+"${EXTRA[@]}"} "$@"
