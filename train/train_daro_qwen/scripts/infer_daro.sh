#!/usr/bin/env bash
# Inference launcher for trained Qwen-Image-DaRo checkpoints.
# Automatically uses all available GPUs (or GPUS / CUDA_VISIBLE_DEVICES if set).
#
# Environment overrides:
#   MODEL_DIR, CHECKPOINT, TRAIN_DIR, OUTPUT_DIR, IMAGE_SIZE, STEPS, SEED, GPUS, PY, TORCHRUN
# Extra CLI flags (e.g. --prompt "..." or --prompts-file prompts.txt) are forwarded to infer_daro.py.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CODE_DIR=$(cd "${SCRIPT_DIR}/.." && pwd)
PY=${PY:-python3}
TORCHRUN=${TORCHRUN:-torchrun}

MODEL_DIR=${MODEL_DIR:-./Qwen-Image-Combined}
CHECKPOINT=${CHECKPOINT:-}
TRAIN_DIR=${TRAIN_DIR:-}
OUTPUT_DIR=${OUTPUT_DIR:-./outputs/infer_daro}
IMAGE_SIZE=${IMAGE_SIZE:-1328x1328}
STEPS=${STEPS:-8}
SEED=${SEED:-42}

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

EXTRA=()
if [[ -n "${CHECKPOINT}" ]]; then EXTRA+=(--checkpoint "${CHECKPOINT}"); fi
if [[ -n "${TRAIN_DIR}" ]]; then EXTRA+=(--train-dir "${TRAIN_DIR}"); fi

echo "gpus=${GPUS} (${NUM_GPUS})  model=${MODEL_DIR}  checkpoint=${CHECKPOINT:-<base>}"
export CUDA_VISIBLE_DEVICES="${GPUS}"
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export TOKENIZERS_PARALLELISM=false

if (( NUM_GPUS > 1 )); then
    exec "${TORCHRUN}" --standalone --nproc_per_node="${NUM_GPUS}" \
        "${CODE_DIR}/infer_daro.py" \
        --model-dir "${MODEL_DIR}" \
        --output-dir "${OUTPUT_DIR}" \
        --image-size "${IMAGE_SIZE}" \
        --steps "${STEPS}" \
        --seed "${SEED}" \
        ${EXTRA[@]+"${EXTRA[@]}"} "$@"
else
    exec "${PY}" "${CODE_DIR}/infer_daro.py" \
        --model-dir "${MODEL_DIR}" \
        --output-dir "${OUTPUT_DIR}" \
        --image-size "${IMAGE_SIZE}" \
        --steps "${STEPS}" \
        --seed "${SEED}" \
        ${EXTRA[@]+"${EXTRA[@]}"} "$@"
fi
