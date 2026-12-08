#!/usr/bin/env bash
# Inference launcher for trained HunyuanImage-3.0-Instruct-Distil-DaRo checkpoints.
# Automatically uses all available GPUs (or GPUS / CUDA_VISIBLE_DEVICES if set).
#
# Environment overrides:
#   MODEL_DIR, CHECKPOINT, OUTPUT_DIR, IMAGE_SIZE, STEPS, SEED, SYSTEM_PROMPT, GPUS, MAX_MEMORY_GIB, PY
# Extra CLI flags (e.g. --prompt "..." or --prompts-file prompts.txt) are forwarded to infer_daro.py.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CODE_DIR=$(cd "${SCRIPT_DIR}/.." && pwd)
PY=${PY:-python3}

MODEL_DIR=${MODEL_DIR:-./HunyuanImage-3-Instruct-Distil}
CHECKPOINT=${CHECKPOINT:-}
OUTPUT_DIR=${OUTPUT_DIR:-./outputs/infer_daro}
IMAGE_SIZE=${IMAGE_SIZE:-1024x1024}
STEPS=${STEPS:-8}
SEED=${SEED:-42}
SYSTEM_PROMPT=${SYSTEM_PROMPT:-None}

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
if [[ -z ${MAX_MEMORY_GIB:-} ]]; then
    if command -v nvidia-smi >/dev/null 2>&1; then
        MEM_MIB=$(nvidia-smi --id="${GPU_LIST[0]}" --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
        GPU_MEM_GIB=$(( (MEM_MIB + 512) / 1024 ))
        MAX_MEMORY_GIB=$(( GPU_MEM_GIB - 10 ))
        if (( MAX_MEMORY_GIB < 20 )); then MAX_MEMORY_GIB=20; fi
    else
        MAX_MEMORY_GIB=70
    fi
fi

EXTRA=()
if [[ -n "${CHECKPOINT}" ]]; then EXTRA+=(--checkpoint "${CHECKPOINT}"); fi

echo "python=$(command -v "${PY}")  gpus=${GPUS}  model=${MODEL_DIR}  checkpoint=${CHECKPOINT:-<base>}"
CUDA_VISIBLE_DEVICES="${GPUS}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false \
    "${PY}" "${CODE_DIR}/infer_daro.py" \
    --model-dir "${MODEL_DIR}" \
    --output-dir "${OUTPUT_DIR}" \
    --image-size "${IMAGE_SIZE}" \
    --steps "${STEPS}" \
    --seed "${SEED}" \
    --system-prompt "${SYSTEM_PROMPT}" \
    --max-memory-gib "${MAX_MEMORY_GIB}" \
    ${EXTRA[@]+"${EXTRA[@]}"} "$@"
