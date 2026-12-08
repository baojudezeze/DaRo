#!/usr/bin/env bash
# DaRo post-training launcher for HunyuanImage-3.0-Instruct-Distil.
#
# Automatically detects all available GPUs on the machine and splits them into complete
# model copies (e.g. 2 copies x 4 GPUs on 8x80GB H100, 1 copy x 4 GPUs on 4x80GB,
# or 2 copies x 3 GPUs on 6x96GB H20).
#
# Key environment overrides:
#   MODEL_DIR, DATA_JSONL, OUTPUT_DIR, DINO_MODEL, ROLLOUT_MODE (1x1 | 4x1 | 4x4, default: 1x1)
#   GPUS, GPUS_PER_COPY, MAX_MEMORY_GIB, MAX_TRAIN_STEPS, LR, CHECKPOINT_STEPS, SAVE_TRAINING_STATE
#   BENCHMARK_DIR, BENCHMARK_EVERY, BENCHMARK_SAMPLES, MAX_RESTARTS, MASTER_PORT, PY
# Extra CLI flags are forwarded directly to train_daro_hy.py.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CODE_DIR=$(cd "${SCRIPT_DIR}/.." && pwd)
PY=${PY:-python3}

MODEL_DIR=${MODEL_DIR:-./HunyuanImage-3-Instruct-Distil}
OUTPUT_DIR=${OUTPUT_DIR:-./outputs/daro_hy}
DATA_JSONL=${DATA_JSONL:-./data/train.jsonl}
read -r -a DATA_JSONLS <<< "${DATA_JSONL}"
DINO_MODEL=${DINO_MODEL:-facebook/dinov2-base}
ROLLOUT_MODE=${ROLLOUT_MODE:-1x1}
BENCHMARK_DIR=${BENCHMARK_DIR:-}
BENCHMARK_EVERY=${BENCHMARK_EVERY:-0}
MAX_RESTARTS=${MAX_RESTARTS:-3}
PORT=${MASTER_PORT:-29531}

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

# ---- auto-compute per-GPU weight budget & GPUs per model copy ------------------------------------
if [[ -z ${MAX_MEMORY_GIB:-} ]]; then
    if command -v nvidia-smi >/dev/null 2>&1; then
        MEM_MIB=$(nvidia-smi --id="${GPU_LIST[0]}" --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
        GPU_MEM_GIB=$(( (MEM_MIB + 512) / 1024 ))
        MAX_MEMORY_GIB=$(( GPU_MEM_GIB - 30 ))
        if (( MAX_MEMORY_GIB < 20 )); then MAX_MEMORY_GIB=20; fi
    else
        MAX_MEMORY_GIB=50
    fi
fi

if [[ -z ${GPUS_PER_COPY:-} ]]; then
    # One bf16 copy of HunyuanImage-3.0-Instruct-Distil is ~165 GiB.
    MIN_GPUS=$(( (165 + MAX_MEMORY_GIB - 1) / MAX_MEMORY_GIB ))
    if (( NUM_GPUS < MIN_GPUS )); then
        echo "Detected ${NUM_GPUS} GPU(s) with MAX_MEMORY_GIB=${MAX_MEMORY_GIB}, but one model copy needs at least ${MIN_GPUS} GPUs." >&2
        echo "Override GPUS_PER_COPY / MAX_MEMORY_GIB if you have higher-memory GPUs." >&2
        exit 1
    fi
    GPUS_PER_COPY=${NUM_GPUS}
    for (( d = MIN_GPUS; d <= NUM_GPUS; d++ )); do
        if (( NUM_GPUS % d == 0 )); then
            GPUS_PER_COPY=${d}
            break
        fi
    done
fi

if [[ ! ${GPUS_PER_COPY} =~ ^[1-9][0-9]*$ ]] || (( NUM_GPUS % GPUS_PER_COPY != 0 )); then
    echo "GPUS=${GPUS} (${NUM_GPUS} GPUs) must divide evenly into groups of GPUS_PER_COPY=${GPUS_PER_COPY}" >&2
    exit 1
fi
COPIES=$(( NUM_GPUS / GPUS_PER_COPY ))

# ---- sanity checks -------------------------------------------------------------------------------
if [[ ! -f "${MODEL_DIR}/config.json" ]]; then
    echo "Missing ${MODEL_DIR}/config.json" >&2
    exit 1
fi
for _jsonl in "${DATA_JSONLS[@]}"; do
    if [[ ! -f "${_jsonl}" ]]; then
        echo "Missing training JSONL: ${_jsonl}" >&2
        exit 1
    fi
done
if [[ -d "${DINO_MODEL}" || "${DINO_MODEL}" == /* || "${DINO_MODEL}" == .* ]]; then
    if [[ ! -f "${DINO_MODEL}/config.json" ]]; then
        echo "Missing DINOv2 config.json at ${DINO_MODEL}" >&2
        exit 1
    fi
fi

EXTRA=()
if [[ "${SAVE_TRAINING_STATE:-0}" == "1" ]]; then EXTRA+=(--save-training-state); fi
if [[ -n "${BENCHMARK_DIR}" ]]; then EXTRA+=(--benchmark-dir "${BENCHMARK_DIR}"); fi
if [[ -n "${IMAGE_ROOT:-}" ]]; then EXTRA+=(--image-root "${IMAGE_ROOT}"); fi
if [[ -n "${IMAGE_CACHE_DIR:-}" ]]; then EXTRA+=(--image-cache-dir "${IMAGE_CACHE_DIR}"); fi

mkdir -p "${OUTPUT_DIR}"
echo "python=$(command -v "${PY}")  model=${MODEL_DIR}  out=${OUTPUT_DIR}"
echo "gpus=${GPUS}  copies=${COPIES} x ${GPUS_PER_COPY} GPUs  max_memory_gib=${MAX_MEMORY_GIB}  rollout_mode=${ROLLOUT_MODE}"
echo "data=${DATA_JSONLS[*]}  dino=${DINO_MODEL}"

attempt=0
PIDS=()
trap 'for pid in ${PIDS[@]+"${PIDS[@]}"}; do kill "${pid}" 2>/dev/null || true; done; wait; exit 1' INT TERM

while true; do
    PIDS=()
    for (( w = 0; w < COPIES; w++ )); do
        DEVS=$(IFS=,; echo "${GPU_LIST[*]:$(( w * GPUS_PER_COPY )):${GPUS_PER_COPY}}")
        CUDA_VISIBLE_DEVICES="${DEVS}" RANK="${w}" WORLD_SIZE="${COPIES}" LOCAL_RANK=0 \
        MASTER_ADDR=127.0.0.1 MASTER_PORT="${PORT}" \
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false \
            "${PY}" "${CODE_DIR}/train_daro_hy.py" \
            --model-dir "${MODEL_DIR}" \
            --output-dir "${OUTPUT_DIR}" \
            --data-jsonl "${DATA_JSONLS[@]}" \
            --dino-model "${DINO_MODEL}" \
            --rollout-mode "${ROLLOUT_MODE}" \
            --max-memory-gib "${MAX_MEMORY_GIB}" \
            --max-train-steps "${MAX_TRAIN_STEPS:-2000}" \
            --lr "${LR:-1e-6}" \
            --checkpointing-steps "${CHECKPOINT_STEPS:-100}" \
            --benchmark-every "${BENCHMARK_EVERY}" \
            --benchmark-samples "${BENCHMARK_SAMPLES:-50}" \
            ${EXTRA[@]+"${EXTRA[@]}"} "$@" >> "${OUTPUT_DIR}/output_w${w}.log" 2>&1 &
        PIDS+=($!)
        echo "copy ${w}: GPUs ${DEVS}  pid $!  log ${OUTPUT_DIR}/train-rank${w}.log"
    done

    STATUS=0
    while [[ -n ${PIDS[0]:-} ]]; do
        RUNNING=()
        for pid in "${PIDS[@]}"; do
            if kill -0 "${pid}" 2>/dev/null; then
                RUNNING+=("${pid}")
            elif ! wait "${pid}"; then
                STATUS=1
                break
            fi
        done
        if (( STATUS != 0 )); then break; fi
        PIDS=(${RUNNING[@]+"${RUNNING[@]}"})
        if [[ -n ${PIDS[0]:-} ]]; then sleep 1; fi
    done

    if (( STATUS == 0 )); then
        echo "training finished"
        exit 0
    fi
    echo "a worker failed (attempt ${attempt}): stopping remaining workers" >&2
    kill "${PIDS[@]}" 2>/dev/null || true
    wait "${PIDS[@]}" 2>/dev/null || true
    PIDS=()
    attempt=$(( attempt + 1 ))
    if (( attempt > MAX_RESTARTS )); then
        echo "giving up after ${MAX_RESTARTS} restarts" >&2
        exit 1
    fi
    PORT=$(( PORT + 1 ))
    echo "restarting (${attempt}/${MAX_RESTARTS}) in 60s from latest checkpoint, port ${PORT}" >&2
    sleep 60
done
