#!/usr/bin/env bash
# Optional offline Qwen2.5-VL prompt embedding cache builder (saves ~17 GiB VRAM per training GPU).
#
# Environment overrides:
#   MODEL_DIR, DATA_JSONL, TEXT_CACHE, IMAGE_ROOT, BENCHMARK_DIR, ROLLOUT_MODE, LIMIT, BATCH_SIZE, PY
# Extra CLI flags are forwarded directly to precompute_text_embeds.py.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CODE_DIR=$(cd "${SCRIPT_DIR}/.." && pwd)
PY=${PY:-python3}

MODEL_DIR=${MODEL_DIR:-./Qwen-Image-Combined}
DATA_JSONL=${DATA_JSONL:-./data/train.jsonl}
read -r -a DATA_JSONLS <<< "${DATA_JSONL}"
TEXT_CACHE=${TEXT_CACHE:-./data/text_cache_qwen}
ROLLOUT_MODE=${ROLLOUT_MODE:-1x1}

EXTRA=()
if [[ -n "${IMAGE_ROOT:-}" ]]; then EXTRA+=(--image-root "${IMAGE_ROOT}"); fi
if [[ -n "${BENCHMARK_DIR:-}" ]]; then EXTRA+=(--benchmark-dir "${BENCHMARK_DIR}"); fi
if [[ -n "${LIMIT:-}" ]]; then EXTRA+=(--limit "${LIMIT}"); fi

echo "python=$(command -v "${PY}")  model=${MODEL_DIR}  cache=${TEXT_CACHE}"
exec "${PY}" "${CODE_DIR}/precompute_text_embeds.py" \
    --model-dir "${MODEL_DIR}" \
    --data-jsonl "${DATA_JSONLS[@]}" \
    --cache-dir "${TEXT_CACHE}" \
    --rollout-mode "${ROLLOUT_MODE}" \
    --batch-size "${BATCH_SIZE:-8}" \
    --publish-every "${PUBLISH_EVERY:-500}" \
    ${EXTRA[@]+"${EXTRA[@]}"} "$@"
