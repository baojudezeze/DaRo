#!/usr/bin/env bash
# Merge Qwen-Image-Lightning 8-step V2.0 LoRA into Qwen/Qwen-Image and write the Lightning scheduler.
#
# Environment overrides:
#   BASE_MODEL_DIR, LORA_DIR, LORA_FILE, MERGED_MODEL_DIR, VERIFY (0 | 1), PY
# Extra CLI flags are forwarded directly to prepare_base_model.py.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CODE_DIR=$(cd "${SCRIPT_DIR}/.." && pwd)
PY=${PY:-python3}

BASE_MODEL_DIR=${BASE_MODEL_DIR:-./Qwen-Image}
LORA_DIR=${LORA_DIR:-./Qwen-Image-Lightning}
MERGED_MODEL_DIR=${MERGED_MODEL_DIR:-./Qwen-Image-Combined}

EXTRA=()
if [[ -n "${LORA_FILE:-}" ]]; then EXTRA+=(--lora-file "${LORA_FILE}"); fi
if [[ "${VERIFY:-0}" == "1" ]]; then EXTRA+=(--verify); fi

echo "python=$(command -v "${PY}")  base=${BASE_MODEL_DIR}  merged=${MERGED_MODEL_DIR}"
exec "${PY}" "${CODE_DIR}/prepare_base_model.py" \
    --model-dir "${BASE_MODEL_DIR}" \
    --lora-dir "${LORA_DIR}" \
    --merged-model-dir "${MERGED_MODEL_DIR}" \
    ${EXTRA[@]+"${EXTRA[@]}"} "$@"
