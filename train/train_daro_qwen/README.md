# Qwen-Image DaRo Training

Minimal training and inference codebase for post-training **Qwen-Image** (with the **Qwen-Image-Lightning** 8-step V2.0 distilled base) using **DaRo** (*Data-aligned Rollout Distribution Matching*).

## Quick Start

### 1. Prepare Base Model (Qwen-Image + Qwen-Image-Lightning)

Download [Qwen/Qwen-Image](https://huggingface.co/Qwen/Qwen-Image), then run `scripts/prepare_base_model.sh` to download `Qwen-Image-Lightning-8steps-V2.0.safetensors` from [lightx2v/Qwen-Image-Lightning](https://huggingface.co/lightx2v/Qwen-Image-Lightning), fold the LoRA into the transformer, and configure the official 8-step Lightning Euler scheduler (`shift = 3`, `shift_terminal = None`, `CFG = 1.0`):

```bash
huggingface-cli download Qwen/Qwen-Image --local-dir ./Qwen-Image

cd train/train_daro_qwen
BASE_MODEL_DIR=../../Qwen-Image \
MERGED_MODEL_DIR=./Qwen-Image-Combined \
bash scripts/prepare_base_model.sh
```

Set `VERIFY=1` to additionally verify schedule, latent packing, and Euler step parity against `QwenImagePipeline` on GPU.

### 2. Prepare Training Dataset (and Optional Prompt Cache)

Prepare a training JSONL file where each line contains a prompt and its target reference image (`1x1` / `4x1`), or a list of reference images (`4x4`):

```json
{"prompt": "A cinematic 35mm photograph of a red fox on a snowy pine branch.", "image": "/path/to/0001.png"}
```

```json
{"prompt": "A cinematic 35mm photograph of a red fox on a snowy pine branch.", "teacher_images": ["/path/to/1.png", "/path/to/2.png", "/path/to/3.png", "/path/to/4.png"]}
```

**Optional (recommended for VRAM & throughput):** Precompute Qwen2.5-VL prompt embeddings once so training does not need to keep the 7B text encoder (~17 GiB bf16) loaded on every GPU:

```bash
MODEL_DIR=./Qwen-Image-Combined \
DATA_JSONL=/path/to/train.jsonl \
TEXT_CACHE=./data/text_cache_qwen \
bash scripts/precompute_text.sh
```

If you omit `TEXT_CACHE`, training automatically encodes prompts online using Qwen2.5-VL.

### 3. Start Training

`scripts/train_daro_qwen.sh` automatically detects all available GPUs and launches `torchrun` with DeepSpeed (`configs/zero2.json` with CPU AdamW offload by default; set `ZERO_CONFIG=configs/zero3.json` for lower per-GPU memory). The default rollout pairing is `1x1` (`ROLLOUT_MODE=1x1`), and can be switched to `4x1` or `4x4`.

```bash
cd train/train_daro_qwen

MODEL_DIR=./Qwen-Image-Combined \
DATA_JSONL=/path/to/train.jsonl \
DINO_MODEL=facebook/dinov2-base \
OUTPUT_DIR=./outputs/daro_qwen \
ROLLOUT_MODE=1x1 \
bash scripts/train_daro_qwen.sh
```

With a precomputed prompt embedding cache:

```bash
MODEL_DIR=./Qwen-Image-Combined \
DATA_JSONL=/path/to/train.jsonl \
TEXT_CACHE=./data/text_cache_qwen \
DINO_MODEL=facebook/dinov2-base \
OUTPUT_DIR=./outputs/daro_qwen \
ROLLOUT_MODE=1x1 \
bash scripts/train_daro_qwen.sh
```

To run in the background detached from the terminal session:

```bash
mkdir -p ./outputs/daro_qwen
setsid env \
  MODEL_DIR=./Qwen-Image-Combined \
  DATA_JSONL=/path/to/train.jsonl \
  TEXT_CACHE=./data/text_cache_qwen \
  DINO_MODEL=facebook/dinov2-base \
  OUTPUT_DIR=./outputs/daro_qwen \
  ROLLOUT_MODE=1x1 \
  bash scripts/train_daro_qwen.sh > ./outputs/daro_qwen/launcher.log 2>&1 < /dev/null &
```

### 4. Inference with a Trained Checkpoint

Trained checkpoints are saved as full bf16 transformer safetensors under `OUTPUT_DIR/checkpoints/step-<N>.safetensors`:

```bash
MODEL_DIR=./Qwen-Image-Combined \
CHECKPOINT=./outputs/daro_qwen/checkpoints/step-2000.safetensors \
OUTPUT_DIR=./outputs/infer_daro \
bash scripts/infer_daro.sh --prompt "A sunlit Japanese cafe interior, 35mm film photo."
```
