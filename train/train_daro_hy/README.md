# HunyuanImage-3.0-Instruct-Distil DaRo Training

Minimal training and inference codebase for post-training **HunyuanImage-3.0-Instruct-Distil** with **DaRo** (*Data-aligned Rollout Distribution Matching*).

## Quick Start

### 1. Prepare Base Model & Dataset

Download the base model into a local folder without dots in its name:

```bash
huggingface-cli download tencent/HunyuanImage-3.0-Instruct-Distil \
    --local-dir ./HunyuanImage-3-Instruct-Distil
```

Prepare a training JSONL file where each line contains a prompt and its target reference image (`1x1` / `4x1`), or a list of reference images (`4x4`):

```json
{"prompt": "A cinematic 35mm photograph of a red fox on a snowy pine branch.", "image": "/path/to/0001.png"}
```

```json
{"prompt": "A cinematic 35mm photograph of a red fox on a snowy pine branch.", "teacher_images": ["/path/to/1.png", "/path/to/2.png", "/path/to/3.png", "/path/to/4.png"]}
```

### 2. Start Training

`scripts/train_daro_hy.sh` automatically detects all GPUs on the node and splits them into full model copies (e.g., `2 copies x 4 GPUs` on 8x 80 GB H100, `1 copy x 4 GPUs` on 4x 80 GB, or `2 copies x 3 GPUs` on 6x 96 GB H20). The default rollout pairing is `1x1` (`ROLLOUT_MODE=1x1`), and can be switched to `4x1` or `4x4`.

```bash
cd train/train_daro_hy

MODEL_DIR=/path/to/HunyuanImage-3-Instruct-Distil \
DATA_JSONL=/path/to/train.jsonl \
DINO_MODEL=facebook/dinov2-base \
OUTPUT_DIR=./outputs/daro_hy \
ROLLOUT_MODE=1x1 \
bash scripts/train_daro_hy.sh
```

To run in the background detached from the terminal session:

```bash
mkdir -p ./outputs/daro_hy
setsid env \
  MODEL_DIR=/path/to/HunyuanImage-3-Instruct-Distil \
  DATA_JSONL=/path/to/train.jsonl \
  DINO_MODEL=facebook/dinov2-base \
  OUTPUT_DIR=./outputs/daro_hy \
  ROLLOUT_MODE=1x1 \
  bash scripts/train_daro_hy.sh > ./outputs/daro_hy/launcher.log 2>&1 < /dev/null &
```

### 3. Inference with a Trained Checkpoint

Trained checkpoints are saved as lightweight bf16 safetensors overlays under `OUTPUT_DIR/checkpoints/step-<N>.safetensors`:

```bash
MODEL_DIR=/path/to/HunyuanImage-3-Instruct-Distil \
CHECKPOINT=./outputs/daro_hy/checkpoints/step-2000.safetensors \
OUTPUT_DIR=./outputs/infer_daro \
bash scripts/infer_daro.sh --prompt "A sunlit Japanese cafe interior, 35mm film photo."
```
