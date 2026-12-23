<div align="center">

<h1>The True Teacher Is Data:<br>Matching Diffusion Rollouts to Data Distributions</h1>

<p>
  <a href="https://openreview.net/profile?id=~Zeyu_Jiang4">Zeyu Jiang</a><sup>1,2</sup> &nbsp;·&nbsp;
  <a href="https://openreview.net/profile?id=~Lai_Man_Po1">Lai Man Po</a><sup>1,*</sup> &nbsp;·&nbsp;
  <a href="https://openreview.net/profile?id=~YuyingHao1">Yuying Hao</a><sup>2</sup> &nbsp;·&nbsp;
  <a href="https://openreview.net/profile?id=~Xinlong_Sun2">Xinlong Sun</a><sup>2,*</sup> &nbsp;·&nbsp;
  <a href="https://openreview.net/profile?id=~XUYUAN_XU1">Xuyuan Xu</a><sup>3</sup> &nbsp;·&nbsp;
  <a href="https://openreview.net/profile?id=~Guoping_Gong3">Guoping Gong</a><sup>3</sup><br>
  <a href="https://openreview.net/profile?id=~Yexin_Wang3">Yexin Wang</a><sup>3</sup> &nbsp;·&nbsp;
  <a href="https://openreview.net/profile?id=~Xi_Chen21">Xi Chen</a><sup>2,&dagger;</sup>
</p>

<p>
  <sup>1</sup>City University of Hong Kong &emsp;
  <sup>2</sup>Tencent Video &emsp;
  <sup>3</sup>Magic Light Inc.<br>
  <sub><sup>*</sup>Corresponding authors &emsp; <sup>&dagger;</sup>Project leader</sub>
</p>

<p>
  <a href="https://arxiv.org/abs/2612.05783"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2612.05783-991b1b?style=flat-square&logo=arxiv&logoColor=white&labelColor=1e293b"></a>
  <a href="https://baojudezeze.github.io/DaRo/"><img alt="Project Page" src="https://img.shields.io/badge/Project%20Page-DaRo-2563eb?style=flat-square&logo=githubpages&logoColor=white&labelColor=1e293b"></a>
  <a href="https://baojudezeze.github.io/DaRo/leaderboard.html"><img alt="Arena Leaderboard" src="https://img.shields.io/badge/Arena-Leaderboard-059669?style=flat-square&logo=chartdotjs&logoColor=white&labelColor=1e293b"></a>
  <a href="https://huggingface.co/ZeyuJiang1/HunyuanImage-3.0-Instruct-Distil-DaRo"><img alt="HY-3.0-DaRo" src="https://img.shields.io/badge/Models-HY--3.0--DaRo-d97706?style=flat-square&logo=huggingface&logoColor=white&labelColor=1e293b"></a>
  <a href="https://huggingface.co/ZeyuJiang1/Qwen-Image-DaRo"><img alt="Qwen-Image-DaRo" src="https://img.shields.io/badge/Models-Qwen--Image--DaRo-d97706?style=flat-square&logo=huggingface&logoColor=white&labelColor=1e293b"></a>
  <a href="https://huggingface.co/datasets/ZeyuJiang1/DaRo-MD"><img alt="Hugging Face Dataset" src="https://img.shields.io/badge/Dataset-DaRo--MD-0891b2?style=flat-square&logo=huggingface&logoColor=white&labelColor=1e293b"></a>
</p>

<p>
  <img src="assets/teaser.webp" alt="DaRo Showcase" width="90%" />
</p>

</div>

---

> **DaRo** (*Data-aligned Rollout Distribution Matching*) is an online post-training framework for few-step diffusion models that learns directly from unpaired teacher images without teacher scores, intermediate velocity targets, or adversarial discriminators. The goal is to generate images with the same texture and visual quality as the teacher images.

## 🔥 Updates

- **`2026-12-10`** — Released the DaRo training codebase for [**Qwen-Image**](train/train_daro_qwen/) (`Qwen-Image` + `Qwen-Image-Lightning` 8-step V2.0 base, `1x1` / `4x1` / `4x4` rollout modes, DeepSpeed ZeRO-2 / ZeRO-3, online or cached Qwen2.5-VL prompt encoding).
- **`2026-12-08`** — Released the DaRo training codebase for [**HunyuanImage-3.0-Instruct-Distil**](train/train_daro_hy/) (`1x1` / `4x1` / `4x4` rollout modes, automatic multi-GPU sharding).
- **`2026-12-07`** — Released inference code and Hugging Face checkpoints for [**HunyuanImage-3.0-Instruct-Distil-DaRo**](https://huggingface.co/ZeyuJiang1/HunyuanImage-3.0-Instruct-Distil-DaRo) and [**Qwen-Image-DaRo**](https://huggingface.co/ZeyuJiang1/Qwen-Image-DaRo) ([`inference/`](inference/)).
- **`2026-12-04`** — Released the [arXiv preprint](https://arxiv.org/abs/2612.05783).
- **`2026-12-03`** — Released the official repository and interactive [Project Page](https://baojudezeze.github.io/DaRo/) ([Method](https://baojudezeze.github.io/DaRo/method.html) · [Human Arena](https://baojudezeze.github.io/DaRo/leaderboard.html)).
- **`Upcoming`** — Training code and remaining pretrained checkpoints for `Qwen-Image-2.1` & `Z-Image`, along with the `DaRo-MD` dataset, will be released progressively.

## 📖 Introduction

Standard diffusion distillation queries white-box teacher scores or velocities, making proprietary black-box generators inaccessible and bounding student quality by the base model's distribution. **DaRo** instead treats **target data as the teacher**:

1. **Distribution Corridor** — Target latents are forward-noised to every noise level along the student's few-step rollout schedule, defining step-by-step reference marginals with stop-gradient isolation so each loss updates only the step that produced it.
2. **Frozen Observer Token Bags** — Rollout states and noised target states are decoded via the frozen VAE and mapped by a frozen pretrained **DINOv2** Observer into $\ell_2$-normalized patch-token bags without spatial or image-level pairing.
3. **Mode-Covering Energy Distance** — Minimizing the unbiased Energy Distance between student and target token bags shifts outputs toward the target distribution while preserving the base model's diversity and mode coverage.

## 🤗 Models

All text-to-image checkpoints are post-trained at **8 denoising steps** (`CFG = 1.0`):

| Backbone | Checkpoint | Size | Steps | Target Distribution | Status |
| :--- | :--- | :---: | :---: | :--- | :---: |
| **HunyuanImage-3.0** | [`HunyuanImage-3.0-Instruct-Distil-DaRo`](https://huggingface.co/ZeyuJiang1/HunyuanImage-3.0-Instruct-Distil-DaRo) | 80B | 8 | `GPT-Image-2.0` | ✅ [HF](https://huggingface.co/ZeyuJiang1/HunyuanImage-3.0-Instruct-Distil-DaRo) · [Script](inference/infer_hunyuan3_daro.py) |
| **Qwen-Image** | [`Qwen-Image-DaRo`](https://huggingface.co/ZeyuJiang1/Qwen-Image-DaRo) | 20B | 8 | `GPT-Image-2.0` | ✅ [HF](https://huggingface.co/ZeyuJiang1/Qwen-Image-DaRo) · [Script](inference/infer_qwen_image_daro.py) |
| **Qwen-Image-2.1** | `Qwen-Image-2.1-DaRo` / `Turbo-DaRo` | 7B | 8 | Self / `GPT-2.0` / `GPT-2.5` / `Midjourney` | 🔜 Soon |
| **Z-Image** | `Z-Image-DaRo` / `Turbo-DaRo` | 6B | 8 | `GPT-Image-2.0` / `Midjourney` | 🔜 Soon |

## 🚀 Quick Start

### 1. Qwen-Image-DaRo Inference (8 Steps)

Install the latest `diffusers` following [Qwen/Qwen-Image](https://huggingface.co/Qwen/Qwen-Image), then run [`inference/infer_qwen_image_daro.py`](inference/infer_qwen_image_daro.py):

```bash
python3 inference/infer_qwen_image_daro.py
```

Or use the minimal snippet directly (loads the DaRo transformer first so you do not need to download the 40 GB base transformer):

```python
import math
import torch
from diffusers import DiffusionPipeline, FlowMatchEulerDiscreteScheduler, QwenImageTransformer2DModel

torch_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
device = "cuda" if torch.cuda.is_available() else "cpu"

transformer = QwenImageTransformer2DModel.from_pretrained(
    "ZeyuJiang1/Qwen-Image-DaRo",
    torch_dtype=torch_dtype,
)
scheduler = FlowMatchEulerDiscreteScheduler(
    base_image_seq_len=256,
    base_shift=math.log(3),
    invert_sigmas=False,
    max_image_seq_len=8192,
    max_shift=math.log(3),
    num_train_timesteps=1000,
    shift=1.0,
    shift_terminal=None,
    stochastic_sampling=False,
    time_shift_type="exponential",
    use_beta_sigmas=False,
    use_dynamic_shifting=True,
    use_exponential_sigmas=False,
    use_karras_sigmas=False,
)
pipe = DiffusionPipeline.from_pretrained(
    "Qwen/Qwen-Image",
    transformer=transformer,
    scheduler=scheduler,
    torch_dtype=torch_dtype,
).to(device)

image = pipe(
    prompt="Tight close-up high-angle portrait of a young East Asian woman looking up at the camera with a gentle smile, long tousled black hair with wispy bangs and loose strands across her cheek, bright dark eyes, warm red lips, delicate pendant necklace, direct soft flash lighting against a dark background, candid 35mm film photo.",
    width=928,
    height=1664,
    num_inference_steps=8,
    true_cfg_scale=1.0,
    generator=torch.Generator(device=device).manual_seed(42),
).images[0]
image.save("qwen_image_daro.png")
```

### 2. HunyuanImage-3.0-Instruct-Distil-DaRo Inference (8 Steps)

Follow the official [tencent/HunyuanImage-3.0-Instruct-Distil](https://huggingface.co/tencent/HunyuanImage-3.0-Instruct-Distil) environment (`transformers==4.57.1`) and download the base model to a local directory **without dots** in the folder name:

```bash
huggingface-cli download tencent/HunyuanImage-3.0-Instruct-Distil \
    --local-dir ./HunyuanImage-3-Instruct-Distil

python3 inference/infer_hunyuan3_daro.py
```

The script overlays `daro_weights.safetensors` from [`ZeyuJiang1/HunyuanImage-3.0-Instruct-Distil-DaRo`](https://huggingface.co/ZeyuJiang1/HunyuanImage-3.0-Instruct-Distil-DaRo) directly onto the loaded base model with zero extra inference overhead:

```python
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM

model_id = "./HunyuanImage-3-Instruct-Distil"
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    attn_implementation="sdpa",
    trust_remote_code=True,
    torch_dtype="auto",
    device_map="auto",
    moe_impl="eager",  # Use "flashinfer" if FlashInfer is installed
    moe_drop_tokens=True,
)
model.config.model_version = getattr(model.config, "model_version", None) or "HunyuanImage-3.0-Instruct"
model.load_tokenizer(model_id)

daro_weights = load_file(
    hf_hub_download("ZeyuJiang1/HunyuanImage-3.0-Instruct-Distil-DaRo", "daro_weights.safetensors")
)
params = dict(model.named_parameters())
with torch.no_grad():
    for name, tensor in daro_weights.items():
        params[name].copy_(tensor.to(device=params[name].device, dtype=params[name].dtype))

_, samples = model.generate_image(
    prompt="Tight close-up high-angle portrait of a young East Asian woman looking up at the camera with a gentle smile, long tousled black hair with wispy bangs and loose strands across her cheek, bright dark eyes, warm red lips, delicate pendant necklace, direct soft flash lighting against a dark background, candid 35mm film photo.",
    seed=42,
    image_size="1280x720",
    use_system_prompt="None",
    bot_task="image",
    diff_infer_steps=8,
    verbose=2,
)
samples[0].save("hunyuan3_daro.png")
```

### 3. Training (HunyuanImage-3.0-Instruct-Distil-DaRo)

The DaRo training codebase for **HunyuanImage-3.0-Instruct-Distil** is provided in [`train/train_daro_hy/`](train/train_daro_hy/). Prepare a training JSONL file where each line has `{"prompt": "...", "image": "/path/to/img.png"}` (or `"teacher_images": [...]` for `4x4`), then launch training:

```bash
cd train/train_daro_hy

MODEL_DIR=/path/to/HunyuanImage-3-Instruct-Distil \
DATA_JSONL=/path/to/train.jsonl \
DINO_MODEL=facebook/dinov2-base \
OUTPUT_DIR=./outputs/daro_hy \
ROLLOUT_MODE=1x1 \
bash scripts/train_daro_hy.sh
```

The launcher automatically detects all available GPUs and splits them into complete model copies (e.g., `2 copies x 4 GPUs` on 8×80 GB H100). Set `ROLLOUT_MODE` to `1x1` (default), `4x1`, or `4x4`. Trained checkpoints are saved as lightweight bf16 `safetensors` overlays (`OUTPUT_DIR/checkpoints/step-<N>.safetensors`) and can be run directly with [`scripts/infer_daro.sh`](train/train_daro_hy/scripts/infer_daro.sh). See [`train/train_daro_hy/README.md`](train/train_daro_hy/README.md) for details.

### 4. Training (Qwen-Image-DaRo)

The DaRo training codebase for **Qwen-Image** (built on **Qwen-Image** + **Qwen-Image-Lightning** 8-step V2.0) is provided in [`train/train_daro_qwen/`](train/train_daro_qwen/). First merge the Lightning 8-step LoRA into the base model, then launch training:

```bash
cd train/train_daro_qwen

# 1. Merge Qwen/Qwen-Image with lightx2v/Qwen-Image-Lightning (8-step V2.0)
BASE_MODEL_DIR=/path/to/Qwen-Image \
MERGED_MODEL_DIR=./Qwen-Image-Combined \
bash scripts/prepare_base_model.sh

# 2. Launch DaRo post-training (supports 1x1 / 4x1 / 4x4, ZeRO-2 default or ZeRO-3)
MODEL_DIR=./Qwen-Image-Combined \
DATA_JSONL=/path/to/train.jsonl \
DINO_MODEL=facebook/dinov2-base \
OUTPUT_DIR=./outputs/daro_qwen \
ROLLOUT_MODE=1x1 \
bash scripts/train_daro_qwen.sh
```

You can optionally precompute Qwen2.5-VL prompt embeddings via [`scripts/precompute_text.sh`](train/train_daro_qwen/scripts/precompute_text.sh) and pass `TEXT_CACHE=...` to save ~17 GiB VRAM per GPU; omitting `TEXT_CACHE` encodes prompts online automatically. Trained checkpoints are saved as bf16 transformer safetensors (`OUTPUT_DIR/checkpoints/step-<N>.safetensors`) and can be run with [`scripts/infer_daro.sh`](train/train_daro_qwen/scripts/infer_daro.sh). See [`train/train_daro_qwen/README.md`](train/train_daro_qwen/README.md) for details.

> 🚧 Training code and remaining checkpoints for `Qwen-Image-2.1` and `Z-Image` will be released in upcoming updates.

## 📦 DaRo-MD Dataset

We curate **DaRo-MD** (*DaRo Multi-Distribution Dataset*), a collection of **360K** high-resolution (1.5 MP – 4 MP) text–image pairs spanning five distinct generative distributions (up to 4 compositions per prompt) together with held-out benchmark splits:

| Subset | Source | Images |
| :--- | :--- | :---: |
| `GPT-Image-2.0` | Proprietary Black-Box | 200K |
| `Qwen-Image-2.1` | Open-Source 40-Step Base | 100K |
| `Midjourney` | Proprietary Black-Box | 20K |
| `GPT-Image-2.5` | Proprietary Black-Box | 20K |
| `Nano Banana Pro` | Proprietary Black-Box | 20K |

## 📊 Reproducing Figure 5

We release the precomputed SigLIP2 features for the final checkpoints in [`tools/fig5_features.npz`](tools/fig5_features.npz) together with the projection and plotting scripts ([`tools/projection.py`](tools/projection.py), [`tools/reproduce_fig5.py`](tools/reproduce_fig5.py)). Only `numpy` and `matplotlib` are required (CPU only):

```bash
pip install numpy matplotlib
python tools/reproduce_fig5.py
```

This generates `fig5_reproduced.pdf` and `fig5_reproduced.png` (intermediate checkpoint trajectories are omitted to keep the repository compact; arrows connect each Base mean directly to its final checkpoint mean). See [`tools/README.md`](tools/README.md) for details.

<p align="center">
  <img src="assets/fig5_reproduced.png" alt="Reproduced Figure 5" width="95%" />
</p>

## 📝 Citation

```bibtex
@article{jiang2026true,
  title={The True Teacher Is Data: Matching Diffusion Rollouts to Data Distributions},
  author={Jiang, Zeyu and Po, Lai Man and Hao, Yuying and Sun, Xinlong and Xu, Xuyuan and Gong, Guoping and Wang, Yexin and Chen, Xi},
  journal={arXiv preprint arXiv:2612.05783},
  year={2026}
}
```

## 🙏 Acknowledgements

This project builds upon [HunyuanImage-3.0](https://github.com/Tencent-Hunyuan/HunyuanImage-3.0), [Qwen-Image](https://github.com/QwenLM/Qwen-Image), [Z-Image](https://github.com/Tongyi-MAI/Z-Image), [SiT](https://github.com/willisma/SiT), and [DINOv2](https://github.com/facebookresearch/dinov2). We thank their authors for open-sourcing these models and representations.
