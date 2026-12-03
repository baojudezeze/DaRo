<h1 align="center">
  The True Teacher Is Data: Matching Diffusion Rollouts to Data Distributions
</h1>

<p align="center">
    <a href="#-citation">
        <img alt="Paper" src="https://img.shields.io/badge/Paper-Coming%20Soon-b31b1b">
    </a>
    <a href="https://baojudezeze.github.io/DaRo/">
        <img alt="Project Page" src="https://img.shields.io/badge/Project-Page-blue">
    </a>
    <a href="https://github.com/baojudezeze/DaRo">
        <img alt="GitHub" src="https://img.shields.io/badge/GitHub-Code-black">
    </a>
    <a href="#-models">
        <img alt="HF Model" src="https://img.shields.io/badge/🤗-HF%20Model-yellow">
    </a>
    <a href="#-daro-md">
        <img alt="HF Dataset" src="https://img.shields.io/badge/🤗-HF%20Dataset-yellow">
    </a>
</p>


## 🔥 News

- **2026.12.03**: The repository and [Project Page](https://baojudezeze.github.io/DaRo/) (including interactive comparisons, 3D/2D distribution trajectories, and the 17-model Arena Leaderboard) have been released!
- **Coming Soon**: Technical report on arXiv, training & few-step inference code, pretrained DaRo checkpoints, and the `DaRo-MD` dataset.


## 📖 Introduction

We present **DaRo** (*Data-aligned Rollout Distribution Matching*), an online post-training framework for few-step diffusion models that derives supervision solely from unpaired target images—without requiring teacher scores, intermediate velocity predictions, or adversarial critics.

DaRo constructs a **Distribution Corridor** by forward-noising target images to every sampling noise level along the student's rollout, extracts spatially unpaired patch-token bags using a frozen visual **Observer** (DINOv2), and minimizes the unbiased **Energy Distance** with stop-gradient isolation at each step. Across **HunyuanImage-3.0**, **Qwen-Image**, **Qwen-Image-2.1**, **Z-Image**, and **SiT-XL/2**, DaRo adapts few-step generators toward external black-box or real-image distributions while preserving the base model's sample diversity and mode coverage.

For interactive Base-vs-DaRo comparisons, method visualizations, and full benchmark results, please visit our [Project Page](https://baojudezeze.github.io/DaRo/).


## 🤗 Models

Training code, 8-step inference scripts, and pretrained checkpoints will be released on Hugging Face soon.

| Model | Base Backbone | Params | Steps | Supervision Target | Status |
|-------|---------------|:------:|:-----:|--------------------|:------:|
| **HY-3.0-Instruct-Distil-DaRo** | HunyuanImage-3.0-Instruct-Distil | 80B | 8 | `GPT-Image-2.0` | Coming Soon |
| **Qwen-Image-DaRo** | Qwen-Image | 20B | 8 | `GPT-Image-2.0` / `Midjourney` | Coming Soon |
| **Qwen-Image-2.1-DaRo** | Qwen-Image-2.1 | 7B | 8 | Self / `GPT-2.0` / `GPT-2.5` / `Midjourney` | Coming Soon |
| **Qwen-Image-2.1-Turbo-DaRo** | Qwen-Image-2.1-Turbo | 7B | 8 | Self / `GPT-2.5` / `Midjourney` | Coming Soon |
| **Z-Image-DaRo** | Z-Image | 6B | 8 | `GPT-Image-2.0` / `Midjourney` | Coming Soon |
| **Z-Image-Turbo-DaRo** | Z-Image-Turbo | 6B | 8 | `GPT-Image-2.0` / `Midjourney` | Coming Soon |
| **SiT-XL/2-DaRo** | SiT-XL/2 (ImageNet-1K 256²) | 675M | 4 | Real `ImageNet-1K` | Coming Soon |


## 🗂️ DaRo-MD

We construct the **DaRo Multi-Distribution Dataset (`DaRo-MD`)** to study distribution-level post-training and cross-distribution transfer. `DaRo-MD` contains **360K** high-resolution (1.5 MP – 4 MP) text–image pairs across five distinct generative distributions (up to 4 diverse compositions per prompt), along with held-out benchmark splits.

| Subset | Source Type | Scale |
|--------|-------------|:-----:|
| `GPT-Image-2.0` | Proprietary Black-Box | 200K |
| `Qwen-Image-2.1` | Open-Source 40-Step Base | 100K |
| `Midjourney` | Proprietary Black-Box | 20K |
| `GPT-Image-2.5` | Proprietary Black-Box | 20K |
| `Nano Banana Pro` | Proprietary Black-Box | 20K |

The dataset and benchmark splits will be hosted on Hugging Face after release.


## 📄 Disclaimer

This repository builds upon [HunyuanImage-3.0](https://github.com/Tencent-Hunyuan/HunyuanImage-3.0), [Qwen-Image](https://github.com/QwenLM/Qwen-Image), [Z-Image](https://github.com/Tongyi-MAI/Z-Image), [SiT](https://github.com/willisma/SiT), and [DINOv2](https://github.com/facebookresearch/dinov2), and is intended for academic research and the broader AIGC community. Most images in `DaRo-MD` are AI-generated from multiple generative models. For any concerns, please contact us; we will promptly review and address them.


## ⭐ Citation

If DaRo inspires your research, please consider giving this repo a ⭐ and citing our work:

```bibtex
@article{jiang2026daro,
  title   = {The True Teacher Is Data: Matching Diffusion Rollouts to Data Distributions},
  author  = {Jiang, Zeyu and Po, Lai Man and YuyingHao and Sun, Xinlong and Xu, Xuyuan and Gong, Guoping and Wang, Yexin and Chen, Xi},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```
