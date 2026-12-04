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
  <a href="https://huggingface.co/ZeyuJiang1/HunyuanImage-3.0-Instruct-Distil-DaRo"><img alt="Hugging Face Models" src="https://img.shields.io/badge/Models-HY--3.0--DaRo-d97706?style=flat-square&logo=huggingface&logoColor=white&labelColor=1e293b"></a>
  <a href="https://huggingface.co/datasets/ZeyuJiang1/DaRo-MD"><img alt="Hugging Face Dataset" src="https://img.shields.io/badge/Dataset-DaRo--MD%20(360K)-0891b2?style=flat-square&logo=huggingface&logoColor=white&labelColor=1e293b"></a>
</p>

</div>

---

> **DaRo** (*Data-aligned Rollout Distribution Matching*) is an online post-training framework for few-step diffusion models that learns directly from unpaired teacher images without teacher scores, intermediate velocity targets, or adversarial discriminators. The goal is to generate images with the same texture and visual quality as the teacher images.

## Updates

- **`2026-12-03`** — Released the official repository and interactive [Project Page](https://baojudezeze.github.io/DaRo/) ([Method](https://baojudezeze.github.io/DaRo/method.html) · [Human Arena](https://baojudezeze.github.io/DaRo/leaderboard.html)).
- **`2026-12-04`** — Released the [arXiv preprint](https://arxiv.org/abs/2612.05783).
- **`Upcoming`** — Training & inference codebase for the main backbones, pretrained DaRo checkpoints, and the `DaRo-MD` dataset.

## Method in Brief

Standard diffusion distillation queries white-box teacher scores or velocities, making proprietary black-box generators inaccessible and bounding student quality by the base model's distribution. DaRo instead treats **target data as the teacher**:

1. **Distribution Corridor** — Target latents are forward-noised to every noise level along the student's few-step rollout schedule, defining step-by-step reference marginals with stop-gradient isolation so each loss updates only the step that produced it.
2. **Frozen Observer Token Bags** — Rollout states and noised target states are decoded via the frozen VAE and mapped by a frozen pretrained **DINOv2** Observer into $\ell_2$-normalized patch-token bags without spatial or image-level pairing.
3. **Mode-Covering Energy Distance** — Minimizing the unbiased Energy Distance between student and target token bags shifts outputs toward the target distribution while preserving the base model's diversity and mode coverage.

## Models

All text-to-image checkpoints are post-trained for 1 epoch at **8 denoising steps** (`CFG = 1.0`); `SiT-XL/2-DaRo` is post-trained on real ImageNet-1K ($256 \times 256$) with **4 Euler steps** (`CFG = 1.0`).

| Family | Checkpoint | Size | Steps | Target Distribution | Release |
| :--- | :--- | :---: | :---: | :--- | :---: |
| HunyuanImage-3.0 | `HY-3.0-Instruct-Distil-DaRo` | 80B | 8 | `GPT-Image-2.0` | Soon |
| Qwen-Image | `Qwen-Image-DaRo` | 20B | 8 | `GPT-Image-2.0` / `Midjourney` | Soon |
| Qwen-Image-2.1 | `Qwen-Image-2.1-DaRo` | 7B | 8 | Self / `GPT-2.0` / `GPT-2.5` / `Midjourney` | Soon |
| Qwen-Image-2.1 | `Qwen-Image-2.1-Turbo-DaRo` | 7B | 8 | Self / `GPT-2.5` / `Midjourney` | Soon |
| Z-Image | `Z-Image-DaRo` | 6B | 8 | `GPT-Image-2.0` / `Midjourney` | Soon |
| Z-Image | `Z-Image-Turbo-DaRo` | 6B | 8 | `GPT-Image-2.0` / `Midjourney` | Soon |
| SiT-XL/2 | `SiT-XL/2-DaRo` | 675M | 4 | Real `ImageNet-1K` | Soon |

## DaRo-MD Dataset

We curate **DaRo-MD** (*DaRo Multi-Distribution Dataset*), a collection of **360K** high-resolution (1.5 MP – 4 MP) text–image pairs spanning five distinct generative distributions (up to 4 compositions per prompt) together with held-out benchmark splits:

| Subset | Source | Images |
| :--- | :--- | :---: |
| `GPT-Image-2.0` | Proprietary Black-Box | 200K |
| `Qwen-Image-2.1` | Open-Source 40-Step Base | 100K |
| `Midjourney` | Proprietary Black-Box | 20K |
| `GPT-Image-2.5` | Proprietary Black-Box | 20K |
| `Nano Banana Pro` | Proprietary Black-Box | 20K |

## Citation

```bibtex
@misc{jiang2026trueteacherdatamatching,
      title={The True Teacher Is Data: Matching Diffusion Rollouts to Data Distributions}, 
      author={Zeyu Jiang and Lai Man Po and Yuying Hao and Xinlong Sun and Xuyuan Xu and Guoping Gong and Yexin Wang and Xi Chen},
      year={2026},
      eprint={2612.05783},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.05783}, 
}
```

## Acknowledgements

This project builds upon [HunyuanImage-3.0](https://github.com/Tencent-Hunyuan/HunyuanImage-3.0), [Qwen-Image](https://github.com/QwenLM/Qwen-Image), [Z-Image](https://github.com/Tongyi-MAI/Z-Image), [SiT](https://github.com/willisma/SiT), and [DINOv2](https://github.com/facebookresearch/dinov2). We thank their authors for open-sourcing these models and representations.
