# The True Teacher Is Data: Matching Diffusion Rollouts to Data Distributions

Official repository for **DaRo** (*Data-aligned Rollout Distribution Matching*).

[**Zeyu Jiang**](https://openreview.net/profile?id=~Zeyu_Jiang4)<sup>1,2</sup>, [**Lai Man Po**](https://openreview.net/profile?id=~Lai_Man_Po1)<sup>1,\*</sup>, [**YuyingHao**](https://openreview.net/profile?id=~YuyingHao1)<sup>2</sup>, [**Xinlong Sun**](https://openreview.net/profile?id=~Xinlong_Sun2)<sup>2,\*</sup>, [**Xuyuan Xu**](https://openreview.net/profile?id=~XUYUAN_XU1)<sup>3</sup>, [**Guoping Gong**](https://openreview.net/profile?id=~Guoping_Gong3)<sup>3</sup>, [**Yexin Wang**](https://openreview.net/profile?id=~Yexin_Wang3)<sup>3</sup>, [**Xi Chen**](https://openreview.net/profile?id=~Xi_Chen21)<sup>2,&dagger;</sup>

<sup>1</sup>City University of Hong Kong &nbsp;·&nbsp; <sup>2</sup>Tencent Video &nbsp;·&nbsp; <sup>3</sup>Magic Light Inc.<br>
<sup>\*</sup>Corresponding authors &nbsp;·&nbsp; <sup>&dagger;</sup>Project leader

[**Project Page**](https://baojudezeze.github.io/DaRo/) | [**Method**](https://baojudezeze.github.io/DaRo/method.html) | [**Arena Leaderboard**](https://baojudezeze.github.io/DaRo/leaderboard.html) | **arXiv** *(Coming Soon)* | **Models** *(Coming Soon)* | **DaRo-MD Dataset** *(Coming Soon)*

---

## Overview

Diffusion post-training typically relies on white-box teacher scores or intermediate velocity predictions, which are unavailable for proprietary black-box generators and constrain the student to the base teacher's distribution.

**DaRo** derives supervision solely from unpaired target images—whether sampled from black-box generators (e.g., GPT-Image-2.5, Midjourney) or real image collections. It constructs a **Distribution Corridor** by forward-noising target latents to every sampling level along the student's on-policy rollout, extracts spatially unpaired patch-token bags via a frozen visual **Observer** (DINOv2), and minimizes the unbiased **Energy Distance** at each step with stop-gradient isolation. Across **HunyuanImage-3.0**, **Qwen-Image**, **Qwen-Image-2.1**, **Z-Image**, and **SiT-XL/2**, DaRo shifts few-step outputs toward the target data distribution while preserving the base model's sample diversity and mode coverage.

Interactive visual comparisons, 3D/2D distribution migration trajectories, and full benchmark tables are available on the [**Project Page**](https://baojudezeze.github.io/DaRo/).

## Release Status

- [x] Project Page & 17-Model Human Preference Arena ([baojudezeze.github.io/DaRo](https://baojudezeze.github.io/DaRo/))
- [ ] Technical report on arXiv
- [ ] Training and few-step inference code (`HunyuanImage-3.0`, `Qwen-Image`, `Qwen-Image-2.1`, `Z-Image`, `SiT-XL/2`)
- [ ] Pretrained DaRo checkpoints on Hugging Face
- [ ] `DaRo-MD` dataset (360K multi-distribution images) and held-out benchmark splits

## Models

All text-to-image models are fine-tuned for 1 epoch with 8 rollout steps (`CFG = 1.0`); `SiT-XL/2-DaRo` is fine-tuned on ImageNet-1K ($256 \times 256$) with a 4-step Euler sampler (`CFG = 1.0`).

| Family | Model | Params | Steps | Supervision Data | Checkpoints |
| :--- | :--- | :---: | :---: | :--- | :---: |
| HunyuanImage-3.0 | `HY-3.0-Instruct-Distil-DaRo` | 80B | 8 | `GPT-Image-2.0` | Coming Soon |
| Qwen-Image | `Qwen-Image-DaRo` | 20B | 8 | `GPT-Image-2.0` / `Midjourney` | Coming Soon |
| Qwen-Image-2.1 | `Qwen-Image-2.1-DaRo` | 7B | 8 | Self / `GPT-2.0` / `GPT-2.5` / `Midjourney` | Coming Soon |
| Qwen-Image-2.1 | `Qwen-Image-2.1-Turbo-DaRo` | 7B | 8 | Self / `GPT-2.5` / `Midjourney` | Coming Soon |
| Z-Image | `Z-Image-DaRo` | 6B | 8 | `GPT-Image-2.0` / `Midjourney` | Coming Soon |
| Z-Image | `Z-Image-Turbo-DaRo` | 6B | 8 | `GPT-Image-2.0` / `Midjourney` | Coming Soon |
| SiT-XL/2 | `SiT-XL/2-DaRo` | 675M | 4 | Real `ImageNet-1K` | Coming Soon |

## DaRo-MD Dataset

**DaRo-MD** (*DaRo Multi-Distribution Dataset*) contains **360K** high-resolution (1.5 MP – 4 MP) text–image pairs across five generative distributions (up to 4 images per prompt), together with held-out benchmark splits:

| Subset | Source | Scale |
| :--- | :--- | :---: |
| `GPT-Image-2.0` | Proprietary Black-Box | 200K |
| `Qwen-Image-2.1` | Open-Source 40-Step Base | 100K |
| `Midjourney` | Proprietary Black-Box | 20K |
| `GPT-Image-2.5` | Proprietary Black-Box | 20K |
| `Nano Banana Pro` | Proprietary Black-Box | 20K |

## Citation

```bibtex
@article{jiang2026daro,
  title   = {The True Teacher Is Data: Matching Diffusion Rollouts to Data Distributions},
  author  = {Jiang, Zeyu and Po, Lai Man and YuyingHao and Sun, Xinlong and Xu, Xuyuan and Gong, Guoping and Wang, Yexin and Chen, Xi},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```

## Acknowledgements

This work builds upon [HunyuanImage-3.0](https://github.com/Tencent-Hunyuan/HunyuanImage-3.0), [Qwen-Image](https://github.com/QwenLM/Qwen-Image), [Z-Image](https://github.com/Tongyi-MAI/Z-Image), [SiT](https://github.com/willisma/SiT), and [DINOv2](https://github.com/facebookresearch/dinov2). We thank the authors for open-sourcing their models and codebases.
