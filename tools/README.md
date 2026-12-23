# Figure 5 Reproduction Tools

This folder contains the minimal precomputed SigLIP2 features and scripts to reproduce **Figure 5** (`fig_draw_2d.pdf`) from the DaRo paper without raw images or intermediate checkpoints.

## Files

- `fig5_features.npz` (34.9 MiB): Merged `float32` SigLIP2 (`google/siglip2-so400m-patch16-384`, `full+tiles`, 2304-d) features for the **final checkpoints only**:
  - `base` `(1000, 2304)`: Qwen-Image-2.1 base (500 GPT + 500 Midjourney prompts)
  - `teacher_gpt` `(500, 2304)`: GPT-Image-2.5 reference
  - `teacher_mj` `(500, 2304)`: Midjourney reference
  - `daro_gpt` `(500, 2304)`: Qwen-Image-2.1 DaRo (GPT-Image-2.5, step 1000)
  - `daro_mj` `(500, 2304)`: Qwen-Image-2.1 DaRo (Midjourney, step 1000)
  - `dmd2_gpt` `(500, 2304)`: Qwen-Image-2.1 DMD2 (GPT-Image-2.0, step 800)
  - `dmd2_mj` `(500, 2304)`: Qwen-Image-2.1 DMD2 (Midjourney, step 600)
  - `sft_gpt` `(500, 2304)`: Qwen-Image-2.1-Turbo SFT (GPT-Image-2.0, step 1000)
  - `sft_mj` `(500, 2304)`: Qwen-Image-2.1-Turbo SFT (Midjourney, step 1000)
  - `*_keys`: `(domain, prompt_id)` pairing arrays for prompt-centered projection.
  - `metadata`: JSON summary of the encoder and frame settings.
  - Note: Raw extracted features are unit-norm (`1.0`). DMD2 and SFT final checkpoints are pre-aligned into the DaRo base frame via `phi(x) - phi_step0(q) + phi_base(p)` (matching `merge_features.py --start-at-base`), so their reproduced means match the paper exactly without storing separate `step_0` arrays (which also makes their L2 norms slightly above `1.0`).
- `projection.py`: Implements prompt-centered `Frame` fitting, paired sign-flip permutation test, and out-of-sample projection.
- `reproduce_fig5.py`: Standalone script that reads `fig5_features.npz` and renders all three panels (`fig5_reproduced.pdf` and `fig5_reproduced.png`).

## Usage

Requires `numpy` and `matplotlib` (CPU only, no GPU or model weights needed):

```bash
pip install numpy matplotlib
python tools/reproduce_fig5.py
```

Optional arguments:

```bash
python tools/reproduce_fig5.py \
  --features tools/fig5_features.npz \
  --output-dir . \
  --output-name fig5_reproduced \
  --n-perm 4999
```

## Note on Trajectories

To keep the repository compact, intermediate checkpoints are omitted. The reproduced plot faithfully restores all **Base / Teacher HDR contours, final student scatter clouds, and marginal KDE densities**, while the arrows connect each **Base mean directly to its final checkpoint mean** instead of tracing intermediate training steps.
