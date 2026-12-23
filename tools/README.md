# Figure 5 Reproduction

This folder contains the precomputed features and scripts to reproduce **Figure 5** from the paper without downloading raw images or model checkpoints.

## Files

- `fig5_features.npz`: Precomputed float32 image features for the base model (`base`), teacher references (`teacher_gpt`, `teacher_mj`), and final student checkpoints (`daro_*`, `dmd2_*`, `sft_*`), along with `*_keys` for prompt-paired projection.
- `projection.py`: Implements prompt-centered `Frame` fitting, paired sign-flip permutation testing, and 2D projection.
- `reproduce_fig5.py`: Loads `fig5_features.npz` and exports the reproduced figure as both PDF and PNG.

## Usage

CPU only (`numpy` and `matplotlib`):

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
  --n-perm 4999 \
  --dpi 300
```

## Notes

To keep the repository compact, intermediate checkpoints are omitted. All contours, final student scatter clouds, and marginal KDE curves are reproduced directly from the saved features, while arrows connect each base mean directly to the corresponding final checkpoint mean.
