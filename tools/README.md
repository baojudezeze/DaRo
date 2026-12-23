# Figure 5 Reproduction

## Usage

```bash
pip install numpy matplotlib
python tools/reproduce_fig5.py
```

Optional arguments:

```bash
python tools/reproduce_fig5.py --features tools/fig5_features.npz --output-dir . --output-name fig5_reproduced
```

## Files

- `fig5_features.npz`: precomputed features for reproducing Figure 5.
- `projection.py`: projection helpers.
- `reproduce_fig5.py`: plotting script.
