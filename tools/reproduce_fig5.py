#!/usr/bin/env python3
"""Reproduce Figure 5 (fig_draw_2d.pdf) from the merged final-checkpoint features.

Usage:
    python tools/reproduce_fig5.py
    python tools/reproduce_fig5.py --features tools/fig5_features.npz --output-dir .
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np

from projection import Frame


HERE = Path(__file__).resolve().parent
INK = "#0b0b0b"
INK2 = "#52514e"
COLOR_BASE = "#8a8985"
COLOR_GPT = "#2a78d6"
COLOR_MJ = "#1baf7a"


def setup_style():
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.0,
        "axes.labelsize": 8.0,
        "axes.titlesize": 9.0,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 7.8,
        "axes.linewidth": 0.65,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def kde_eval(points, query, bw_scale=1.0):
    """Gaussian KDE with full covariance and Scott's factor n^(-1/(d+4))."""
    points = np.atleast_2d(np.asarray(points, np.float64))
    query = np.atleast_2d(np.asarray(query, np.float64))
    n, d = points.shape
    factor = n ** (-1.0 / (d + 4)) * float(bw_scale)
    cov = np.atleast_2d(np.cov(points.T, ddof=1)) * (factor ** 2)
    cov = cov + 1e-12 * np.eye(d)
    inv = np.linalg.inv(cov)
    norm = 1.0 / (n * math.sqrt(((2.0 * math.pi) ** d) * np.linalg.det(cov)))
    out = np.empty(len(query), dtype=np.float64)
    for start in range(0, len(query), 4096):
        diff = query[start:start + 4096, None, :] - points[None, :, :]
        q = np.einsum("mni,ij,mnj->mn", diff, inv, diff)
        out[start:start + 4096] = np.exp(-0.5 * q).sum(axis=1) * norm
    return out


def density_layer(points, gx, gy, bw_scale=1.0, hdr=(0.95, 0.8, 0.5)):
    xx, yy = np.meshgrid(gx, gy)
    zz = kde_eval(points, np.c_[xx.ravel(), yy.ravel()], bw_scale).reshape(xx.shape)
    at_samples = kde_eval(points, points, bw_scale)
    levels = sorted(float(np.quantile(at_samples, 1.0 - m)) for m in hdr)
    return {"X": xx, "Y": yy, "Z": zz, "levels": levels}


def to_dict(features, keys):
    return {(int(k[0]), int(k[1])): features[i] for i, k in enumerate(keys)}


def project_xy(frame, features, keys):
    coords, _ = frame.project(to_dict(features, keys))
    return np.asarray(coords, dtype=np.float64)


def draw_panel(ax, base_xy, gpt_ref_xy, mj_ref_xy, s_gpt_xy, s_mj_xy,
               panel_title, label_gpt, label_mj, xlim, ylim,
               offset_gpt=(0.0, 0.14), offset_mj=(-0.05, 0.12),
               grid_n=160, bw_scale=1.0, hdr=(0.95, 0.8, 0.5),
               fill_alpha=0.18, marginal_fill_alpha=0.15):
    gx = np.linspace(xlim[0], xlim[1], grid_n)
    gy = np.linspace(ylim[0], ylim[1], grid_n)

    def draw_contour(pts, color, filled, dashed, lw=0.7):
        layer = density_layer(pts, gx, gy, bw_scale=bw_scale, hdr=hdr)
        lv = layer["levels"]
        if filled:
            ax.contourf(
                layer["X"], layer["Y"], layer["Z"],
                levels=lv + [float(layer["Z"].max()) * 1.01],
                colors=[color] * len(lv),
                alpha=fill_alpha,
                antialiased=True,
            )
        ax.contour(
            layer["X"], layer["Y"], layer["Z"],
            levels=lv,
            colors=[color],
            linewidths=lw,
            linestyles="dashed" if dashed else "solid",
        )

    # Reference & base HDR contours
    draw_contour(gpt_ref_xy, COLOR_GPT, filled=True, dashed=False)
    draw_contour(mj_ref_xy, COLOR_MJ, filled=True, dashed=False)
    draw_contour(base_xy, COLOR_BASE, filled=False, dashed=True)

    # Scatter points
    ax.scatter(base_xy[:, 0], base_xy[:, 1], s=1.5, c=COLOR_BASE, alpha=0.32, lw=0, rasterized=True)
    ax.scatter(s_gpt_xy[:, 0], s_gpt_xy[:, 1], s=2.2, c=COLOR_GPT, alpha=0.60, lw=0, rasterized=True)
    ax.scatter(s_mj_xy[:, 0], s_mj_xy[:, 1], s=2.2, c=COLOR_MJ, alpha=0.60, lw=0, rasterized=True)

    # Base mean -> final checkpoint mean arrows (no intermediate checkpoints included)
    base_mean = base_xy.mean(axis=0)
    for mean_xy, lbl, offset in [
        (s_gpt_xy.mean(axis=0), label_gpt, offset_gpt),
        (s_mj_xy.mean(axis=0), label_mj, offset_mj),
    ]:
        ax.annotate(
            "",
            xy=(mean_xy[0], mean_xy[1]),
            xytext=(base_mean[0], base_mean[1]),
            arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.05, mutation_scale=8.5, shrinkA=0, shrinkB=0),
            zorder=6,
        )
        ax.plot(mean_xy[0], mean_xy[1], "o", ms=3.0, mfc="white", mec=INK, mew=0.8, zorder=7)
        ax.text(
            mean_xy[0] + offset[0],
            mean_xy[1] + offset[1],
            lbl,
            fontsize=7.0,
            fontweight="bold",
            color=INK,
            ha="center",
            va="bottom",
            zorder=8,
        )
    ax.plot(base_mean[0], base_mean[1], "o", ms=3.0, mfc="white", mec=INK, mew=0.8, zorder=7)

    # Fixed reference labels
    ax.text(0.68, 1.08, "Midjourney (ref)", fontsize=7.0, color=COLOR_MJ, fontweight="bold", ha="center", va="bottom")
    ax.text(1.02, -0.45, "GPT-Image-2.5 (ref)", fontsize=7.0, color=COLOR_GPT, fontweight="bold", ha="center", va="top")
    ax.text(xlim[0] + 0.08, ylim[0] + 0.07, "Base", fontsize=7.0, color=COLOR_BASE, ha="left", va="bottom")

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel("toward GPT-Image-2.5 (FD-SigLIP2)")
    ax.set_ylabel("toward Midjourney")
    ax.xaxis.set_major_locator(MultipleLocator(0.5))
    ax.yaxis.set_major_locator(MultipleLocator(0.5))
    ax.set_title(panel_title, pad=28, fontsize=8.8)

    # Marginal KDEs
    divider = make_axes_locatable(ax)
    axt = divider.append_axes("top", size="18%", pad=0.04, sharex=ax)
    axr = divider.append_axes("right", size="18%", pad=0.04, sharey=ax)
    xs = np.linspace(xlim[0], xlim[1], 400)
    ys = np.linspace(ylim[0], ylim[1], 400)
    for pts, color, fill, ls, lw in [
        (base_xy, COLOR_BASE, False, (0, (2.5, 1.5)), 0.9),
        (gpt_ref_xy, COLOR_GPT, True, "-", 0.65),
        (s_gpt_xy, COLOR_GPT, False, "-", 1.0),
        (mj_ref_xy, COLOR_MJ, True, "-", 0.65),
        (s_mj_xy, COLOR_MJ, False, "-", 1.0),
    ]:
        kx = kde_eval(pts[:, :1], xs[:, None], bw_scale=bw_scale)
        ky = kde_eval(pts[:, 1:], ys[:, None], bw_scale=bw_scale)
        axt.plot(xs, kx, color=color, lw=lw, ls=ls)
        axr.plot(ky, ys, color=color, lw=lw, ls=ls)
        if fill:
            axt.fill_between(xs, kx, color=color, alpha=marginal_fill_alpha, lw=0)
            axr.fill_betweenx(ys, ky, color=color, alpha=marginal_fill_alpha, lw=0)
    axt.axis("off")
    axr.axis("off")


def main():
    parser = argparse.ArgumentParser(description="Reproduce Figure 5 from fig5_features.npz")
    parser.add_argument("--features", type=Path, default=HERE / "fig5_features.npz")
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--output-name", type=str, default="fig5_reproduced")
    parser.add_argument("--n-perm", type=int, default=4999, help="Permutation count for Frame sign-flip test")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    data = np.load(args.features, allow_pickle=False)
    meta = json.loads(str(data["metadata"]))
    print(f"[load] {args.features} ({meta.get('figure', '')})")

    base_d = to_dict(data["base"], data["base_keys"])
    t_gpt_d = to_dict(data["teacher_gpt"], data["teacher_gpt_keys"])
    t_mj_d = to_dict(data["teacher_mj"], data["teacher_mj_keys"])

    frame = Frame(
        base_d,
        [t_gpt_d, t_mj_d],
        centering="prompt",
        mode="teacher",
        alpha=0.01,
        fallback="student",
        scale="isotropic",
        min_snr=1.0,
        n_perm=args.n_perm,
        verbose=True,
    )

    base_xy = project_xy(frame, data["base"], data["base_keys"])
    gpt_ref_xy = project_xy(frame, data["teacher_gpt"], data["teacher_gpt_keys"])
    mj_ref_xy = project_xy(frame, data["teacher_mj"], data["teacher_mj_keys"])

    students = {
        name: project_xy(frame, data[name], data[f"{name}_keys"])
        for name in ("daro_gpt", "daro_mj", "dmd2_gpt", "dmd2_mj", "sft_gpt", "sft_mj")
    }

    print("[means] (projected coordinates, Base origin at (0, 0)):")
    for name, pts in [("base", base_xy), ("teacher_gpt", gpt_ref_xy), ("teacher_mj", mj_ref_xy), *students.items()]:
        m = pts.mean(axis=0)
        print(f"  {name:12s}: mean=({m[0]:+.4f}, {m[1]:+.4f}), n={len(pts)}")

    setup_style()
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.85))
    fig.subplots_adjust(left=0.06, right=0.985, bottom=0.14, top=0.77, wspace=0.30)

    panels = [
        (axes[0], students["daro_gpt"], students["daro_mj"], "(a) Qwen-Image-2.1 DaRo", "DaRo-GPT", "DaRo-MJ", (-0.65, 1.65), (-0.75, 1.45), (0.0, 0.14), (-0.05, 0.12)),
        (axes[1], students["dmd2_gpt"], students["dmd2_mj"], "(b) Qwen-Image-2.1 DMD2", "DMD2-GPT", "DMD2-MJ", (-0.65, 1.65), (-0.75, 1.45), (0.14, -0.22), (-0.05, 0.14)),
        (axes[2], students["sft_gpt"], students["sft_mj"], "(c) Qwen-Image-2.1-Turbo SFT", "SFT-GPT", "SFT-MJ", (-1.65, 1.65), (-0.75, 1.45), (-0.05, -0.22), (-0.05, 0.12)),
    ]
    for ax, s_gpt, s_mj, title, l_gpt, l_mj, xlim, ylim, og, om in panels:
        draw_panel(ax, base_xy, gpt_ref_xy, mj_ref_xy, s_gpt, s_mj, title, l_gpt, l_mj, xlim, ylim, offset_gpt=og, offset_mj=om)

    legend_handles = [
        Patch(facecolor=COLOR_MJ, edgecolor=COLOR_MJ, alpha=0.25, label="teacher data (Midjourney / GPT-Image-2.5)"),
        Patch(facecolor="none", edgecolor=COLOR_BASE, linestyle="--", label="base distribution"),
        Line2D([], [], marker="o", ls="", ms=3.5, color=COLOR_GPT, label="student samples (GPT)"),
        Line2D([], [], marker="o", ls="", ms=3.5, color=COLOR_MJ, label="student samples (MJ)"),
        Line2D([], [], marker="o", ls="-", ms=3.5, mfc="white", mec=INK, color=INK, lw=1.0, label="base → final checkpoint mean"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=5,
        columnspacing=1.3,
        handletextpad=0.5,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        out_file = args.output_dir / f"{args.output_name}.{ext}"
        fig.savefig(out_file, dpi=args.dpi, bbox_inches="tight", pad_inches=0.04)
        print(f"[out] {out_file}")


if __name__ == "__main__":
    main()
