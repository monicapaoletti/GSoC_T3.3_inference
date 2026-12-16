#!/usr/bin/env python3
"""Candidate replacements for Fig. 3 (feature_sweep.png): full distributions, not bars.

The current fig:feature_sweep shows six bar panels -- mean and sd of FC, FCD and the
dynamics, in SEPARATE panels -- because a bar chart has no way to show spread alongside
a height. A violin or box-whisker plot does: the mean/median and the spread are the same
object, so the six panels collapse to four (FC, FCD, firing rate, BOLD sd), one
distribution per panel, one violin/box per G.

Reuses the SAME cached simulations plot_model_dynamics.py already wrote to disk (no
re-simulation): FC/FCD are recomputed from the cached r/BOLD arrays with the exact same
settings (cut=50, wwidth=30, olap=0.94, maxNwindows=200, fcd_lag_cut=30), so the
distributions are pixel-for-pixel consistent with Figs. 1 and (old) 3. The two "dynamics"
panels are now genuine distributions rather than a mean/sd pair of DIFFERENT underlying
arrays: firing rate as each region's time-averaged r (88 samples), BOLD sd as each
region's temporal standard deviation (88 samples) -- mirroring exactly what r_mean and
bold_sd in the stats CSV already summarise to a single number, just not summarised here.

Produces BOTH variants side by side for comparison, neither wired into main.tex yet:
  feature_sweep_violin.png
  feature_sweep_box.png

Usage:
  python plot_feature_sweep_dist.py --out results/<date> [--paper paper/figures]
"""
import os, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import paper_style

from plot_model_dynamics import cached_simulate
from FCD_jax import extract_FCD

# Same colour per G throughout: down/switch/up, matching phase_diagram.png and Fig. 1's
# row labels -- blue=down, teal=switching, orange=up.
G_COLORS = {0.2: "#2a78d6", 0.5: "#1a9e8f", 0.7: "#eb6834"}


def feature_distributions(out, G, eta, t_end, cut, fcd_lag_cut, sc_size):
    r, rv_t, bold, bold_t = cached_simulate(out, G, eta, t_end, 42, sc_size)
    b = bold[cut:]
    FC = np.corrcoef(b.T)
    FCD, _, _ = extract_FCD(b.T, wwidth=30, maxNwindows=200, olap=0.94, mode="corr")
    FCD = np.asarray(FCD)
    fc_off = FC[np.triu_indices_from(FC, k=1)]
    fcd_off = FCD[np.triu_indices_from(FCD, k=fcd_lag_cut)]
    r_region = r.mean(axis=0)
    bold_sd_region = bold.std(axis=0)
    return fc_off, fcd_off, r_region, bold_sd_region


def _style_parts(parts, colors):
    for body, c in zip(parts["bodies"], colors):
        body.set_facecolor(c)
        body.set_edgecolor(paper_style.INK)
        body.set_alpha(0.75)
    for key in ("cmeans", "cmedians", "cbars", "cmins", "cmaxes"):
        if key in parts:
            parts[key].set_color(paper_style.INK)
            parts[key].set_linewidth(1.0)


def _style_boxes(bp, colors):
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.75)
        patch.set_edgecolor(paper_style.INK)
    for key in ("whiskers", "caps"):
        for artist in bp[key]:
            artist.set_color(paper_style.INK)
    for artist in bp["medians"]:
        artist.set_color(paper_style.INK)
        artist.set_linewidth(1.4)


PANELS = [("FC", "FC (off-diag.)"),
          ("FCD", r"FCD ($k\!\geq\!30$)"),
          ("R", r"firing rate $\bar r$"),
          ("BOLD", "BOLD sd")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--G", type=float, nargs="+", default=[0.2, 0.5, 0.7])
    ap.add_argument("--eta", type=float, default=-4.6)
    ap.add_argument("--t_end", type=int, default=300000)
    ap.add_argument("--cut", type=int, default=50)
    ap.add_argument("--fcd_lag_cut", type=int, default=30)
    ap.add_argument("--SC_size", type=int, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--paper", default=None)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    data = {k: [] for k, _ in PANELS}
    for G in args.G:
        fc, fcd, r_region, bold_sd = feature_distributions(
            args.out, G, args.eta, args.t_end, args.cut, args.fcd_lag_cut, args.SC_size)
        data["FC"].append(fc)
        data["FCD"].append(fcd)
        data["R"].append(r_region)
        data["BOLD"].append(bold_sd)
        print(f"G={G}: FC n={fc.size}, FCD n={fcd.size}, "
              f"R n={r_region.size}, BOLD n={bold_sd.size}")

    colors = [G_COLORS.get(g, paper_style.INK2) for g in args.G]
    positions = np.arange(1, len(args.G) + 1)
    # Bare numbers, not "$G=...$" repeated under every one of the 4 panels (that is what
    # collided into unreadable "G=0.2G=0.5G=0.7" strings) -- one shared "coupling G"
    # label under the whole row carries the repeated part instead.
    xticklabels = [f"{g:g}" for g in args.G]

    paper_style.use()

    # --- violin variant ---
    fig, axes = plt.subplots(1, 4, figsize=paper_style.grid_figsize(1, 4, 1.0, 0.95),
                             gridspec_kw={"wspace": 0.45})
    for ax, (key, label) in zip(axes, PANELS):
        parts = ax.violinplot(data[key], positions=positions, showmeans=True,
                              showextrema=True, widths=0.75)
        _style_parts(parts, colors)
        ax.set_xticks(positions)
        ax.set_xticklabels(xticklabels, fontsize=8.5)
        ax.set_xlim(0.3, len(args.G) + 0.7)
        ax.set_title(label, fontsize=9.0)
    # tight_layout's rect is silently ignored here (it warns "axes not compatible with
    # tight_layout", apparently over the supxlabel), so the bottom margin was still
    # whatever tight_layout picked on its own -- not enough room for the x tick labels
    # (0.2/0.5/0.7) below each panel AND the shared "coupling G" supxlabel below that, so
    # the two overlapped. subplots_adjust sets the margin directly and is not subject to
    # that silent override.
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.26)
    fig.supxlabel(r"coupling $G$", fontsize=9.5, y=0.04)
    fv = os.path.join(args.out, "feature_sweep_violin.png")
    fig.savefig(fv, dpi=300); plt.close(fig)
    print("wrote", fv)

    # --- box-whisker variant ---
    fig, axes = plt.subplots(1, 4, figsize=paper_style.grid_figsize(1, 4, 1.0, 0.95),
                             gridspec_kw={"wspace": 0.45})
    for ax, (key, label) in zip(axes, PANELS):
        bp = ax.boxplot(data[key], positions=positions, widths=0.6, patch_artist=True,
                        showfliers=True,
                        flierprops={"marker": "o", "ms": 2.0, "alpha": 0.35,
                                    "markeredgecolor": "none",
                                    "markerfacecolor": paper_style.INK2})
        _style_boxes(bp, colors)
        ax.set_xticks(positions)
        ax.set_xticklabels(xticklabels, fontsize=8.5)
        ax.set_xlim(0.3, len(args.G) + 0.7)
        ax.set_title(label, fontsize=9.0)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.26)
    fig.supxlabel(r"coupling $G$", fontsize=9.5, y=0.04)
    fb = os.path.join(args.out, "feature_sweep_box.png")
    fig.savefig(fb, dpi=300); plt.close(fig)
    print("wrote", fb)

    if args.paper:
        import shutil
        for f in (fv, fb):
            shutil.copy(f, os.path.join(args.paper, os.path.basename(f)))
        print("copied into", args.paper)


if __name__ == "__main__":
    main()
