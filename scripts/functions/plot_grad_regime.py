#!/usr/bin/env python3
r"""Plot the gradient field grad_regime_probe.py measures: |d(loss)/dG| vs G_eval,
fd (flat, by construction) against autodiff (the one that explodes in chaos).

Reads the CSV(s) grad_regime_probe.py writes (one row per eta/seed/G_eval/method) and
plots |grad| on a log axis -- the only way to show fd's O(1) values and autodiff's
O(1e12-1e26) values on one figure. Does not run any JAX; pandas/matplotlib only, so
this can run anywhere (no GPU/cluster needed), unlike the probe itself.

Usage:
    python plot_grad_regime.py --csv ../../results/2026-12-09_grad_field/grad_regime_probe_FCD_SC88_G0.2_tend30000.csv \
                                --out ../../results/2026-12-09_grad_field/grad_field_FCD.png
    # both statistics on one figure (side-by-side panels):
    python plot_grad_regime.py --csv .../grad_regime_probe_FC_SC88_G0.2_tend30000.csv \
                                     .../grad_regime_probe_FCD_SC88_G0.2_tend30000.csv \
                                --out ../../results/2026-12-09_grad_field/grad_field_FC_FCD.png
"""
import argparse
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Okabe-Ito, same pair convention as the rest of the campaign's CVD-safe figures.
COLOR_FD = "#0072B2"
COLOR_AD = "#D55E00"

_STAT_RE = re.compile(r"grad_regime_probe_(FC|FCD)_SC(\d+)_G([0-9.]+)_tend(\d+)")


def _parse_name(path):
    """(which_stat, SC_size, truth_G, t_end) from the probe's own filename convention,
    or (None, None, None, None) if it doesn't match (e.g. a renamed file)."""
    m = _STAT_RE.search(os.path.basename(path))
    if not m:
        return None, None, None, None
    stat, sc, g, tend = m.groups()
    return stat, int(sc), float(g), int(tend)


def _plot_one(ax, df, title, truth_G=None):
    n_bad = (df["status"] != "ok").sum()
    df = df[(df["status"] == "ok") & np.isfinite(df["abs_grad"])]
    for method, color, marker in (("fd", COLOR_FD, "o"), ("autodiff", COLOR_AD, "s")):
        sub = df[df["method"] == method]
        if sub.empty:
            continue
        # individual seeds, faint -- shows the spread grad_regime_probe's own median
        # ratio printout collapses away
        ax.scatter(sub["G_eval"], sub["abs_grad"].clip(lower=1e-300),
                   color=color, marker=marker, s=22, alpha=0.35, linewidths=0,
                   label=None)
        med = sub.groupby("G_eval")["abs_grad"].median().clip(lower=1e-300)
        ax.plot(med.index, med.values, color=color, marker=marker, markersize=5,
                 linewidth=1.6, label=method)
    if truth_G is not None:
        ax.axvline(truth_G, color="0.6", linestyle=":", linewidth=1.0, zorder=0)
        ax.text(truth_G, ax.get_ylim()[1] if ax.get_ylim()[1] > 0 else 1, " truth G",
                rotation=90, va="top", ha="right", fontsize=8, color="0.5")
    ax.set_yscale("log")
    ax.set_xlabel("G (evaluation point)")
    ax.set_title(title + (f"  [{n_bad} failed/NaN cells dropped]" if n_bad else ""),
                 fontsize=10)
    ax.grid(True, which="both", axis="y", alpha=0.25)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", nargs="+", required=True,
                    help="one or more grad_regime_probe_*.csv files; each becomes a panel")
    ap.add_argument("--out", required=True)
    ap.add_argument("--truth_G", type=float, default=None,
                    help="override the truth-G marker (default: parsed from each "
                         "filename's _G<value>_ tag)")
    args = ap.parse_args()

    n = len(args.csv)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 4.2), squeeze=False)
    axes = axes[0]

    for ax, path in zip(axes, args.csv):
        df = pd.read_csv(path)
        stat, sc, g_from_name, tend = _parse_name(path)
        truth_G = args.truth_G if args.truth_G is not None else g_from_name
        title = os.path.basename(path)
        if stat is not None:
            title = f"{stat}  (SC_size={sc}, t_end={tend})"
        _plot_one(ax, df, title, truth_G=truth_G)

    axes[0].set_ylabel("|d(loss)/dG|  (log scale)")
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=len(labels),
                   bbox_to_anchor=(0.5, 1.02), frameon=False)
    fig.suptitle("")  # keep space for the legend above, no redundant title
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
