#!/usr/bin/env python3
"""Interactive, single-panel version of the model-dynamics figure (paper Fig. 2).

`plot_model_dynamics.py` draws one row per regime (down/bistable/up) side by side. This
is the same row -- firing-rate trace, BOLD trace, FC matrix, FCD matrix -- but for one
G at a time, with a matplotlib Slider to scrub across the coupling instead of printing
every regime at once.

Reads the 11-point G sweep cached in `data/model_dynamics_sweep_11G/G_*.npz`
(G = 0.0, 0.1, ..., 1.0), so it draws instantly -- no simulation runs here. Regenerate
that cache with `plot_model_dynamics.py` (`cached_simulate`) if it's missing or stale.

Needs a GUI-capable matplotlib backend (Qt5Agg/TkAgg/MacOSX/...); it will not show
anything under the "Agg" backend used for headless figure generation.

Usage:
  python plot_model_dynamics_interactive.py
"""
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpecFromSubplotSpec
from matplotlib.widgets import Slider

import utils

DATA_DIR = os.path.join(utils.DATA_ROOT, "model_dynamics_sweep_11G")

# Keyed on the standard benchmark G grid only, same convention as plot_model_dynamics.py:
# a label for the reader, not a detector, so it says nothing for G values outside these
# three exemplars.
STATE_LABEL = {0.2: "down-state", 0.5: "bi-stable", 0.7: "up-state"}

STEP = 10  # decimate the firing-rate trace for a legible line density, matches the paper figure
TRACE_COLOR = "#2b3650"


def available_G():
    files = sorted(glob.glob(os.path.join(DATA_DIR, "G_*.npz")))
    if not files:
        raise FileNotFoundError(f"no G_*.npz found in {DATA_DIR}")
    return [round(float(os.path.basename(f)[2:-4]), 2) for f in files]


def load(G):
    path = os.path.join(DATA_DIR, f"G_{G:.1f}.npz")
    z = np.load(path)
    return z["r"], z["rv_t"], z["bold"], z["bold_t"], z["FC"], z["FCD"]


def main():
    G_values = available_G()
    g0 = 0.5 if 0.5 in G_values else G_values[len(G_values) // 2]
    r0, rv_t0, bold0, bold_t0, FC0, FCD0 = load(g0)

    fig = plt.figure(figsize=(9.5, 4.8))
    fig.subplots_adjust(left=0.07, right=0.95, bottom=0.2, top=0.86)
    gs = fig.add_gridspec(1, 5, width_ratios=[0.85, 0.85, 0.85, 1.3, 1.3], wspace=0.6)

    # --- left: firing-rate trace above BOLD trace ---
    inner = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 0:3], hspace=0.4)
    ax1 = fig.add_subplot(inner[0])
    ax2 = fig.add_subplot(inner[1])

    t_s = rv_t0[::STEP] / 1000.0  # ms -> s
    lines_r = ax1.plot(t_s, r0[::STEP, :], lw=0.3, alpha=0.5, color=TRACE_COLOR)
    ax1.set_ylabel("r")
    ax1.set_xlim(t_s[0], t_s[-1])
    ax1.set_xticklabels([])
    for s in ("top", "right"):
        ax1.spines[s].set_visible(False)

    b_t = bold_t0 / 1000.0
    lines_b = ax2.plot(b_t, bold0, lw=0.3, alpha=0.5, color=TRACE_COLOR)
    ax2.set_ylabel("BOLD")
    ax2.set_xlabel("Time (s)")
    ax2.set_xlim(b_t[0], b_t[-1])
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)

    # --- right: FC and FCD, square, notebook colormap/limits (same as plot_model_dynamics.py) ---
    ax3 = fig.add_subplot(gs[0, 3])
    im1 = ax3.imshow(FC0, vmin=-0.5, vmax=1, cmap="hot")
    ax3.set_title("FC")
    ax3.set_xticks([])
    ax3.set_yticks([])
    ax3.set_xlabel("region $n$")
    fig.colorbar(im1, ax=ax3, location="left", fraction=0.046, pad=0.04)

    ax4 = fig.add_subplot(gs[0, 4])
    im2 = ax4.imshow(FCD0, vmin=0, vmax=1, cmap="hot")
    ax4.set_title("FCD")
    ax4.set_xticks([])
    ax4.set_yticks([])
    ax4.set_xlabel("time $t$")
    fig.colorbar(im2, ax=ax4, fraction=0.046, pad=0.04)

    title = fig.suptitle("", fontsize=12)

    def set_title(G):
        state = STATE_LABEL.get(round(G, 1))
        ttl = rf"$G^\star={G:.2g}$" + (f" ({state})" if state else "")
        title.set_text(ttl)

    set_title(g0)

    # --- slider: snaps to exactly the 11 cached G values, nothing in between ---
    ax_slider = fig.add_axes([0.2, 0.05, 0.6, 0.03])
    slider = Slider(ax_slider, "G", min(G_values), max(G_values), valinit=g0,
                     valstep=G_values)

    def update(G):
        r, rv_t, bold, bold_t, FC, FCD = load(G)
        rd = r[::STEP, :]
        for i, ln in enumerate(lines_r):
            ln.set_ydata(rd[:, i])
        for i, ln in enumerate(lines_b):
            ln.set_ydata(bold[:, i])
        ax1.relim()
        ax1.autoscale_view(scalex=False)
        ax2.relim()
        ax2.autoscale_view(scalex=False)
        im1.set_data(FC)
        im2.set_data(FCD)
        set_title(G)
        fig.canvas.draw_idle()

    slider.on_changed(update)
    plt.show()


if __name__ == "__main__":
    main()
