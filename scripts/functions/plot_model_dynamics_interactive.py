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

Also writes a standalone `model_dynamics_interactive.html` into today's results folder --
a plotly figure with the same slider, self-contained (plotly.js inlined) so the slider
still works when the file is later opened on its own, with no matplotlib window, no
Python, not even this repo. Needs `plotly` installed (not in `container/requirements.in`:
this is a laptop-only convenience, not part of the pinned benchmark stack).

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


def export_interactive_html(G_values, out_path):
    """Same single-panel figure, as a plotly slider that keeps working outside Python.

    Every G's data is loaded once and folded into one plotly frame per G; the slider
    just selects a frame. Uses plotly's built-in "Hot" colorscale for FC/FCD -- visually
    equivalent to matplotlib's 'hot' (black -> red -> yellow -> white) but not
    pixel-identical to the paper figure, which is not the goal here.
    """
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    datasets = {G: load(G) for G in G_values}
    g0 = 0.5 if 0.5 in G_values else G_values[len(G_values) // 2]
    r0, rv_t0, bold0, bold_t0, FC0, FCD0 = datasets[g0]
    nn = r0.shape[1]
    t_s0 = rv_t0[::STEP] / 1000.0
    b_t0 = bold_t0 / 1000.0

    fig = make_subplots(
        rows=2, cols=3,
        specs=[[{"type": "xy"}, {"type": "heatmap", "rowspan": 2}, {"type": "heatmap", "rowspan": 2}],
               [{"type": "xy"}, None, None]],
        column_widths=[0.42, 0.29, 0.29],
        subplot_titles=("firing rate r", "FC", "FCD", "BOLD"),
        horizontal_spacing=0.09, vertical_spacing=0.12,
    )

    line_kw = dict(mode="lines", line=dict(width=0.6, color="rgba(43,54,80,0.35)"),
                    showlegend=False, hoverinfo="skip")
    rd0 = r0[::STEP, :]
    for n in range(nn):
        fig.add_trace(go.Scatter(x=t_s0, y=rd0[:, n], **line_kw), row=1, col=1)
    for n in range(nn):
        fig.add_trace(go.Scatter(x=b_t0, y=bold0[:, n], **line_kw), row=2, col=1)
    fig.add_trace(go.Heatmap(z=FC0, zmin=-0.5, zmax=1, colorscale="Hot",
                              colorbar=dict(title="FC", x=0.685, len=0.85)), row=1, col=2)
    fig.add_trace(go.Heatmap(z=FCD0, zmin=0, zmax=1, colorscale="Hot",
                              colorbar=dict(title="FCD", x=1.0, len=0.85)), row=1, col=3)

    fig.update_xaxes(title_text="time (s)", row=2, col=1)
    fig.update_yaxes(title_text="r", row=1, col=1)
    fig.update_yaxes(title_text="BOLD", row=2, col=1)
    for c in (2, 3):
        fig.update_xaxes(showticklabels=False, row=1, col=c)
        fig.update_yaxes(showticklabels=False, row=1, col=c, autorange="reversed")

    def title_for(G):
        state = STATE_LABEL.get(round(G, 1))
        return f"G⋆ = {G:.2g}" + (f" ({state})" if state else "")

    frames = []
    for G in G_values:
        r, rv_t, bold, bold_t, FC, FCD = datasets[G]
        rd = r[::STEP, :]
        data = [go.Scatter(y=rd[:, n]) for n in range(nn)]
        data += [go.Scatter(y=bold[:, n]) for n in range(nn)]
        data += [go.Heatmap(z=FC), go.Heatmap(z=FCD)]
        frames.append(go.Frame(data=data, name=f"{G:.1f}",
                                layout=go.Layout(title_text=title_for(G))))
    fig.frames = frames

    steps = [dict(method="animate", label=f"{G:.1f}",
                  args=[[f"{G:.1f}"],
                        dict(mode="immediate", frame=dict(duration=0, redraw=True),
                             transition=dict(duration=0))])
             for G in G_values]
    sliders = [dict(active=G_values.index(g0), currentvalue=dict(prefix="G⋆ = "),
                     steps=steps, x=0.05, len=0.9, pad=dict(t=40))]

    fig.update_layout(title_text=title_for(g0), sliders=sliders,
                       height=560, width=1000, margin=dict(t=70, b=70),
                       template="plotly_white")

    fig.write_html(out_path, include_plotlyjs=True, full_html=True)
    print(f"wrote {out_path}")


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

    # Standalone, slider-still-working copy in today's results folder -- unlike a PNG
    # snapshot of whatever G happens to be on screen, this one carries every G in the
    # sweep, so it's the more useful thing to leave behind for the live window's single
    # current view to be reproduced from later.
    html_path = os.path.join(utils.results_folder(), "model_dynamics_interactive.html")
    export_interactive_html(G_values, html_path)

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
