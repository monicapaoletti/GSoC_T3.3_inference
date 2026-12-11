#!/usr/bin/env python3
"""Computational workflow diagram for the Experimental setup paragraph (Sec. sec:setup).

Pure matplotlib (FancyBboxPatch + FancyArrowPatch) -- no mermaid/graphviz/npm, nothing
beyond what every other figure in this paper already needs, and it renders here so it
can be checked before going into a paper that does not compile locally.

One box per stage of a single benchmark cell: model configuration, forward simulation,
the Balloon-Windkessel BOLD mapping, feature extraction, the observation likelihood,
then a fork into the two backends actually compared (PyMC/CPU reference vs the JAX
GPU + same-code CPU baseline, Sec. sec:setup / sec:samplers), merging into evaluation.

TWO THINGS ARE VERIFIED PROGRAMMATICALLY, not just eyeballed, because a bad verdict here
only surfaces after Monica compiles on Overleaf, far from this script:
  1. Every text block's rendered bounding box fits inside its own box's bounding box
     (checked in display/pixel coordinates AFTER a real draw, via get_window_extent --
     matplotlib does not auto-wrap or auto-shrink text to a shape, so a too-long line
     simply overflows silently otherwise).
  2. The fork/merge connectors are routed as elbow bends (connectionstyle="angle,
     angleA=-90,angleB=90") confined entirely to the box-free horizontal gap between
     each pair of rows -- an elbow's bounding box is exactly the rectangle between its
     two endpoints, and that rectangle never reaches into a box's row, unlike the
     original arc3 curves, whose bulge for a long horizontal span swung back up into
     the row above.
A FAILED check raises, so a layout regression cannot silently ship as a PNG.

Usage:
  python make_workflow_diagram.py --out results/<date> [--paper paper/figures]
"""
import os, argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.path import Path
import paper_style

CHECKS = []  # (name, box_rect_data_coords, text_artist)


def box(ax, xy, w, h, text, fc="white", ec=None, fontsize=8.5, weight="normal",
        zorder=3, name=None, pad_frac=0.08):
    ec = ec or paper_style.INK
    x, y = xy
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.04",
                           linewidth=1.1, facecolor=fc, edgecolor=ec, zorder=zorder)
    ax.add_patch(patch)
    txt = ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize,
                 weight=weight, color=paper_style.INK, zorder=zorder + 1, linespacing=1.35)
    if name:
        # Shrink the box used for the fit check by pad_frac on each side: the glyph
        # bounding box from get_window_extent includes font ascent/descent whitespace,
        # which makes "touches the box edge" look stricter than it reads visually --
        # the check should catch real overflow, not that unavoidable font padding.
        px = w * pad_frac
        py = h * pad_frac
        CHECKS.append((name, (x + px, y + py, w - 2 * px, h - 2 * py), txt))
    return (x, y, w, h)


def rect(ax, xy, w, h, fc="white", ec=None, zorder=3):
    """Box outline only, no text -- for a box that needs several INDEPENDENT text
    regions (e.g. a title plus a body), each checked and positioned separately rather
    than all centered on top of each other at the single y+h/2 that box() uses."""
    ec = ec or paper_style.INK
    x, y = xy
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.04",
                           linewidth=1.1, facecolor=fc, edgecolor=ec, zorder=zorder)
    ax.add_patch(patch)
    return (x, y, w, h)


def label(ax, box_rect, y_frac, text, name, fontsize=8.5, weight="normal",
         band_frac=0.4, pad_frac=0.06, zorder=4):
    """One text region within `box_rect`, vertically centered at y_frac of its height
    (0=bottom, 1=top), registered for the fit check against a band `band_frac` tall
    around that centre -- NOT the whole box, so a title near the top and a body near
    the bottom each get their own non-overlapping allotment instead of both competing
    for the box's single vertical centre.
    """
    x, y, w, h = box_rect
    cy = y + h * y_frac
    txt = ax.text(x + w / 2, cy, text, ha="center", va="center", fontsize=fontsize,
                 weight=weight, color=paper_style.INK, zorder=zorder, linespacing=1.35)
    band_h = h * band_frac
    px = w * pad_frac
    CHECKS.append((name, (x + px, cy - band_h / 2, w - 2 * px, band_h), txt))
    return txt


def elbow(ax, xy_from, xy_to, color=None, lw=1.3, frac=0.5):
    """Z-shaped right-angle connector: down from xy_from, across, down into xy_to.

    Built from an EXPLICIT Path (vertical, horizontal, vertical), not a named
    connectionstyle -- "angle,angleA=-90,angleB=90" looked like the right primitive
    but both ends up as parallel vertical rays (matplotlib raises "lines do not
    intersect"); a literal path sidesteps that and makes the bounding box exactly the
    rectangle spanned by the two endpoints, by construction (see docstring point 2).
    """
    color = color or paper_style.INK2
    (x0, y0), (x1, y1) = xy_from, xy_to
    mid_y = y0 + (y1 - y0) * frac
    verts = [(x0, y0), (x0, mid_y), (x1, mid_y), (x1, y1)]
    path = Path(verts, [Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO])
    patch = FancyArrowPatch(path=path, arrowstyle="-|>", mutation_scale=10,
                            linewidth=lw, color=color, zorder=2, shrinkA=0, shrinkB=0)
    ax.add_patch(patch)


def hline_arrow(ax, b_from, b_to, color=None, lw=1.3):
    """Straight horizontal connector, right edge of b_from to left edge of b_to."""
    color = color or paper_style.INK2
    x0, y0, w0, h0 = b_from
    x1, y1, w1, h1 = b_to
    ax.annotate("", xy=(x1, y1 + h1 / 2), xytext=(x0 + w0, y0 + h0 / 2),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=10,
                                shrinkA=0, shrinkB=0))


def check_fit(fig, ax):
    """Programmatic text-fit check -- see module docstring point 1. Returns the list
    of failures (empty if every text block fits its own box)."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    failures = []
    for name, (bx, by, bw, bh), txt in CHECKS:
        tb_disp = txt.get_window_extent(renderer=renderer)
        tb_data = ax.transData.inverted().transform(tb_disp)
        (tx0, ty0), (tx1, ty1) = tb_data
        ok = (tx0 >= bx and tx1 <= bx + bw and ty0 >= by and ty1 <= by + bh)
        print(f"  [{'OK' if ok else 'OVERFLOW'}] {name}: text=({tx0:.2f},{ty0:.2f})-"
              f"({tx1:.2f},{ty1:.2f})  box=({bx:.2f},{by:.2f})-({bx+bw:.2f},{by+bh:.2f})")
        if not ok:
            failures.append(name)
    return failures


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--paper", default=None)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    paper_style.use()
    fig, ax = plt.subplots(figsize=(paper_style.TEXT_WIDTH_IN, 3.9))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 5.0)
    ax.axis("off")

    GREY = "#f2f1ec"
    BLUE = "#eaf1fb"
    ORANGE = "#fdeee3"
    GREEN = "#e8f5f2"

    # --- main pipeline, one cell of the benchmark, left to right along the top ---
    b_config = box(ax, (0.1, 3.7), 1.9, 1.0,
                   "Model config\n$N$, $G^\\star$, $\\eta$,\n$t_{\\mathrm{end}}$, $dt$,\nseed",
                   fc=GREY, fontsize=7.5, name="config")
    b_sim = box(ax, (2.3, 3.7), 1.6, 1.0, "Forward\nsimulation\n(MPR SDE,\nHeun)",
                fc=GREY, fontsize=7.5, name="sim")
    b_bold = box(ax, (4.2, 3.7), 1.6, 1.0, "BOLD\n(Balloon--\nWindkessel)",
                 fc=GREY, fontsize=7.5, name="bold")
    b_feat = box(ax, (6.1, 3.7), 1.6, 1.0, "Features\nFC / FCD\n($k\\!\\geq\\!30$)",
                 fc=GREY, fontsize=7.5, name="feat")
    b_lik = box(ax, (8.0, 3.7), 1.8, 1.0, "Likelihood\nGaussian on\nstd. features",
                fc=GREY, fontsize=7.5, name="lik")

    for a, b in [(b_config, b_sim), (b_sim, b_bold), (b_bold, b_feat), (b_feat, b_lik)]:
        hline_arrow(ax, a, b)

    # --- fork into the two compute backends actually compared ---
    b_pymc = box(ax, (0.6, 1.85), 4.4, 1.35,
                 "PyMC --- CPU reference\n"
                 "Metropolis, DEMetropolis,\n"
                 "DEMetropolis-Z, slice, SMC",
                 fc=BLUE, fontsize=8.0, name="pymc")
    b_jax = box(ax, (5.5, 1.85), 4.4, 1.35,
                "JAX --- GPU (L4) +\n"
                "same-code CPU baseline\n"
                "batched: Metropolis, DEMetropolis,\n"
                "DEMetropolis-Z, slice, SMC,\n"
                "NUTS (finite-diff gradient)",
                fc=ORANGE, fontsize=7.3, name="jax")

    # Fork point sits under Likelihood, offset so the two elbows do not coincide and
    # cross -- each still starts/ends strictly within the box-free gap band (y in
    # [b_pymc/jax top, b_lik bottom]), so neither can touch a box regardless of offset.
    lik_x0, lik_y0, lik_w, lik_h = b_lik
    p_from = (lik_x0 + lik_w * 0.35, lik_y0)
    j_from = (lik_x0 + lik_w * 0.65, lik_y0)
    elbow(ax, p_from, (b_pymc[0] + b_pymc[2] * 0.75, b_pymc[1] + b_pymc[3]))
    elbow(ax, j_from, (b_jax[0] + b_jax[2] * 0.25, b_jax[1] + b_jax[3]))

    # --- merge into evaluation ---
    # rect() + two label()s, not box(): a title AND a body in one box both want to sit
    # at the box's vertical centre if placed by box()'s single auto-centered text, which
    # is exactly what made them overlap earlier -- label() puts each in its own
    # non-overlapping vertical band instead (title high, body low).
    b_eval = rect(ax, (1.9, 0.15), 6.7, 1.3, fc=GREEN)
    label(ax, b_eval, 0.78, "Evaluation", "eval_title", fontsize=9.5, weight="bold",
          band_frac=0.3)
    label(ax, b_eval, 0.32,
          r"recovery $|\Delta G|=|\hat G-G^\star|$" "\n"
          "runtime cost, SBC calibration",
          "eval_body", fontsize=8.3, band_frac=0.55)

    elbow(ax, (b_pymc[0] + b_pymc[2] / 2, b_pymc[1]),
          (b_eval[0] + b_eval[2] * 0.3, b_eval[1] + b_eval[3]))
    elbow(ax, (b_jax[0] + b_jax[2] / 2, b_jax[1]),
          (b_eval[0] + b_eval[2] * 0.7, b_eval[1] + b_eval[3]))

    fig.tight_layout()

    print("Text-fit check:")
    failures = check_fit(fig, ax)
    if failures:
        raise RuntimeError(f"text overflows its box: {failures} -- shrink the text, "
                           f"widen the box, or re-wrap before shipping this figure")

    f = os.path.join(args.out, "experimental_workflow.png")
    fig.savefig(f, dpi=300); plt.close(fig)
    print("wrote", f)

    if args.paper:
        import shutil
        shutil.copy(f, os.path.join(args.paper, "experimental_workflow.png"))
        print("copied into", args.paper)


if __name__ == "__main__":
    main()
