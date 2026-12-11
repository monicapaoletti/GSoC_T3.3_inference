"""Two small figures for the introductory slide of the deck.

Both are drawn rather than photographed, on purpose: they have to be free to reuse in a
talk, and they should look like a matched pair rather than a stock photo next to a plot.
They also say something true -- the connectome is the actual 88-node SC this project runs
on, not an illustration of one.

    python make_intro_figures.py        -> images/intro_connectome.png
                                           images/intro_decision.png

Backgrounds are transparent so they sit on the slide's white without a visible box.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
OUT = REPO / "images"

# The deck's palette (make_presentation.py), so the figures belong to the slide.
ACCENT = "#1F5C99"
INK = "#1B2638"
MUTED = "#6B7586"


def connectome(path: Path, *, keep_frac: float = 0.03) -> None:
    """The real SC, nodes on a circle, the strongest edges drawn.

    A circular layout rather than a spring one: with 88 dense nodes a force layout turns
    into a hairball, while the ring keeps every node visible and makes edge density the
    thing you read.
    """
    w = np.loadtxt(REPO / "data" / "weights_88.txt")
    n = w.shape[0]

    # Symmetrise and drop the diagonal before thresholding, so an edge is counted once.
    w = np.triu((w + w.T) / 2.0, k=1)
    nz = w[w > 0]
    thr = np.quantile(nz, 1.0 - keep_frac / (len(nz) / w.size))
    ii, jj = np.where(w >= thr)

    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x, y = np.cos(ang), np.sin(ang)

    fig, ax = plt.subplots(figsize=(3.2, 3.2), dpi=220)
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")

    wmax = w[ii, jj].max()
    for a, b in zip(ii, jj):
        s = w[a, b] / wmax
        ax.plot([x[a], x[b]], [y[a], y[b]],
                color=ACCENT, lw=0.45 + 2.3 * s ** 2, alpha=0.22 + 0.60 * s ** 2,
                solid_capstyle="round", zorder=1)

    # Node size by strength, so the hubs read at a glance.
    strength = (w + w.T).sum(axis=1)
    strength = strength / strength.max()
    ax.scatter(x, y, s=10 + 58 * strength ** 1.5, color=INK,
               edgecolors="white", linewidths=0.5, zorder=2)

    ax.set_aspect("equal")
    ax.axis("off")
    ax.margins(0.06)
    fig.savefig(path, transparent=True, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def decision(path: Path, *, seed: int = 4) -> None:
    """Evidence accumulating to a bound: a few sample paths, two decisions.

    The drift-diffusion picture rather than a cartoon of an animal, because it is the
    thing actually shared between the two halves of the slide -- a stochastic process
    with parameters somebody has to infer.
    """
    rng = np.random.default_rng(seed)
    dt, bound, drift, noise = 0.01, 1.0, 0.55, 1.0

    fig, ax = plt.subplots(figsize=(3.6, 2.6), dpi=220)
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")

    paths = []
    for k in range(6):
        v = drift if k % 3 else -drift * 0.85
        t, e, path_t, path_e = 0.0, 0.0, [0.0], [0.0]
        while abs(e) < bound and t < 3.0:
            e += v * dt + noise * np.sqrt(dt) * rng.standard_normal()
            t += dt
            path_t.append(t)
            path_e.append(e)
        # The last Euler step lands past the bound; a path drawn through it reads as a
        # mistake, so it stops exactly where the decision was made.
        hit_up = path_e[-1] >= bound
        path_e[-1] = float(np.clip(path_e[-1], -bound, bound))
        paths.append((path_t, path_e))
        ax.plot(path_t, path_e,
                color=ACCENT if hit_up else MUTED,
                lw=1.4 if k == 0 else 0.9,
                alpha=0.95 if k == 0 else 0.5, solid_capstyle="round", zorder=2)

    # The paths decide long before t=3, and a fixed limit leaves most of the axis empty.
    t_max = max(pt[-1] for pt, _ in paths) * 1.08

    for s in (1, -1):
        ax.axhline(s * bound, color=INK, lw=1.2, zorder=3)
    ax.axhline(0, color=MUTED, lw=0.6, ls=(0, (4, 4)), alpha=0.7, zorder=1)

    ax.text(t_max * 0.01, bound + 0.12, "choice A", color=INK, fontsize=10.5, va="bottom")
    ax.text(t_max * 0.01, -bound - 0.12, "choice B", color=INK, fontsize=10.5, va="top")

    ax.set_xlim(0, t_max)
    ax.set_ylim(-bound * 1.55, bound * 1.55)
    ax.set_xlabel("time", fontsize=10, color=MUTED)
    ax.set_ylabel("accumulated evidence", fontsize=10, color=MUTED)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(False)

    fig.savefig(path, transparent=True, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    connectome(OUT / "intro_connectome.png")
    decision(OUT / "intro_decision.png")
    for f in ("intro_connectome.png", "intro_decision.png"):
        print("wrote", OUT / f)


if __name__ == "__main__":
    main()
