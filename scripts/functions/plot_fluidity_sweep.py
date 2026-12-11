#!/usr/bin/env python3
"""FCD fluidity against coupling G, swept finely over G in [0, 1].

Fluidity -- the variance of the FCD matrix -- is the summary statistic plot_model_dynamics.py
already computes (as fcd_sd, its square root) at three exemplar G values for Fig. 1. This
script sweeps a much finer G grid to show the full shape of that dependence rather than three
points on it. Same simulation settings (88-node, eta=-4.6, t_end=300000) and the same FCD
lag cut (k=30: successive windows overlap, so near-diagonal entries are correlated by
construction independently of the dynamics -- see plot_model_dynamics.py), so the two cannot
disagree.

Reuses plot_model_dynamics.cached_simulate, so a re-run (e.g. after a layout tweak to the
figure below) only pays for G values not already cached in --out.

Usage:
  python plot_fluidity_sweep.py --out ../../results/<date> [--paper paper/figures]
  python plot_fluidity_sweep.py --G_min 0 --G_max 1 --G_step 0.02 --out ../../results/<date>
"""
import os, csv, time, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import paper_style

from plot_model_dynamics import cached_simulate
from FCD_jax import extract_FCD


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--G_min", type=float, default=0.0)
    ap.add_argument("--G_max", type=float, default=1.0)
    ap.add_argument("--G_step", type=float, default=0.02)
    ap.add_argument("--eta", type=float, default=-4.6)
    ap.add_argument("--t_end", type=int, default=300000)
    ap.add_argument("--cut", type=int, default=50,
                    help="drop initial BOLD frames; matches plot_model_dynamics.py")
    ap.add_argument("--fcd_lag_cut", type=int, default=30,
                    help="summarise only FCD pairs at least K windows apart; "
                         "matches plot_model_dynamics.py / the inference cut")
    ap.add_argument("--SC_size", type=int, default=None,
                    help="use only the first N nodes (default: the full 88-node matrix)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--paper", default=None,
                    help="also copy the figure into this dir (e.g. paper/figures)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # round() against float accumulation (0.02 isn't exact in binary), so the grid lands
    # on clean cache-key values (G0.02, not G0.019999999999999997).
    n = int(round((args.G_max - args.G_min) / args.G_step)) + 1
    Gs = np.round(args.G_min + args.G_step * np.arange(n), 10)

    fluidity = []
    t0 = time.time()
    for i, G in enumerate(Gs):
        r, rv_t, bold, bold_t = cached_simulate(args.out, float(G), args.eta, args.t_end,
                                                42, args.SC_size)
        b = bold[args.cut:]
        FCD, _, _ = extract_FCD(b.T, wwidth=30, maxNwindows=200, olap=0.94, mode="corr")
        FCD = np.asarray(FCD)
        fcd_off = FCD[np.triu_indices_from(FCD, k=args.fcd_lag_cut)]
        fluidity.append(float(np.var(fcd_off)))
        print(f"[{i+1}/{n}] G={G:.3g}: fluidity={fluidity[-1]:.4g} "
              f"({time.time() - t0:.0f}s elapsed)", flush=True)

    csv_path = os.path.join(args.out, "fcd_fluidity_sweep.csv")
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["G", "fluidity"])
        for G, f in zip(Gs, fluidity):
            w.writerow([f"{G:g}", f])
    print("wrote", csv_path)

    paper_style.use()
    fig, ax = plt.subplots(figsize=paper_style.figsize(1.0))
    ax.plot(Gs, fluidity, "-o", ms=3.5, lw=1.4, color="#eb6834", zorder=3)
    pk = int(np.argmax(fluidity))
    ax.plot(Gs[pk], fluidity[pk], "o", ms=8, mfc="none", mec=paper_style.INK, mew=1.4,
           zorder=4)
    ax.annotate(rf"$G^\star={Gs[pk]:g}$", (Gs[pk], fluidity[pk]),
                textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9.0,
                color=paper_style.INK)
    ax.set_xlabel(r"coupling $G$")
    ax.set_ylabel("FCD fluidity (variance)")
    ax.set_xlim(args.G_min, args.G_max)
    fig.tight_layout()

    f = os.path.join(args.out, "fcd_fluidity_sweep.png")
    fig.savefig(f, dpi=300); plt.close(fig)
    print("wrote", f)
    if args.paper:
        import shutil
        shutil.copy(f, os.path.join(args.paper, "fcd_fluidity_sweep.png"))
        print("copied into", args.paper)


if __name__ == "__main__":
    main()
