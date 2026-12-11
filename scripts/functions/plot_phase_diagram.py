#!/usr/bin/env python3
r"""Phase diagram of the MPR node against coupling G: empirical (A) + analytical (B, C).

Layout: fluidity (empirical) on the LEFT, spanning the full figure height; the
analytical phase diagram (fixed points on top, basin asymmetry below) stacked on the
RIGHT -- not top/bottom throughout, because the basin-asymmetry panel is the mechanistic
explanation for the fluidity panel next to it, and reads better paired side by side with
its own x-axis than stacked three deep.

This is the single-node object the simulated network's switching behaviour (Fig. 1,
fig:model_dynamics) is grounded in: the DETERMINISTIC, noise-free fixed points of the MPR
drift equations (eq:mpr_r/eq:mpr_v in the paper), under a homogeneous mean-field ansatz --
every node carries the same (r, v), so the coupling term G*sum_j W_ij r_j collapses to
G*kbar*r, kbar being the network's mean row-sum (mean weighted in-degree) of the
normalised connectome. This is an APPROXIMATION of the real, heterogeneous 88-node
network (each node actually sees a different effective input), not a reduction of it.

Fixed points solve (from dr/dt=0: v=-A/r, A=delta/(2 pi tau); substituted into dv/dt=0):
    (pi*tau)^2 r^4 - (J*tau + G*kbar) r^3 - (eta+I_stim) r^2 - A^2 = 0
a quartic in r, solved numerically (np.roots) at each G. Each real, positive root is
classified stable/saddle via the local Jacobian (trace<0 and det>0 => stable).

FINDING worth stating plainly: at the nominal parameters, THREE real positive roots exist
over the ENTIRE swept range G in [0, 1] (checked down to G~-0.3, where a fold removes the
down branch) -- i.e. the deterministic skeleton is bistable throughout; there is no fold
AT G=0.5. The down branch's distance to the saddle shrinks while the up branch's grows as
G increases (both basins stay numerically on record in phase_diagram.csv), so higher G
monotonically favours the up-state -- smoothly, with no special feature at G=0.5. The
SHARP peak in simulated FCD fluidity there (panel B, from plot_fluidity_sweep.py's cached
sweep -- not re-simulated here) is a finite-time, noise-driven effect (how often a
300000 ms run happens to cross the barrier), not a bifurcation: panel A explains the
smooth mechanism, panel B shows the sharp empirical consequence of it under a fixed
noise amplitude and observation window.

Usage:
  python plot_phase_diagram.py --out results/<date> [--paper paper/figures]
  (expects results/<date>/fcd_fluidity_sweep.csv from plot_fluidity_sweep.py for panel B)
"""
import os, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import paper_style
import utils


def mean_degree(sc_size=None):
    W = np.loadtxt(os.path.join(utils.DATA_ROOT, "weights.txt"))
    if sc_size:
        W = W[:sc_size, :sc_size]
    Wn = W / W.max()
    return float(Wn.sum(axis=1).mean())


def fixed_points(G, eta, J, delta, tau, iapp, kbar):
    """Real, positive (r*, v*, stable) triples at this G, sorted by r."""
    A = delta / (2 * np.pi * tau)
    c4 = (np.pi * tau) ** 2
    c3 = -(J * tau + G * kbar)
    c2 = -(eta + iapp)
    c1 = 0.0
    c0 = -(A ** 2)
    roots = np.roots([c4, c3, c2, c1, c0])
    out = []
    for z in roots:
        if abs(z.imag) > 1e-6 * max(1.0, abs(z.real)):
            continue
        r = float(z.real)
        if r <= 1e-8:
            continue
        v = -A / r
        J11 = 2 * v / tau
        J12 = 2 * r / tau
        J21 = (J * tau + G * kbar) / tau - 2 * np.pi ** 2 * tau * r
        J22 = 2 * v / tau
        tr, det = J11 + J22, J11 * J22 - J12 * J21
        stable = (tr < 0) and (det > 0)
        out.append((r, v, stable))
    return sorted(out, key=lambda t: t[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--G_min", type=float, default=0.0)
    ap.add_argument("--G_max", type=float, default=1.0)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--eta", type=float, default=-4.6)
    ap.add_argument("--J", type=float, default=14.5)
    ap.add_argument("--delta", type=float, default=0.7)
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--iapp", type=float, default=0.0)
    ap.add_argument("--SC_size", type=int, default=None,
                    help="restrict kbar to the first N nodes (default: full 88-node mean)")
    ap.add_argument("--mark_G", type=float, nargs="+", default=[0.2, 0.5, 0.7],
                    help="vertical reference lines, matching Fig. 1's exemplar G values")
    ap.add_argument("--fluidity_csv", default=None,
                    help="CSV from plot_fluidity_sweep.py (G, fluidity); default "
                         "<out>/fcd_fluidity_sweep.csv. Read only, never recomputed here.")
    ap.add_argument("--out", required=True)
    ap.add_argument("--paper", default=None)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    fluidity_csv = args.fluidity_csv or os.path.join(args.out, "fcd_fluidity_sweep.csv")
    import csv as _csv
    with open(fluidity_csv) as fh:
        frows = list(_csv.DictReader(fh))
    fG = np.array([float(r["G"]) for r in frows])
    fF = np.array([float(r["fluidity"]) for r in frows])

    kbar = mean_degree(args.SC_size)
    Gs = np.linspace(args.G_min, args.G_max, args.n)

    down, saddle, up = [], [], []
    for G in Gs:
        pts = fixed_points(G, args.eta, args.J, args.delta, args.tau, args.iapp, kbar)
        stable_r = [r for r, v, st in pts if st]
        unstable_r = [r for r, v, st in pts if not st]
        down.append(min(stable_r) if stable_r else np.nan)
        up.append(max(stable_r) if stable_r else np.nan)
        saddle.append(unstable_r[len(unstable_r) // 2] if unstable_r else np.nan)
    down, saddle, up = map(np.array, (down, saddle, up))

    # Basin-asymmetry ratio: how much wider the up-state's basin is than the down-state's,
    # in r. >1 favours the up-state; the SMOOTH, monotonic trend this traces is the
    # deterministic signature of what a 300000ms noisy simulation turns into the SHARP
    # fluidity peak at G=0.5 (plot_fluidity_sweep.py) -- see module docstring.
    up_gap = up - saddle
    down_gap = saddle - down
    ratio = up_gap / down_gap

    paper_style.use()
    fig = plt.figure(figsize=(paper_style.TEXT_WIDTH_IN, 4.0))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1], height_ratios=[1.15, 1],
                          wspace=0.32, hspace=0.2)
    axFluid = fig.add_subplot(gs[:, 0])                 # left column, full height
    axA = fig.add_subplot(gs[0, 1])                     # top right
    axB = fig.add_subplot(gs[1, 1], sharex=axA)         # bottom right

    # Panel A (top right): the DETERMINISTIC skeleton -- down/up stay stable throughout,
    # so nothing here bifurcates at G=0.5.
    axA.plot(Gs, down, "-", lw=2.0, color="#2a78d6", label="down state (stable)")
    axA.plot(Gs, up, "-", lw=2.0, color="#eb6834", label="up state (stable)")
    axA.plot(Gs, saddle, "--", lw=1.4, color=paper_style.INK2, label="saddle (unstable)")
    # Distinct from the default grid (same light grey, but dashed and on top) so the
    # Fig. 1 exemplar values are actually visible, not just blended into the gridlines.
    for g in args.mark_G:
        axA.axvline(g, color=paper_style.INK2, lw=0.9, ls=":", zorder=2)
    axA.set_ylim(0, float(np.nanmax(up)) * 1.08)
    axA.set_ylabel(r"firing rate $r^\star$")
    axA.legend(loc="upper left", fontsize=7.5, framealpha=0.9, facecolor="white",
              edgecolor="none")
    axA.set_title("B: mean-field fixed points (analytical)", fontsize=9.5, loc="left")
    plt.setp(axA.get_xticklabels(), visible=False)

    # Panel B (bottom right): the MECHANISM -- basin asymmetry grows smoothly and
    # monotonically with G, with no special feature at G=0.5 either; this is what the
    # sharp empirical peak in panel A (left) is the finite-time signature of.
    axB.plot(Gs, ratio, "-", lw=1.8, color=paper_style.INK, zorder=3)
    axB.axhline(1.0, color=paper_style.INK2, lw=0.9, ls=":")
    ymin_b = 0.75
    ylabel_b = 1.0 + 0.35 * (float(np.nanmin(ratio)) - 1.0)
    for g in args.mark_G:
        axB.axvline(g, color=paper_style.INK2, lw=0.9, ls=":", zorder=2)
        axB.annotate(f"$G={g:g}$", (g, ylabel_b), ha="center", va="center", fontsize=7.0,
                    color=paper_style.INK2, backgroundcolor="white")
    axB.set_xlabel(r"coupling $G$")
    axB.set_ylabel("basin asymmetry\n(up gap / down gap)")
    axB.set_ylim(bottom=ymin_b)
    axB.set_xlim(args.G_min, args.G_max)
    axB.set_title("C: basin-size asymmetry (analytical)", fontsize=9.5, loc="left")

    # Panel left (full height): the EMPIRICAL consequence, read from the already-computed
    # sweep -- a colour distinct from both branches in panel A (teal, not the down-state
    # blue or up-state orange) since this is a third, separate quantity. This is where
    # the smooth, monotonic trend in B/C turns into a sharp, narrow transition, because
    # whether a finite (300000ms) run crosses the barrier is exponentially sensitive to
    # well depth vs. noise amplitude (Kramers-type dependence), not because anything
    # bifurcates at G=0.5.
    axFluid.plot(fG, fF, "-o", ms=3.5, lw=1.6, color="#1a9e8f", zorder=3)
    pk = int(np.argmax(fF))
    axFluid.plot(fG[pk], fF[pk], "o", ms=9, mfc="none", mec=paper_style.INK, mew=1.5,
                zorder=4)
    for g in args.mark_G:
        axFluid.axvline(g, color=paper_style.INK2, lw=0.9, ls=":", zorder=2)
    axFluid.set_xlabel(r"coupling $G$")
    axFluid.set_ylabel("FCD fluidity (variance)")
    axFluid.set_title("A: simulated FCD fluidity (empirical)", fontsize=9.5, loc="left")
    axFluid.set_xlim(args.G_min, args.G_max)

    fig.tight_layout()
    f = os.path.join(args.out, "phase_diagram.png")
    fig.savefig(f, dpi=300); plt.close(fig)
    print("wrote", f)

    import csv
    csv_path = os.path.join(args.out, "phase_diagram.csv")
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["G", "r_down", "r_saddle", "r_up", "basin_ratio"])
        for row in zip(Gs, down, saddle, up, ratio):
            w.writerow([f"{v:.6g}" for v in row])
    print("wrote", csv_path)

    if args.paper:
        import shutil
        shutil.copy(f, os.path.join(args.paper, "phase_diagram.png"))
        print("copied into", args.paper)


if __name__ == "__main__":
    main()
