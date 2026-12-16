#!/usr/bin/env python3
"""Model-dynamics figure (paper point 7 / extended-abstract Fig. 2A).

For each ground-truth coupling G, simulate the MPR whole-brain model and show, on one
row: (i) example regional firing-rate r(t) and BOLD traces, (ii) the static FC matrix,
(iii) the FCD matrix. This grounds the reader in the dynamical regimes before the
inference results, and reproduces the switching behaviour (bistability -> FCD structure)
described in the model section.

This is the standalone version of the mpr_jax.ipynb cells (`plot` + `plot_fc_fcd`).

Usage:
  python plot_model_dynamics.py                 # default G grid, t_end=300000
  SIM_T_END=100000 python plot_model_dynamics.py --G 0.2 0.5 0.7 --out ../../results
"""
import os, argparse
import numpy as np
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpecFromSubplotSpec
import paper_style

import mpr_jax
import utils
from FCD_jax import extract_FCD


def simulate(G, eta, t_end, seed=42, sc_size=None):
    """Run the MPR model at coupling G and excitability eta; return r, BOLD, time axes.

    sc_size subsets the connectome to its first n nodes. The slice happens BEFORE the
    max-normalisation, exactly as mpr_jax_numpyro does it -- normalising the full matrix
    and then slicing would give a different effective coupling at the same G, so the
    figure would not describe the network the inference actually runs on.
    """
    weights = jnp.array(np.loadtxt(utils.DATA_ROOT + "/weights.txt"))
    if sc_size:
        weights = weights[:sc_size, :sc_size]
    params = {"G": float(G), "t_end": t_end, "weights": weights / jnp.max(weights),
              "dt": 0.01, "eta": jnp.array([float(eta)]), "rv_decimate": 10,
              "noise_amp": 0.037, "tr": 300.0, "seed": seed}
    sde = mpr_jax.MPR_sde.create(params)
    out = sde.run({}, record_rv=True)
    # rv_d is (time, 2*nn): r and v CONCATENATED along the last axis, not stacked as
    # (time, 2, nn). Indexing [:, 0, :] raises "Too many indices: 2-dimensional array
    # indexed with 3 regular indices". Mirrors the notebook's rv_d[:, :nn] / [:, nn:].
    nn = int(weights.shape[0])
    r = np.asarray(out["rv_d"][:, :nn])           # (time, nodes) firing rate
    bold = np.asarray(out["bold_d"])              # (time, nodes)
    rv_t = np.asarray(out["rv_t"]); bold_t = np.asarray(out["bold_t"])
    return r, rv_t, bold, bold_t


def cached_simulate(out, G, eta, t_end, seed, sc_size):
    """simulate(), but skip it if this exact row was already run.

    The figure's DATA is reviewed and approved separately from its labels/styling, which
    get iterated on afterwards -- without this, every cosmetic tweak re-ran the
    simulation, which is deterministic (fixed seed) and therefore pure cost, not a new
    result. Cache key mirrors every simulate() argument that affects the output.
    """
    path = os.path.join(out, f"_cache_G{G}_eta{eta}_t{t_end}_seed{seed}_sc{sc_size}.npz")
    if os.path.exists(path):
        z = np.load(path)
        return z["r"], z["rv_t"], z["bold"], z["bold_t"]
    r, rv_t, bold, bold_t = simulate(G, eta, t_end, seed=seed, sc_size=sc_size)
    np.savez(path, r=r, rv_t=rv_t, bold=bold, bold_t=bold_t)
    return r, rv_t, bold, bold_t


def _write_stats(stats, out, tag, sweep, fixed, args):
    r"""Emit the figure's companion table as CSV and as a LaTeX fragment.

    The figure shows regimes qualitatively -- "FCD gains structure around G=0.5" is a
    claim about a picture. These are the same claims as numbers, from the same runs, so
    a reader can check what they think they see. Kept beside the figure rather than in
    make_paper_assets because it describes simulations, not benchmark cells: it has no
    master_results.csv row to be derived from.
    """
    import csv
    cols = ["G", "eta", "r_mean", "r_std", "bold_sd",
            "fc_mean", "fc_sd", "fcd_mean", "fcd_sd"]
    csv_path = os.path.join(out, f"model_dynamics_{tag}_stats.csv")
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for s in stats:
            w.writerow({c: s[c] for c in cols})
    print(f"wrote {csv_path}")

    swept = "G" if sweep == "G" else r"$\eta$"
    net = f"{args.SC_size}-node" if args.SC_size else "88-node"
    hdr = (r"$G$" if sweep == "G" else r"$\eta$")
    lines = [
        r"\begin{table}[t]\centering",
        rf"\caption{{Summary statistics for the dynamical regimes shown in "
        rf"Figure~\ref{{fig:model_dynamics}} ({net} network, "
        rf"$t_{{\mathrm{{end}}}}={args.t_end}$, {fixed}). Here, $r$ denotes the firing "
        rf"rate, and BOLD sd is the temporal standard deviation computed per region and "
        rf"then averaged across regions. FC mean reflects the overall level of functional "
        rf"synchrony, whereas FC sd quantifies the heterogeneity of pairwise functional "
        rf"connectivity. The FCD statistics are computed over window pairs separated by "
        rf"at least $k={args.fcd_lag_cut}$ windows: because successive windows overlap, "
        rf"entries near the diagonal are correlated by construction at a level "
        rf"independent of the dynamics, and retaining them would hold FCD sd nearly "
        rf"constant across all regimes. With this cut, both the mean and the standard "
        rf"deviation of FCD peak sharply at intermediate coupling and decrease on either "
        rf"side, as do the FC statistics. Notably, these statistics vary "
        rf"non-monotonically with $G$: the strongest coupling produces the highest firing "
        rf"rate but near-baseline FC and FCD.}}",
        rf"\label{{tab:dynamics:{sweep}}}\small\setlength{{\tabcolsep}}{{5pt}}",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        hdr + r" & $\bar r$ & sd$(r)$ & BOLD sd & FC mean & FC sd & FCD mean & FCD sd \\",
        r"\midrule",
    ]
    for s in stats:
        key = s["G"] if sweep == "G" else s["eta"]
        lines.append(
            f"{key:g} & {s['r_mean']:.3g} & {s['r_std']:.3g} & {s['bold_sd']:.3g} & "
            f"{s['fc_mean']:.3g} & {s['fc_sd']:.3g} & {s['fcd_mean']:.3g} & "
            f"{s['fcd_sd']:.3g} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    tex_path = os.path.join(out, f"model_dynamics_{tag}_stats.tex")
    with open(tex_path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {tex_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--G", type=float, nargs="+", default=[0.2, 0.33, 0.5, 0.7],
                    help="coupling values (swept unless --eta has >1 value); default matches inference")
    ap.add_argument("--eta", type=float, nargs="+", default=[-4.6],
                    help="excitability values; pass >1 (e.g. -5.5 -4.6 -3.7, prior U(-6,-3.5)) "
                         "to sweep eta at fixed G instead of sweeping G")
    ap.add_argument("--t_end", type=int, default=int(os.environ.get("SIM_T_END", 300000)))
    ap.add_argument("--cut", type=int, default=50,
                    help="drop initial BOLD frames (transient + Balloon-Windkessel startup); "
                         "50 matches the mpr_jax.ipynb cells this script reproduces (t_end=300000 -> 1000 frames)")
    ap.add_argument("--fcd_lag_cut", type=int, default=30,
                    help="summarise only FCD pairs at least K windows apart. Successive "
                         "windows overlap, so near-diagonal entries are correlated by "
                         "construction independently of the dynamics; K=1 (the old "
                         "behaviour) holds fcd_sd near-constant across regimes. K=30 "
                         "matches the cut the inference applies (_fcd_indices in "
                         "mpr_jax_numpyro.py). Saturates for K >~ 10.")
    ap.add_argument("--SC_size", type=int, default=None,
                    help="use only the first N nodes (default: the full 88-node matrix). "
                         "Pass 10 to match the benchmark's subnetwork.")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    # results_folder() creates today's dated folder; an explicit --out did not exist
    # until the figure tried to save into it, which failed after the simulation had
    # already run (minutes at t_end=300000).
    out = args.out or utils.results_folder()
    os.makedirs(out, exist_ok=True)

    # sweep eta (at fixed G) if multiple eta given, else sweep G (at fixed eta)
    if len(args.eta) > 1:
        sweep, fixed = "eta", f"G={args.G[0]}"
        rows = [(args.G[0], e, f"$\\eta$={e}") for e in args.eta]
    else:
        sweep, fixed = "G", f"$\\eta$={args.eta[0]}"
        # $G^\star$, not bare $G$: each row is one FIXED, specific value used to generate
        # that row's simulation -- exactly the case main.tex's own G-vs-G* convention
        # (Sec. 2.1) assigns to $G^\star$, and the caption already calls it that.
        rows = [(g, args.eta[0], rf"$G^\star={g:g}$") for g in args.G]

    # State name shown on its own row underneath the G value, keyed on the standard
    # benchmark G grid only -- a label for the reader, not a detector, so it says nothing
    # for a G value outside the three exemplars named: the two stable foci (low-rate
    # "down" / high-rate "up") and the bistable switching regime between them.
    STATE_LABEL = {0.2: "down-state", 0.5: "bi-stable", 0.7: "up-state"}

    # Layout and styling follow the mpr_jax.ipynb `plot_fc_fcd` cell this script is the
    # standalone version of: traces stacked on the LEFT (firing rate above BOLD), FC and
    # FCD as square matrices on the RIGHT, 'hot' colormap, FC on [-0.5, 1] and FCD on
    # [0, 1], every region drawn at lw=0.1, and time in SECONDS (the model integrates in
    # ms, so the axis is divided by 1000).
    nrow = len(rows)
    stats = []                    # one entry per row; written out beside the figure
    step = 10                     # decimate traces for a legible line density
    # Was 13in wide against a 6.5in text block: everything rendered at half size,
    # which put the tick labels near 4 pt. Authored at the on-page width instead.
    paper_style.use()
    # Width is pinned to the text block so nothing is rescaled; HEIGHT is free, and this
    # figure stacks two sub-panels (r and BOLD) per coupling, so it needs the room --
    # at 1.2in per row the labels of one row collided with the panel below. A bit taller
    # than before (was 1.95) to make room for the title row added below.
    fig = plt.figure(figsize=(paper_style.TEXT_WIDTH_IN, 2.15 * nrow))
    # One outer gridspec cell per coupling value, each split (per row, below) into a
    # title strip on top and the traces/FC/FCD content underneath -- replaces the
    # earlier narrow left-hand label column, which put "G=..." / "down stability" as
    # vertical text next to the traces. hspace is the gap BETWEEN rows (unchanged from
    # the previous layout: the sweep is one figure about one sweep, not three floating
    # panels).
    gs = fig.add_gridspec(nrow, 1, hspace=0.12)
    # No suptitle: the manuscript gives every figure a caption, so a title inside the
    # image duplicates it and eats vertical space. The swept value is on each row and
    # the fixed one belongs in the caption.

    for row, (G, eta, rlabel) in enumerate(rows):
        r, rv_t, bold, bold_t = cached_simulate(out, G, eta, args.t_end, 42, args.SC_size)
        # cut once, then feed the SAME trimmed series to both features.
        # extract_FCD expects (nodes, timepoints) -- pass b.T, not b (or set coldata=True).
        b = bold[args.cut:]
        FC = np.corrcoef(b.T)
        # extract_FCD returns (fcd_matrix, corr_vectors, shift) -- unpack it. Wrapping
        # the whole tuple in np.asarray gives "inhomogeneous shape ... detected (3,)".
        FCD, _, _ = extract_FCD(b.T, wwidth=30, maxNwindows=200, olap=0.94, mode="corr")
        FCD = np.asarray(FCD)

        # Firing rate and BOLD are the SAME run -- BOLD is simply subsampled -- so they
        # must span the same window and end together.
        #
        # They do not, as returned: mpr_jax.py builds rv_t as arange(n)*(rv_decimate*dt*10)
        # but bold_t as linspace(0, t_end, n)*10, applying the x10 to a per-sample
        # increment in one case and to a total duration in the other. Measured on one run,
        # rv_t spans 0..30000 while bold_t spans 0..267000 -- a factor of ~10. rv_t is the
        # correct one (t_end=300000 -> 300 s); bold_t carries a spurious extra decade. So
        # the BOLD axis is rebuilt from the firing-rate span rather than trusted. The
        # notebook never hit this because its two panels are independent and autoscale.
        t_s = np.asarray(rv_t)[::step] / 1000.0          # seconds
        T = float(t_s[-1])
        b_x = np.linspace(0.0, T, bold.shape[0])         # same window, subsampled

        # Row split: a title strip on top, spanning the FULL row width (traces + FC +
        # FCD), and the actual content below it. Replaces the previous narrow left-hand
        # label column -- "G=..." and the state name now read as one title over the
        # whole sweep panel instead of vertical text squeezed next to the traces.
        row_gs = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[row, 0],
                                         height_ratios=[0.16, 1], hspace=0.05)
        ax_title = fig.add_subplot(row_gs[0])
        ax_title.axis("off")
        state_label = STATE_LABEL.get(G) if sweep == "G" else None
        title = f"{rlabel} ({state_label})" if state_label else rlabel
        ax_title.text(0.5, 0.0, title, ha="center", va="bottom", fontsize=9.5)

        # Content row: traces on the LEFT, FC/FCD square matrices on the RIGHT. FC/FCD
        # get more of the fixed total width here (and the trace columns correspondingly
        # less) so they render bigger while every font stays at the same point size --
        # text looks smaller because the panels grew, not because anything shrank in
        # absolute terms beyond the sizes set below.
        content = GridSpecFromSubplotSpec(1, 5, subplot_spec=row_gs[1],
                                          width_ratios=[0.85, 0.85, 0.85, 1.3, 1.3],
                                          wspace=0.5)

        # Nested, SHORTER block for the two traces: height_ratios give it only the
        # middle ~67% of the row (was ~56%, spacer shrunk from 0.8 to 0.5) -- r/BOLD
        # render taller while FC/FCD (below), which span the row directly, stay exactly
        # as big as the row allows. hspace is the gap BETWEEN r and BOLD specifically
        # (larger than the outer rows' gap on purpose).
        inner = GridSpecFromSubplotSpec(4, 1, subplot_spec=content[0, 0:3],
                                        height_ratios=[0.5, 1, 1, 0.5], hspace=0.35)
        ax1 = fig.add_subplot(inner[1])
        ax1.plot(t_s, r[::step, :], lw=0.1)
        ax1.set_ylabel("r", fontsize=7.5)
        ax1.set_xlim(0, T)
        ax1.set_xticklabels([])
        ax1.tick_params(labelsize=7.0)
        for s in ("top", "right"):
            ax1.spines[s].set_visible(False)

        ax2 = fig.add_subplot(inner[2])
        ax2.plot(b_x, bold, lw=0.1)
        ax2.set_ylabel("BOLD", fontsize=7.5)
        # Only the bottom row carries the axis label: every row shares the same axis, so
        # repeating it is noise, and at tight row spacing it collides with the next row's
        # firing-rate panel. Tick numbers stay on every row.
        if row == nrow - 1:
            ax2.set_xlabel("Time (s)", fontsize=7.5)
        ax2.set_xlim(0, T)
        ax2.tick_params(labelsize=7.0)
        for s in ("top", "right"):
            ax2.spines[s].set_visible(False)

        # --- right: FC and FCD, square, notebook colormap and limits ---
        # Nested, own sub-grid for the FC/FCD pair: a much smaller wspace than the
        # content row's general 0.5 pulls the two matrices close together without
        # touching the (larger) gap between the traces and the FC column.
        fc_fcd = GridSpecFromSubplotSpec(1, 2, subplot_spec=content[0, 3:5],
                                         wspace=0.15)
        ax3 = fig.add_subplot(fc_fcd[0, 0])
        im1 = ax3.imshow(FC, vmin=-0.5, vmax=1, cmap="hot")
        ax3.set_title("FC", fontsize=8.0); ax3.set_xticks([]); ax3.set_yticks([])
        # Axis is region INDEX, not a physical unit -- labelled, but with no ticks (the
        # tick values -- which of 88 regions -- aren't a claim this figure makes). x only:
        # FC/FCD are symmetric, so the y-axis repeats the same quantity -- and the y label
        # collided with the colorbar on FC's left side.
        ax3.set_xlabel("region $n$", fontsize=7.5)
        # location="left": the FC legend sits to the LEFT of the FC matrix (the FCD
        # legend stays on the right, the matplotlib default) -- ticks land on the
        # colorbar's own left edge, away from the image, so they don't collide with it.
        cb1 = fig.colorbar(im1, ax=ax3, location="left", fraction=0.046, pad=0.04)
        cb1.ax.tick_params(labelsize=7.0)

        ax4 = fig.add_subplot(fc_fcd[0, 1])
        im2 = ax4.imshow(FCD, vmin=0, vmax=1, cmap="hot")
        ax4.set_title("FCD", fontsize=8.0); ax4.set_xticks([]); ax4.set_yticks([])
        # FCD axis is WINDOW index, i.e. time -- same reasoning as FC's region label.
        ax4.set_xlabel("time $t$", fontsize=7.5)
        cb2 = fig.colorbar(im2, ax=ax4, fraction=0.046, pad=0.04)
        cb2.ax.tick_params(labelsize=7.0)

        # --- companion statistics, from THIS run ---
        # Computed inside the same loop, from the same arrays the panels are drawn from,
        # so the table cannot drift from the figure. (Recomputing them in a second script
        # is how make_paper_assets' recovery figure came to disagree with its own table.)
        iu = np.triu_indices_from(FC, k=1)          # off-diagonal only: the unit diagonal
        fc_off = FC[iu]                             # would inflate every FC summary
        fcd_off = FCD[np.triu_indices_from(FCD, k=args.fcd_lag_cut)]
        stats.append({
            "G": float(G), "eta": float(eta),
            # firing-rate level and its variability across time and regions
            "r_mean": float(np.mean(r)), "r_std": float(np.std(r)),
            # BOLD amplitude: temporal sd per region, averaged over regions
            "bold_sd": float(np.mean(np.std(bold, axis=0))),
            # FC: mean is overall synchrony, sd is how differentiated the pairs are.
            # A saturated network has HIGH mean and LOW sd -- everything correlated with
            # everything -- which is why both are needed to read the FC panel.
            "fc_mean": float(np.mean(fc_off)), "fc_sd": float(np.std(fc_off)),
            # FCD sd is the switching measure: a static regime gives a near-constant FCD
            # (sd ~ 0) whatever its mean, while switching produces the off-diagonal
            # blocks visible in the panel. Only pairs at least --fcd_lag_cut windows
            # apart are summarised: successive windows overlap by 94%, so entries near
            # the diagonal are correlated by construction at a level the dynamics do not
            # affect. At k=1 they dominate and hold fcd_sd at 0.128-0.138 in EVERY
            # regime; at k=30 it is 0.017-0.020 off the working point against 0.087 at
            # G=0.5. The flat column was an artefact of the overlap, not a property of
            # FCD.
            "fcd_mean": float(np.mean(fcd_off)), "fcd_sd": float(np.std(fcd_off)),
        })

        print(f"G={G} eta={eta}: r{r.shape} bold{bold.shape} "
              f"FC{FC.shape} FCD{FCD.shape} ({r.shape[1]} regions plotted)")

    fig.tight_layout()
    tag = f"sweep{sweep}_tend{args.t_end}" + (f"_SC{args.SC_size}" if args.SC_size else "")
    f = os.path.join(out, f"model_dynamics_{tag}.png")
    fig.savefig(f, dpi=300, bbox_inches="tight"); plt.close(fig)
    print(f"wrote {f}")
    _write_stats(stats, out, tag, sweep, fixed, args)


if __name__ == "__main__":
    main()
