#!/usr/bin/env python
"""
SMC particle-degeneracy diagnostics for an SBC campaign, from the draws it already saved.
No new simulations.

Why this exists: calib_diagnostics.py answers "is the posterior calibrated", but not "why
not" -- the n=88 FC collapse (accept ~0.002, 6-10% unique particles) was found by hand from
the draws_*.npz fields (n_unique, diag_accept, diag_ess, diag_step), which sbc_run.py
already saves per replicate but no script summarized. This is that script, so the same
check can be re-run on any campaign (e.g. FCD, or a new rejuvenation variant) without
redoing the by-hand analysis.

Reports, per (campaign dir, sampler):
  - unique_frac = n_unique / n_particles at the FINAL SMC stage, across replicates
    (median/min/max): the fraction of particles that are not exact duplicates of another
    after the last resample-move step. Near 0 means the posterior collapsed onto a
    handful of particles (the FC n=88 failure mode); this can look fine on a naive
    weighted-ESS metric and still be this degenerate.
  - mean acceptance rate across SMC stages (diag_accept), a second, cheaper proxy for the
    same thing: near-zero acceptance means the rejuvenation MCMC moves are not mixing.
  - the N worst replicates by unique_frac, with their true G (and eta for 2-D campaigns),
    to see whether collapse concentrates in a region of parameter space (e.g. high G,
    where the forward model is multistable) rather than being spread uniformly -- that
    distinction decides whether the fix is "more rejuvenation everywhere" or "more
    rejuvenation only where the truth is in the multistable regime".

Usage (myenv python, from scripts/functions/):
  python particle_diagnostics.py <sbc_dir> [<sbc_dir> ...] [--samplers smc_lik smc_abc]
                                  [--worst N] [--out summary.csv]
Each <sbc_dir> holds draws_*.npz from sbc_run.py (n_particles taken from the file name).
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

NP_RE = re.compile(r"_np(\d+)\.npz$")


def load(pattern):
    rows = []
    for f in sorted(glob.glob(pattern)):
        z = np.load(f)
        m = NP_RE.search(f)
        if m is None or "n_unique" not in z.files:
            continue
        n_particles = int(m.group(1))
        accept = np.asarray(z["diag_accept"]) if "diag_accept" in z.files else np.array([])
        rec = {
            "file": os.path.basename(f),
            "G_true": float(z["G_true"]),
            "unique_frac": float(z["n_unique"]) / n_particles,
            "accept_mean": float(np.mean(accept)) if accept.size else float("nan"),
            "accept_final": float(accept[-1]) if accept.size else float("nan"),
        }
        if "theta_true" in z.files and np.asarray(z["theta_true"]).size > 1:
            rec["eta_true"] = float(np.asarray(z["theta_true"])[1])
        rows.append(rec)
    return rows


def summarize(name, rows, worst_n):
    if not rows:
        return None, None
    df = pd.DataFrame(rows)
    uf = df["unique_frac"].to_numpy()
    summary = dict(
        campaign=name, n=len(df),
        unique_frac_median=np.median(uf), unique_frac_min=uf.min(), unique_frac_max=uf.max(),
        unique_frac_p25=np.percentile(uf, 25),
        frac_below_0_1=float(np.mean(uf < 0.1)),
        accept_mean_median=df["accept_mean"].median(),
    )
    worst = df.sort_values("unique_frac").head(worst_n).assign(campaign=name)
    return summary, worst


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--samplers", nargs="+", default=["smc_lik", "smc_abc"])
    ap.add_argument("--worst", type=int, default=8, help="worst replicates to list per campaign/sampler")
    ap.add_argument("--out", default=None, help="write the summary table to this CSV")
    a = ap.parse_args()

    summaries, worsts = [], []
    for d in a.dirs:
        for s in a.samplers:
            rows = load(os.path.join(d, f"draws_*sampler_{s}_*.npz"))
            name = f"{os.path.basename(os.path.normpath(d))}  {s}"
            summary, worst = summarize(name, rows, a.worst)
            if summary is None:
                continue
            summaries.append(summary)
            worsts.append(worst)
            print(f"[particle] {name}: {summary['n']} replicates, "
                  f"unique_frac median={summary['unique_frac_median']:.3f} "
                  f"(p25={summary['unique_frac_p25']:.3f}, min={summary['unique_frac_min']:.3f}), "
                  f"{summary['frac_below_0_1']*100:.0f}% of replicates < 0.1, "
                  f"accept median={summary['accept_mean_median']:.3f}")

    df = pd.DataFrame(summaries)
    with pd.option_context("display.width", 200):
        print("\n" + df.round(3).to_string(index=False))
    if a.out:
        df.to_csv(a.out, index=False)
        print(f"[particle] wrote {a.out}")

    wdf = pd.concat(worsts, ignore_index=True) if worsts else pd.DataFrame()
    if not wdf.empty:
        cols = ["campaign", "G_true"] + (["eta_true"] if "eta_true" in wdf else []) + \
               ["unique_frac", "accept_mean", "accept_final"]
        print("\nWorst replicates by unique_frac (collapse location in parameter space):")
        with pd.option_context("display.width", 200):
            print(wdf[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
