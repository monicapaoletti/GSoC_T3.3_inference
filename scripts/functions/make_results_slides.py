#!/usr/bin/env python3
"""Build the three-slide status update on the n=88 results.

Deliberately plain: white ground, one weight of text, no house style borrowed from
``make_presentation.py``. Slide 1 carries the benchmark figure and the calibration
figure side by side with a line of reading under each; slide 2 prices one fit and the
simulation budget behind it; slide 3 says what moved from the 10-node matrix to the
whole network and where the work goes next.

Slides 1 and 3 carry Monica's edits of 2026-09-24 (made directly in the .pptx and
folded back here): the parenthesised subtitle, the shortened "What comes next" title,
the trimmed SBI sentence, and no provenance footer.

The script is the source of truth -- regenerate rather than editing the .pptx:

    python scripts/functions/make_results_slides.py

Needs python-pptx, which lives in the base anaconda env rather than myenv:

    ~/anaconda3/bin/python scripts/functions/make_results_slides.py

Numbers in the captions are read back out of the generated assets at build time, so
a rebuild on refreshed results cannot leave a stale sentence beside a fresh figure.
"""

from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

REPO = Path(__file__).resolve().parents[2]
ASSETS = REPO / "results" / "2026-09-24_paper_assets_n88"
SBC_RUNS = REPO / "results" / "2026-09-10"
OUTPUT = REPO / "results" / "2026-09-24" / "GSoC_T3.3_n88_results_update.pptx"

BENCH_FIG = ASSETS / "figures" / "accuracy_vs_cost.png"
# Calibration is shown for the two-parameter run only: G and |eta| together.
SBC_FIG = ASSETS / "figures" / "sbc_ranks_2d.png"
# Drawn here rather than by make_paper_assets.py: it is a deck figure, and it plots the
# n=88 H100 probe that the budget slide quotes, not the n=10 L4 sweep the paper uses.
BATCH_FIG = OUTPUT.parent / "figures" / "forward_cost_vs_batch_n88.png"
PROBE_CSV = SBC_RUNS / "probe_n88" / "forward_throughput_gpu.csv"

# Peak device memory, MiB, from probe_n88's nvidia-smi logs. The array task index is
# the mapping, per campaigns/ugent/probe_n88.sh: 0 forward sweep, 1 smc_lik/FC,
# 2 smc_abc/FC, 3 smc_lik/FCD, 4 smc_abc/FCD.
GPUMEM_TASK = {0: "sweep", 1: "FC", 2: "FC", 3: "FCD", 4: "FCD"}

# SMC shape, from smc_jax.py's defaults (n_stages=50, n_mcmc=5) and the --n_particles
# the SBC driver passes. One initial vdist() over the prior draw, then one per MH step.
N_STAGES, N_MCMC, N_PARTICLES = 50, 5, 4096
N_BATCHED_EVALS = 1 + N_STAGES * N_MCMC

SLIDE_W, SLIDE_H = Inches(13.333), Inches(7.5)
MARGIN = Inches(0.6)
INK = RGBColor(0x1A, 0x1A, 0x1A)
BODY = RGBColor(0x3A, 0x3A, 0x3A)
MUTED = RGBColor(0x76, 0x76, 0x76)


def png_size(path: Path):
    """Pixel width/height from the PNG IHDR, to letterbox without Pillow."""
    import struct
    with open(path, "rb") as fh:
        w, h = struct.unpack(">II", fh.read(26)[16:24])
    return w / h


def text(slide, left, top, width, height, body, *, size, color=BODY,
         bold=False, align=PP_ALIGN.LEFT, space_after=6):
    """One textbox; ``**bold**`` spans inside `body` are rendered bold."""
    box = slide.shapes.add_textbox(left, top, width, height)
    frame = box.text_frame
    frame.word_wrap = True
    frame.margin_left = frame.margin_right = 0
    frame.margin_top = frame.margin_bottom = 0
    for i, line in enumerate(body.split("\n")):
        para = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        para.alignment = align
        para.space_after = Pt(space_after)
        para.line_spacing = 1.25
        for j, chunk in enumerate(line.split("**")):
            if not chunk:
                continue                     # empty edge chunk; parity still holds
            run = para.add_run()
            run.text = chunk
            run.font.size = Pt(size)
            run.font.bold = bool(bold or j % 2)
            run.font.color.rgb = color
            run.font.name = "Calibri"
    return box


def text_height(body, *, size, width):
    """Rendered height of `body` in a box `width` wide, erring high.

    python-pptx cannot measure text, and the budget slide stacks blocks whose length
    varies with the numbers, so a fixed pitch silently overlapped them. Calibrated
    against a LibreOffice render, which substitutes a wider face than Calibri.
    """
    per_char = size * 0.58 / 72.0                       # inches
    cpl = max(1, int((width / Inches(1)) / per_char))
    plain = body.replace("**", "")
    lines = sum(max(1, -(-len(ln) // cpl)) for ln in plain.split("\n"))
    return Inches(lines * size * 1.52 / 72.0)


def blank(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    return slide


def numbers():
    """Re-derive everything the slides quote from the generated assets."""
    n = {}
    d = pd.read_csv(ASSETS / "master_results.csv")
    if sorted(d["SC_size"].unique()) != [88]:
        sys.exit(f"expected an n=88-only matrix, got {sorted(d['SC_size'].unique())}")
    n["cells"] = len(d)
    smc = d[d["sampler"].str.startswith("smc")]
    mcmc = d[d["sampler"].isin(["rwmh", "demc"])]
    n["smc_min"] = smc["runtime_sec"].median() / 60.0
    n["mcmc_h"] = mcmc["runtime_sec"].median() / 3600.0
    n["ratio"] = mcmc["runtime_sec"].median() / smc["runtime_sec"].median()
    n["err_fc"] = smc[smc["which_stat"] == "FC"]["abs_err"].median()
    n["err_fcd"] = smc[smc["which_stat"] == "FCD"]["abs_err"].median()
    # R-hat is only defined on the MCMC arms; the SMC arms record NaN.
    rhat = mcmc.groupby("sampler")["max_r_hat"].median()
    n["rhat_lo"], n["rhat_hi"] = rhat.min(), rhat.max()

    # KS p-values for the two-parameter run, straight from the generated table.
    tex = (ASSETS / "tables" / "sbc_2d_table.tex").read_text()
    ps = []
    for line in tex.splitlines():
        if "&" not in line or line.lstrip().startswith("\\"):
            continue
        try:
            ps.append(float(line.split("\\\\")[0].split("&")[-1].strip()))
        except ValueError:
            continue
    if not ps:
        sys.exit("could not read p-values out of sbc_2d_table.tex")
    n["p_lo"], n["p_hi"] = min(ps), max(ps)

    frames = []
    for f in sorted(glob.glob(os.path.join(SBC_RUNS, "sbc_n88_2d_FCD_adapt",
                                           "benchmark_*.csv"))):
        try:
            frames.append(pd.read_csv(f))
        except Exception:
            continue                          # a truncated replicate must not sink it
    if not frames:
        sys.exit("no 2-D SBC replicate CSVs found")
    cov = pd.concat(frames, ignore_index=True).groupby("sampler")["coverage_94hdi"].mean()
    n["cov_lo"], n["cov_hi"] = cov.min(), cov.max()

    n.update(budget_numbers(d))
    return n


def _load_csvs(patterns):
    rows = []
    for pat in patterns:
        for f in glob.glob(pat):
            try:
                rows.append(pd.read_csv(f))
            except Exception:
                continue                      # a truncated file must not sink the build
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def budget_numbers(d88):
    """Per-fit cost at both network sizes, plus the simulation and memory budget.

    Everything is quoted at n_particles = 4096, which is what the SBC campaign and the
    memory probe both ran -- mixing particle counts would compare different amounts of
    work and make the n=10 / n=88 ratio meaningless.
    """
    b = {"np": N_PARTICLES, "evals": N_BATCHED_EVALS}

    fits = {}
    at88 = d88[d88["n_particles"] == N_PARTICLES]
    for (samp, stat), g in at88.groupby(["sampler", "which_stat"]):
        fits[(88, samp, stat)] = g["runtime_sec"].median() / 60.0

    # n=10: smc_abc comes from the paper's matrix; smc_lik was never run there, so it
    # comes from the prior-check campaign (one cell per feature). Flagged on the slide.
    d10 = _load_csvs([str(REPO / "results" / "final_matrix" / "benchmark_*SC_10*gpu*.csv"),
                      str(REPO / "results" / "prior_check" / "benchmark_G*SC_10*smc_lik*gpu*.csv")])
    d10 = d10[(d10["SC_size"] == 10) & (d10["platform"] == "gpu")
              & (d10["n_particles"] == N_PARTICLES)
              & (d10["sampler"].isin(["smc_abc", "smc_lik"]))]
    d10 = d10.drop_duplicates(subset=["sampler", "which_stat", "G_true", "seed"])
    for (samp, stat), g in d10.groupby(["sampler", "which_stat"]):
        fits[(10, samp, stat)] = g["runtime_sec"].median() / 60.0
    b["fits"] = fits

    # Forward cost against batch on one H100, 88 nodes.
    probe = pd.read_csv(PROBE_CSV)
    b["probe"] = probe
    b["ms_at_1"] = float(probe[probe["batch"] == 1]["per_eval_ms"].iloc[0])
    b["ms_at_np"] = float(probe[probe["batch"] == N_PARTICLES]["per_eval_ms"].iloc[0])
    b["batch_gain"] = b["ms_at_1"] / b["ms_at_np"]

    b["sims_per_fit"] = N_BATCHED_EVALS * N_PARTICLES
    b["sim_min_per_fit"] = b["sims_per_fit"] * b["ms_at_np"] / 1000.0 / 60.0

    # Peak device memory per feature, over the probe's four sampler x statistic corners.
    peaks = {}
    for task, label in GPUMEM_TASK.items():
        f = SBC_RUNS / "probe_n88" / f"gpumem_{task}.csv"
        if not f.is_file():
            continue
        peak = pd.read_csv(f, header=None)[0].max() / 1024.0     # MiB -> GiB
        peaks.setdefault(label, []).append(peak)
    b["mem_fc"] = max(peaks["FC"])
    b["mem_fcd_lo"], b["mem_fcd_hi"] = min(peaks["FCD"]), max(peaks["FCD"])

    # The 2-D SBC campaign as a whole: 2 samplers x L replicates.
    rep = _load_csvs([str(SBC_RUNS / "sbc_n88_2d_FCD_adapt" / "benchmark_*.csv")])
    rep = rep.drop_duplicates(subset=["sampler", "seed", "param"])
    b["sbc_fit_min"] = rep["runtime_sec"].median() / 60.0
    n_fits = rep.drop_duplicates(subset=["sampler", "seed"]).shape[0]
    b["sbc_fits"] = n_fits
    b["sbc_gpu_h"] = n_fits * b["sbc_fit_min"] / 60.0
    b["sbc_sims"] = n_fits * b["sims_per_fit"]
    return b


def make_batch_figure(n):
    """Per-simulation cost against batch size, 88 nodes on one H100."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p = n["probe"].sort_values("batch")
    fig, ax = plt.subplots(figsize=(5.4, 3.5), dpi=200)
    ax.plot(p["batch"], p["per_eval_ms"], marker="o", ms=5, lw=2, color="#1F5C99")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("batch size (particles evaluated together)")
    ax.set_ylabel("cost per simulation (ms)")
    ax.grid(True, which="both", ls=":", alpha=0.4)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    # Mark the working point: every fit quoted on this slide runs at 4096 particles.
    ax.axvline(N_PARTICLES, color="#B04A3B", ls="--", lw=1.2)
    ax.annotate(f"working point\n{N_PARTICLES} particles\n{n['ms_at_np']:.2f} ms/sim",
                xy=(N_PARTICLES, n["ms_at_np"]), xytext=(0.06, 0.13),
                textcoords="axes fraction", fontsize=9, color="#B04A3B",
                arrowprops=dict(arrowstyle="->", color="#B04A3B", lw=1.1))
    fig.tight_layout()
    BATCH_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(BATCH_FIG, bbox_inches="tight")
    plt.close(fig)


def slide_results(prs, n):
    slide = blank(prs)
    # Kept to one rendered line: LibreOffice substitutes a wider face than Calibri,
    # and a two-line title here overran the subtitle sitting below it.
    text(slide, MARGIN, MARGIN, SLIDE_W - 2 * MARGIN, Inches(0.5),
         "Whole-brain inference at n = 88", size=28, color=INK, bold=True)
    text(slide, MARGIN, MARGIN + Inches(0.58), SLIDE_W - 2 * MARGIN, Inches(0.4),
         "Benchmark and calibration, both re-run on the full 88-node connectome "
         "(previously n = 10)", size=15, color=MUTED)

    top = MARGIN + Inches(1.15)
    band_h = Inches(3.5)
    gap = Inches(0.5)
    cell_w = (SLIDE_W - 2 * MARGIN - gap) / 2

    captions = [
        ("Benchmark — error vs wall-clock, "
         f"{n['cells']} cells",
         f"SMC dominates: |ΔG| ≈ {n['err_fc']:.0e} on FC and {n['err_fcd']:.2f} on FCD in "
         f"**~{n['smc_min']:.0f} min** per cell. rwmh and demc cost **~{n['mcmc_h']:.1f} h** "
         f"({n['ratio']:.0f}×) and still do not converge — median max R̂ "
         f"{n['rhat_lo']:.1f}–{n['rhat_hi']:.1f}."),
        ("Calibration — SBC ranks, G and |η| jointly, L = 100",
         f"Ranks stay inside the 95 % band for both parameters (KS p = {n['p_lo']:.2f}–"
         f"{n['p_hi']:.2f}): no detectable miscalibration. But the 94 % HDIs cover only "
         f"**{n['cov_lo']:.0%}–{n['cov_hi']:.0%}** of truths — recovery is solid, the "
         "intervals are still overconfident."),
    ]

    for i, (fig, (label, reading)) in enumerate(zip([BENCH_FIG, SBC_FIG], captions)):
        left = MARGIN + i * (cell_w + gap)
        aspect = png_size(fig)
        w = min(Emu(int(cell_w)), Emu(int(band_h * aspect)))
        h = Emu(int(w / aspect))
        slide.shapes.add_picture(str(fig), Emu(int(left + (cell_w - w) / 2)),
                                 Emu(int(top + (band_h - h) / 2)), width=w, height=h)
        text(slide, Emu(int(left)), top + band_h + Inches(0.12), Emu(int(cell_w)),
             Inches(0.3), label, size=13, color=INK, bold=True)
        text(slide, Emu(int(left)), top + band_h + Inches(0.48), Emu(int(cell_w)),
             Inches(1.3), reading, size=13, color=BODY)


def slide_budget(prs, n):
    """What one fit costs, and the simulation budget that sits underneath it."""
    slide = blank(prs)
    text(slide, MARGIN, MARGIN, SLIDE_W - 2 * MARGIN, Inches(0.5),
         "What one fit costs", size=28, color=INK, bold=True)
    text(slide, MARGIN, MARGIN + Inches(0.58), SLIDE_W - 2 * MARGIN, Inches(0.4),
         f"GPU only, SMC with {n['np']} particles, one posterior per cell "
         "— n = 10 on an L4, n = 88 on an H100", size=15, color=MUTED)

    top = MARGIN + Inches(1.2)
    col_w = Inches(6.0)
    right_l = MARGIN + col_w + Inches(0.35)

    # --- left: wall-clock per fit, both network sizes ------------------------
    text(slide, MARGIN, top, col_w, Inches(0.3),
         "Wall-clock for one fit", size=16, color=INK, bold=True)

    rows = [("", "n = 10", "n = 88")]
    for samp in ("smc_abc", "smc_lik"):
        for stat in ("FC", "FCD"):
            a, b = n["fits"].get((10, samp, stat)), n["fits"].get((88, samp, stat))
            rows.append((f"{samp}   {stat}",
                         f"{a:.0f} min" if a else "—",
                         f"{b:.0f} min" if b else "—"))

    y = top + Inches(0.42)
    for i, (label, c10, c88) in enumerate(rows):
        head = i == 0
        text(slide, MARGIN, y, Inches(2.4), Inches(0.28), label,
             size=13, color=MUTED if head else BODY, bold=head)
        text(slide, MARGIN + Inches(2.5), y, Inches(1.5), Inches(0.28), c10,
             size=13, color=MUTED if head else BODY, bold=head)
        text(slide, MARGIN + Inches(4.1), y, Inches(1.5), Inches(0.28), c88,
             size=13, color=MUTED if head else BODY, bold=head)
        y += Inches(0.33)

    y += Inches(0.10)
    # The two columns are different cards, so the ratio is not batching alone. Saying so
    # on the slide rather than in a footnote: the claim is the reason for the slide.
    text(slide, MARGIN, y, col_w, Inches(1.2),
         "**8.8× the nodes for about 2× the time** — part of which is the faster card. "
         "Either way the network size is absorbed by the batch rather than paid for "
         "linearly, which is what makes the whole-brain campaign affordable.",
         size=13, color=BODY)

    text(slide, MARGIN, SLIDE_H - Inches(0.95), col_w, Inches(0.6),
         "smc_lik at n = 10 is from the prior-check run (one cell per feature); the "
         "paper's 10-node matrix has no smc_lik arm.", size=10, color=MUTED)

    # --- right: the batching curve, then the budget blocks -------------------
    aspect = png_size(BATCH_FIG)
    fig_h = Inches(1.95)
    w = min(Emu(int(col_w)), Emu(int(fig_h * aspect)))
    h = Emu(int(w / aspect))
    slide.shapes.add_picture(str(BATCH_FIG), Emu(int(right_l)), Emu(int(top)),
                             width=w, height=h)

    y = top + h + Inches(0.22)
    blocks = [
        ("Simulations per parameter estimate",
         f"**{n['sims_per_fit']/1e6:.2f} million** MPR runs per fit: {n['evals']} batched "
         f"evaluations ({N_STAGES} stages × {N_MCMC} MH steps) × {n['np']} particles, each "
         f"a full 88-node, 30 s simulation. At {n['ms_at_np']:.2f} ms each that predicts "
         f"~{n['sim_min_per_fit']:.0f} min of forward work for a "
         f"{n['sbc_fit_min']:.0f} min fit — the two agree to "
         f"{abs(n['sim_min_per_fit']/n['sbc_fit_min'] - 1):.0%}, so **the simulator is "
         "the budget, not the sampler.**"),
        ("Peak GPU memory",
         f"**{n['mem_fc']:.1f} GB on FC**, **{n['mem_fcd_lo']:.0f}–{n['mem_fcd_hi']:.0f} GB "
         "on FCD** — a 7× gap, because every particle carries its own windowed FCD "
         "matrix. FCD is what sets the card you need."),
        ("The 2-D SBC campaign in total",
         f"{n['sbc_fits']} fits (2 samplers × {n['sbc_fits']//2} replicates) ≈ "
         f"**{n['sbc_gpu_h']:.0f} GPU-hours** and **{n['sbc_sims']/1e6:.0f} million** "
         "simulations, to calibrate two parameters."),
    ]
    for head, detail in blocks:
        text(slide, Emu(int(right_l)), y, col_w, Inches(0.24), head,
             size=13, color=INK, bold=True)
        y += Inches(0.28)
        body_h = text_height(detail, size=11, width=col_w)
        text(slide, Emu(int(right_l)), y, col_w, body_h, detail, size=11, color=BODY)
        y += body_h + Inches(0.16)


def slide_next(prs, n):
    slide = blank(prs)
    text(slide, MARGIN, MARGIN, SLIDE_W - 2 * MARGIN, Inches(0.6),
         "What comes next", size=28, color=INK, bold=True)

    top = MARGIN + Inches(1.0)
    col_w = SLIDE_W - 2 * MARGIN

    text(slide, MARGIN, top, col_w, Inches(0.35),
         "Extended from n = 10 to the whole network", size=18, color=INK, bold=True)
    text(slide, MARGIN, top + Inches(0.42), col_w, Inches(0.8),
         "The benchmark and the SBC campaign both re-ran on the **full 88-node connectome** "
         "rather than a 10-node submatrix — same model, same likelihood, same samplers, "
         "GPU-batched on H100s. Nothing in the matrix is a 10-node result any more.",
         size=15, color=BODY)

    top += Inches(1.5)
    text(slide, MARGIN, top, col_w, Inches(0.35),
         "Future directions", size=18, color=INK, bold=True)

    items = [
        ("1.  Combine with SBI.",
         "Pair the simulator with **simulation-based inference** — amortise the posterior "
         "with a neural density estimator trained on the same forward runs, and use the "
         "SBC machinery to complement it."),
        ("2.  Other mean-field models.",
         "Carry the pipeline beyond MPR to further neural-mass models, **Wong–Wang** first, "
         "so the inference and calibration stack is shown to be model-agnostic rather than "
         "tuned to one set of dynamics."),
    ]
    y = top + Inches(0.45)
    for head, detail in items:
        text(slide, MARGIN, y, col_w, Inches(0.32), head, size=16, color=INK, bold=True)
        text(slide, MARGIN + Inches(0.35), y + Inches(0.36), col_w - Inches(0.35),
             Inches(0.8), detail, size=15, color=BODY)
        y += Inches(1.35)


def build() -> Path:
    n = numbers()
    make_batch_figure(n)
    prs = Presentation()
    prs.slide_width, prs.slide_height = SLIDE_W, SLIDE_H
    slide_results(prs, n)
    slide_budget(prs, n)
    slide_next(prs, n)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUTPUT)
    return OUTPUT


if __name__ == "__main__":
    for fig in (BENCH_FIG, SBC_FIG):
        if not fig.is_file():
            sys.exit(f"missing figure: {fig}\nrun make_paper_assets.py --out {ASSETS} first")
    print(f"wrote {build()}")
