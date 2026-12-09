#!/usr/bin/env python3
"""Build a slide deck walking through the paper, one figure per slide.

Every figure that ``paper/main.tex`` includes appears here in the order the paper
uses it, with a title and a two-or-three-line reading of what it shows. Text-only
slides fill the gaps where a Results subsection has no figure (NUTS, the 88-node
scaling, the ABC tolerance) so the narrative does not jump.

Regenerate after the figures change:

    python scripts/functions/make_presentation.py

Requires python-pptx. The output path is the repo root.
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

REPO = Path(__file__).resolve().parents[2]
FIGDIR = REPO / "paper" / "figures"
OUTPUT = REPO / "GSoC_T3.3_paper_presentation.pptx"

# --- geometry ---------------------------------------------------------------
SLIDE_W, SLIDE_H = Inches(13.333), Inches(7.5)  # 16:9
MARGIN = Inches(0.55)

# --- palette ----------------------------------------------------------------
INK = RGBColor(0x1B, 0x26, 0x38)  # titles
BODY = RGBColor(0x33, 0x3D, 0x4E)  # body text
MUTED = RGBColor(0x6B, 0x75, 0x86)  # captions, footers
ACCENT = RGBColor(0x1F, 0x5C, 0x99)  # rule under the title, section slides
PAPER = RGBColor(0xFF, 0xFF, 0xFF)
SECTION_BG = RGBColor(0x1B, 0x26, 0x38)


def wrapped_lines(text: str, *, size_pt: float, width_emu, bold: bool = False) -> int:
    """How many rendered lines a string will take in a box of this width.

    python-pptx cannot measure text, and the figure slides need the header height
    before they can size the picture, so we estimate from an average glyph width.
    Erring high only costs a little whitespace; erring low overlaps the figure.
    """
    # Calibrated against a LibreOffice render, which substitutes a wider face than
    # Calibri. Deliberately the pessimistic end: PowerPoint will wrap no worse.
    per_char = size_pt * (0.62 if bold else 0.58) / 72.0  # inches
    chars_per_line = max(1, int((width_emu / Inches(1)) / per_char))
    # Emphasis markers are stripped before rendering, so they must not be counted --
    # otherwise a heavily marked-up caption reserves height it never uses.
    measured = strip_marks(text)
    return sum(max(1, -(-len(line) // chars_per_line)) for line in measured.split("\n"))


def line_pitch(size_pt: float):
    """Height one rendered line occupies, including leading."""
    return Inches(size_pt * 1.52 / 72.0)


def png_aspect(path: Path) -> float:
    """Width/height from the PNG IHDR, so we can letterbox without Pillow."""
    with open(path, "rb") as fh:
        header = fh.read(26)
    width, height = struct.unpack(">II", header[16:24])
    return width / height


def emit_runs(para, text, *, size, color, bold=False, italic=False):
    """Add `text` to a paragraph, turning **...** spans into bold runs.

    Emphasis is marked inline in the source strings so a caption stays one literal
    and the bolding survives regeneration. Parity of the split index decides: odd
    chunks sat between a pair of markers.
    """
    for i, chunk in enumerate(text.split("**")):
        if not chunk:
            continue                        # empty edge chunk; parity still holds
        run = para.add_run()
        run.text = chunk
        run.font.size = Pt(size)
        run.font.bold = bool(bold or i % 2)
        run.font.italic = bool(italic)
        run.font.color.rgb = color
        run.font.name = "Calibri"


def strip_marks(text: str) -> str:
    """Text as it will render, for width measurement: markers occupy no space."""
    return text.replace("**", "")


def add_textbox(slide, left, top, width, height, text, *, size, color, bold=False,
                align=PP_ALIGN.LEFT, italic=False, line_spacing=1.15):
    box = slide.shapes.add_textbox(left, top, width, height)
    frame = box.text_frame
    frame.word_wrap = True
    for i, line in enumerate(text.split("\n")):
        para = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        para.alignment = align
        para.line_spacing = line_spacing
        emit_runs(para, line, size=size, color=color, bold=bold, italic=italic)
    return box


def base_slide(prs):
    """A blank slide on a white ground."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = PAPER
    return slide


def slide_header(slide, title, kicker=None):
    """Title, optional kicker above it, and the accent rule. Returns the y below."""
    top = MARGIN
    if kicker:
        add_textbox(slide, MARGIN, top, SLIDE_W - 2 * MARGIN, Inches(0.26),
                    kicker.upper(), size=11, color=ACCENT, bold=True)
        top += Inches(0.30)
    title_w = SLIDE_W - 2 * MARGIN
    n_lines = wrapped_lines(title, size_pt=26, width_emu=title_w, bold=True)
    title_h = line_pitch(26) * n_lines + Inches(0.10)
    add_textbox(slide, MARGIN, top, title_w, title_h, title, size=26, color=INK, bold=True)
    top += title_h + Inches(0.07)
    rule = slide.shapes.add_shape(1, MARGIN, top, Inches(1.5), Emu(22860))  # 1 = rectangle
    rule.fill.solid()
    rule.fill.fore_color.rgb = ACCENT
    rule.line.fill.background()
    rule.shadow.inherit = False
    return top + Inches(0.22)


def figure_slide(prs, *, title, figure, caption, kicker=None, footer=None):
    """Title, the figure scaled to the free space, caption underneath.

    A near-square figure stacked over its caption ends up height-limited and small,
    which the multi-panel ones cannot afford. Those get the caption in a side column
    instead, so the figure can use the full height below the title.
    """
    aspect = png_aspect(FIGDIR / figure)
    if aspect < 2.05:
        return _side_caption_slide(prs, title=title, figure=figure, aspect=aspect,
                                   caption=caption, kicker=kicker, footer=footer)

    slide = base_slide(prs)
    top = slide_header(slide, title, kicker)

    caption_w = SLIDE_W - 2 * MARGIN
    caption_h = line_pitch(13) * wrapped_lines(caption, size_pt=13,
                                               width_emu=caption_w) + Inches(0.10)
    reserve = MARGIN + (Inches(0.45) if footer else Inches(0.05))
    avail_h = SLIDE_H - top - caption_h - reserve - Inches(0.10)
    avail_w = SLIDE_W - 2 * MARGIN

    width = min(avail_w, Emu(int(avail_h * aspect)))
    height = Emu(int(width / aspect))
    left = Emu(int((SLIDE_W - width) / 2))
    slide.shapes.add_picture(str(FIGDIR / figure), left, top, width=width, height=height)

    cap_top = top + height + Inches(0.10)
    add_textbox(slide, MARGIN, cap_top, caption_w, caption_h, caption, size=13, color=BODY)
    if footer:
        add_textbox(slide, MARGIN, SLIDE_H - Inches(0.42), SLIDE_W - 2 * MARGIN,
                    Inches(0.28), footer, size=10, color=MUTED, italic=True)
    return slide


def _side_caption_slide(prs, *, title, figure, aspect, caption, kicker, footer):
    """Figure left at full height, caption stacked in a narrow column on the right."""
    slide = base_slide(prs)
    top = slide_header(slide, title, kicker)

    text_w = Inches(3.9)
    gap = Inches(0.35)
    avail_h = SLIDE_H - top - MARGIN
    avail_w = SLIDE_W - 2 * MARGIN - text_w - gap

    width = min(avail_w, Emu(int(avail_h * aspect)))
    height = Emu(int(width / aspect))
    slide.shapes.add_picture(str(FIGDIR / figure), MARGIN, top, width=width, height=height)

    # The column is narrow, so a long caption plus a footer can run off the bottom.
    # Step the sizes down until the pair fits the height the figure already occupies.
    text_left = Emu(int(SLIDE_W - MARGIN - text_w))
    for cap_pt, foot_pt in ((14, 12), (13, 11), (12, 10.5), (11, 10)):
        cap_h = line_pitch(cap_pt) * wrapped_lines(
            caption, size_pt=cap_pt, width_emu=text_w) + Inches(0.10)
        foot_h = Inches(0) if not footer else (
            line_pitch(foot_pt) * wrapped_lines(
                footer, size_pt=foot_pt, width_emu=text_w) + Inches(0.10))
        if cap_h + foot_h + Inches(0.25) <= avail_h:
            break
    add_textbox(slide, text_left, top, text_w, cap_h, caption, size=cap_pt, color=BODY,
                line_spacing=1.25)
    if footer:
        add_textbox(slide, text_left, top + cap_h + Inches(0.25), text_w, foot_h,
                    footer, size=foot_pt, color=MUTED, italic=True, line_spacing=1.25)
    return slide


def multifigure_slide(prs, *, title, figures, caption, kicker=None):
    """Two or three figures side by side, bottom-aligned on a shared band."""
    slide = base_slide(prs)
    top = slide_header(slide, title, kicker)

    caption_w = SLIDE_W - 2 * MARGIN
    caption_h = line_pitch(13) * wrapped_lines(caption, size_pt=13,
                                               width_emu=caption_w) + Inches(0.10)
    avail_h = SLIDE_H - top - caption_h - MARGIN - Inches(0.35)
    gap = Inches(0.20)
    n = len(figures)
    cell_w = (SLIDE_W - 2 * MARGIN - gap * (n - 1)) / n

    placed = []
    for figure, label in figures:
        aspect = png_aspect(FIGDIR / figure)
        width = min(Emu(int(cell_w)), Emu(int(avail_h * aspect)))
        placed.append((figure, label, width, Emu(int(width / aspect))))

    band = max(h for *_, h in placed)
    # Centre the row as a group: with only two panels, one per equal-width cell, the
    # pair would sit at the far edges with a hole between them.
    row_w = sum(w for _, _, w, _ in placed) + gap * (n - 1)
    offset = (SLIDE_W - row_w) / 2
    for figure, label, width, height in placed:
        cell_left, left = offset, Emu(int(offset))
        offset += width + gap
        slide.shapes.add_picture(str(FIGDIR / figure), left,
                                 Emu(int(top + (band - height) / 2)),
                                 width=width, height=height)
        add_textbox(slide, Emu(int(cell_left)), top + band + Inches(0.04),
                    width, Inches(0.26), label, size=11, color=MUTED,
                    align=PP_ALIGN.CENTER)

    add_textbox(slide, MARGIN, top + band + Inches(0.34), SLIDE_W - 2 * MARGIN,
                caption_h, caption, size=13, color=BODY)
    return slide


def bullet_slide(prs, *, title, bullets, kicker=None, footer=None):
    slide = base_slide(prs)
    top = slide_header(slide, title, kicker)

    box = slide.shapes.add_textbox(MARGIN, top + Inches(0.15),
                                   SLIDE_W - 2 * MARGIN, SLIDE_H - top - Inches(1.0))
    frame = box.text_frame
    frame.word_wrap = True
    for i, (head, detail) in enumerate(bullets):
        para = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        para.space_after = Pt(14)
        para.line_spacing = 1.2
        bullet = para.add_run()
        bullet.text = "•  "
        bullet.font.size = Pt(18)
        bullet.font.color.rgb = ACCENT
        bullet.font.bold = True
        bullet.font.name = "Calibri"   # PowerPoint fills this in on save anyway
        run_head = para.add_run()
        run_head.text = head
        run_head.font.size = Pt(18)
        run_head.font.bold = True
        run_head.font.color.rgb = INK
        run_head.font.name = "Calibri"
        if detail:
            # Emphasis markers work here too, and bold is set explicitly rather than
            # left to inherit -- PowerPoint writes it out on save either way, so
            # stating it keeps a round-trip through the app diff-clean.
            emit_runs(para, "  " + detail, size=16, color=BODY, bold=False)
    if footer:
        add_textbox(slide, MARGIN, SLIDE_H - Inches(0.5), SLIDE_W - 2 * MARGIN,
                    Inches(0.3), footer, size=11, color=MUTED, italic=True)
    return slide


def section_slide(prs, *, number, title, subtitle):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = SECTION_BG
    add_textbox(slide, MARGIN + Inches(0.3), Inches(2.55), Inches(1.6), Inches(0.5),
                number, size=15, color=RGBColor(0x7F, 0xA9, 0xD4), bold=True)
    add_textbox(slide, MARGIN + Inches(0.3), Inches(2.95), SLIDE_W - 2 * MARGIN - Inches(0.6),
                Inches(0.9), title, size=38, color=PAPER, bold=True)
    add_textbox(slide, MARGIN + Inches(0.3), Inches(3.95), SLIDE_W - 2 * MARGIN - Inches(0.6),
                Inches(0.8), subtitle, size=16, color=RGBColor(0xB6, 0xC4, 0xD6))
    return slide


def title_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = SECTION_BG

    # Hard-wrapped rather than left to flow: at this size the first line of the real
    # title is a hair wider than the box, and one stray wrap pushes the whole block
    # down onto the author list.
    add_textbox(slide, MARGIN + Inches(0.4), Inches(1.45),
                SLIDE_W - 2 * MARGIN - Inches(0.8), Inches(1.9),
                "Transitioning from Simulation-Based\nInference to Automatic MCMC\n"
                "for Virtual Brain Inference",
                size=30, color=PAPER, bold=True, line_spacing=1.2)

    rule = slide.shapes.add_shape(1, MARGIN + Inches(0.4), Inches(3.45),
                                  Inches(2.2), Emu(28575))
    rule.fill.solid()
    rule.fill.fore_color.rgb = RGBColor(0x4F, 0x8C, 0xC8)
    rule.line.fill.background()
    rule.shadow.inherit = False

    add_textbox(slide, MARGIN + Inches(0.4), Inches(3.80),
                SLIDE_W - 2 * MARGIN - Inches(0.8), Inches(0.6),
                "Monica Paoletti,  Meysam Hashemi,  Amirhossein Esmaeili,  "
                "Ekaterina Zossimova,  Daniele Marinazzo",
                size=16, color=RGBColor(0xD8, 0xE2, 0xEE))
    add_textbox(slide, MARGIN + Inches(0.4), Inches(4.32),
                SLIDE_W - 2 * MARGIN - Inches(0.8), Inches(0.9),
                "SISSA Trieste  ·  INS Aix-Marseille  ·  "
                "Jülich Supercomputing Centre  ·  Ghent University",
                size=13, color=RGBColor(0x9F, 0xB2, 0xC8))

    add_textbox(slide, MARGIN + Inches(0.4), Inches(5.40),
                SLIDE_W - 2 * MARGIN - Inches(0.8), Inches(1.3),
                "Benchmarking batched gradient-free samplers — RWMH, DE-MC, slice,\n"
                "likelihood-tempered SMC and ABC-SMC — for inverting a "
                "Montbrió–Pazó–Roxin\nwhole-brain model in JAX, "
                "on accuracy, throughput and calibration.",
                size=15, color=RGBColor(0xB6, 0xC4, 0xD6), line_spacing=1.25)
    return slide


def build() -> Path:
    prs = Presentation()
    prs.slide_width, prs.slide_height = SLIDE_W, SLIDE_H

    title_slide(prs)

    # ---------------------------------------------------------------- setup --
    bullet_slide(
        prs,
        kicker="Introduction",
        title="Why inverting a whole-brain model is hard",
        bullets=[
            ("Expensive forward model.",
             "Coupled mesoscopic dynamics over long horizons, then a hemodynamic "
             "(Balloon–Windkessel) transformation to BOLD."),
            ("Chaotic dynamics.",
             "In the biologically interesting regimes the parameter → feature map "
             "is irregular and effectively non-differentiable."),
            ("Implicit likelihood.",
             "The observation is a summary statistic (FC or FCD), not the raw time "
             "series."),
            ("Consequence: gradient-based MCMC breaks.",
             "HMC / NUTS need a well-behaved gradient; on a chaotic simulator it "
             "explodes and step-size adaptation collapses."),
            ("Two responses.",
             "Simulation-based inference with neural density estimators (the VBI "
             "route) — or gradient-free Monte Carlo, which is what we pursue."),
        ],
    )

    bullet_slide(
        prs,
        kicker="Contributions",
        title="What this paper adds",
        bullets=[
            ("Batched, GPU-native samplers.",
             "RWMH, DE-MC, slice, likelihood-tempered SMC and ABC-SMC, each "
             "vectorized over the particle/chain axis with a single jax.vmap."),
            ("A head-to-head benchmark.",
             "{sampler} × {CPU, GPU} × {FC, FCD}, scored with "
             "hardware-agnostic metrics: ESS/s, split-R̂, recovery error, coverage."),
            ("Practical findings.",
             "NUTS is non-viable here; batching buys 141–239× throughput; the "
             "ABC tolerance must be calibrated to the noise scale."),
            ("Calibration, not only recovery.",
             "Simulation-based calibration over 100 replicates per sampler and "
             "feature — and the same check for G and η inferred jointly."),
        ],
    )

    bullet_slide(
        prs,
        kicker="Materials and methods",
        title="The setup in one slide",
        bullets=[
            ("Model.",
             "Montbrió–Pazó–Roxin mean-field at each node, coupled "
             "through subject-specific structural connectivity; BOLD via "
             "Balloon–Windkessel."),
            ("Free parameter.",
             "Global coupling G (reparameterized as z = log G), with η = –4.6 "
             "held fixed — except in the joint (G, η) study."),
            ("Features.",
             "Static functional connectivity (FC) and functional connectivity "
             "dynamics (FCD), with a Gaussian observation model."),
            ("Samplers.",
             "NUTS (finite-difference gradient) as baseline, against RWMH, DE-MC, "
             "slice, likelihood-tempered SMC and ABC-SMC."),
            ("Benchmark grid.",
             "10-node subnetwork, t_end = 30 000, G* ∈ {0.2, 0.33, 0.5, 0.7}; "
             "the full 88-node connectome is run separately."),
        ],
    )

    # ------------------------------------------------------- the model runs --
    section_slide(prs, number="01", title="The forward model",
                  subtitle="What the dynamics look like, and why batching is the whole story")

    figure_slide(
        prs,
        kicker="Figure 1",
        title="MPR dynamical regimes across the coupling range",
        figure="model_dynamics_sweepG_tend300000.png",
        caption="One row per ground-truth coupling G* (η = –4.6, t_end = 300 s, "
                "all 88 regions). Left: firing rate r(t) above the BOLD signal; right: "
                "the FC and FCD matrices computed from that BOLD. The **bistable switching "
                "at G* = 0.5 is what gives FCD its off-diagonal block structure** — "
                "absent in the asynchronous (0.2, 0.33) and saturated (0.7) regimes.",
        footer="All panels come from the JAX implementation, so the figure doubles as a "
               "check that the port reproduces the expected phenomenology.",
    )

    figure_slide(
        prs,
        kicker="Figure 2",
        title="Forward-model throughput: GPU batching vs CPU",
        figure="forward_throughput.png",
        caption="A single evaluation is faster on the CPU (0.71 s vs 3.43 s) — the tiny "
                "sequential simulation leaves the accelerator idle. **Batching reverses it:** "
                "**GPU wall-time is flat** at ≈2.9 s from B = 1 to B = 4096, so throughput "
                "grows linearly (0.29 → 1392 evals/s). **CPU throughput peaks at B ≈ 64 "
                "and then collapses** under core oversubscription.",
        footer="Crossover at B ≈ 16–32. At B = 4096, the batch every sampler here "
               "actually uses, the GPU delivers 135× the CPU's best throughput.",
    )

    figure_slide(
        prs,
        kicker="Figure 3",
        title="Simulation cost: JAX/GPU vs a Numba baseline",
        figure="sim_runtime_tend30000.png",
        caption="**Wall-clock cost** of N raw MPR simulations. The GPU curve is nearly flat up "
                "to 10³ simulations — a batch of 10³ fits in one device call, so it "
                "costs about what 10 cost — and the gap reaches 63× at 10⁴. "
                "The comparison is **against the strongest CPU baseline available**, not "
                "against JAX on CPU.",
    )

    # ------------------------------------------------------------ benchmark --
    section_slide(prs, number="02", title="The gradient-free benchmark",
                  subtitle="Throughput, recovery, cost — and whether the error bars are honest")

    bullet_slide(
        prs,
        kicker="Results",
        title="Gradient-based NUTS fails on the chaotic forward model",
        bullets=[
            ("On the GPU.",
             "Warm-up drives the step size toward collapse (~10⁻⁴) with "
             "trajectories of hundreds of leapfrog steps — extrapolating to hundreds "
             "of hours per run."),
            ("On the CPU cluster.",
             "The analogous cells reach the wall-time limit without completing."),
            ("Why, mechanistically.",
             "Autodiff returns the exact derivative of the realized trajectory; in a "
             "chaotic system that pathwise derivative is amplified roughly exponentially "
             "with the horizon, so it reports the fine structure of the loss, not its shape."),
            ("So we use finite differences.",
             "A secant across a window wide enough for that structure to average out — "
             "a deliberate smoothing choice, not a fallback. NUTS still fails."),
            ("Reported as non-viable.",
             "Which is itself the empirical motivation for going gradient-free."),
        ],
    )

    figure_slide(
        prs,
        kicker="Figure 4",
        title="Sampling throughput vs on-device batch width",
        figure="ess_scaling.png",
        caption="ESS/s by feature at G* = 0.2. Colour is the algorithm, marker the backend; "
                "lines join GPU cells only. Widening the batch from 64 to 4096 multiplies "
                "ESS/s by 38–89× at fixed budget — above the nominal 64×, "
                "because a wider ensemble also mixes better per draw. PyMC crosses sit two "
                "to three orders of magnitude below.",
        footer="Batch width means different things per family: chains for the Metropolis "
               "type, the particle cloud for SMC. Slice is drawn in two pieces — only "
               "its widest-batch cell is budget-matched.",
    )

    figure_slide(
        prs,
        kicker="Figure 5",
        title="Posterior recovery across regimes",
        figure="recovery_vs_G.png",
        caption="Posterior mean Ḡ against the true coupling G*, faceted by feature and "
                "backend. The grey line is the identity, so vertical distance is the error "
                "to scale. Likelihood SMC and DE-MC track G* monotonically. At the "
                "calibrated ε = 1, ABC follows the identity everywhere; at the "
                "uncalibrated ε = 10 (faded) the posterior collapses onto the prior and "
                "returns Ḡ ≈ 0.4–0.5 whatever the truth.",
        footer="The flat line is a property of the tolerance, not of the algorithm.",
    )

    figure_slide(
        prs,
        kicker="Figure 6",
        title="Accuracy against cost — every benchmark cell on one pair of axes",
        figure="accuracy_vs_cost.png",
        caption="Recovery error |ΔG| against wall-clock, log–log. Down and left is "
                "better on both axes. Cost is set by the budget rather than by the coupling, "
                "so each sampler's four points stack near-vertically and the height of that "
                "stack is its accuracy variability across regimes at fixed cost.",
        footer="The GPU panels put batched SMC near 0.7 ks at |ΔG| ~ 10⁻³, "
               "while no CPU cell costs less than ≈ 15 ks (≈ 4 hours).",
    )

    figure_slide(
        prs,
        kicker="Figure 7",
        title="Is the reported uncertainty honest?",
        figure="calibration_sd_vs_err.png",
        caption="Posterior standard deviation against the error actually made. |ΔG| is "
                "how wrong the answer was; sd is how unsure the sampler claimed to be. The "
                "grey line is sd = |ΔG|: above it the posterior is at least as wide as "
                "its own error, below it the sampler is more confident than it is right.",
        footer="Most cells are conservative — but four host-side ensemble cells on FCD "
               "report sd ≤ 0.001 while missing G* by 0.14–0.64. Being wrong is "
               "recoverable; being wrong with a near-zero posterior width is not.",
    )

    # ------------------------------------------------------------------ SBC --
    section_slide(prs, number="03", title="Simulation-based calibration",
                  subtitle="Not just “is the mean right?” but “is the whole posterior usable?”")

    bullet_slide(
        prs,
        kicker="Method",
        title="What SBC actually checks",
        bullets=[
            ("The procedure.",
             "Draw a ground truth from the prior, simulate data at it, fit the posterior, "
             "record the rank of the truth among the posterior draws. Repeat L = 100 times."),
            ("The test.",
             "If model, sampler and tolerance are mutually consistent those ranks are "
             "uniform. Bias tilts the rank ECDF; over-confidence makes it U-shaped; "
             "over-dispersion inverts the U."),
            ("The setup.",
             "Both GPU SMC samplers, both features, at the benchmark configuration "
             "(10 nodes, t_end = 30 000, 4096 particles), truths drawn from the same "
             "HalfNormal(0.5) prior the model uses — which is the validity condition."),
            ("The result.",
             "No detectable miscalibration in any of the four combinations: "
             "KS p = 0.86 and 0.87 on FCD, 0.69 and 0.68 on FC."),
        ],
    )

    figure_slide(
        prs,
        kicker="Figure 8",
        title="Per-replicate recovery over the SBC prior draws",
        figure="sbc_recovery.png",
        caption="Posterior mean against ground truth for each of the 100 replicates, one "
                "panel per sampler and feature; the bar is the central 94 % of that "
                "replicate's posterior. Truths are drawn from the prior, so the density "
                "along the axis is the HalfNormal(0.5) itself. Between 94 and 96 % of the "
                "bars contain their truth, against a nominal 94 %.",
        footer="On FCD the six misses are the same six for both samplers, and the two "
               "independent algorithms return near-identical posteriors — so the "
               "ambiguity lies in the features, not in the sampling.",
    )

    figure_slide(
        prs,
        kicker="Figure 9",
        title="Rank ECDFs: both SMC samplers stay calibrated on both features",
        figure="sbc_ranks.png",
        caption="Difference between the empirical CDF of the normalized ranks and the "
                "uniform CDF, L = 100 each. Colour is the sampler, line style the feature. "
                "The shaded region is the 95 % Kolmogorov–Smirnov band, so a curve "
                "leaving it is exactly a rejection at that level. All four wander within "
                "±0.05 of zero and show no tilt, U or inverted U.",
        footer="Operationally: a 94 % credible interval quoted from either sampler on a "
               "single dataset can be taken at face value — which is the situation in "
               "any real application.",
    )

    # ------------------------------------------------------------------- 2D --
    section_slide(prs, number="04", title="Inferring G and η jointly",
                  subtitle="What it costs to stop holding the excitability fixed")

    figure_slide(
        prs,
        kicker="Figure 10",
        title="Two-dimensional SBC: G stays calibrated, |η| does not",
        figure="sbc_ranks_2d.png",
        caption="Rank ECDF minus uniform for G (left) and |η| (right) when both are "
                "inferred jointly; L = 100 per sampler and feature. Every G curve stays "
                "inside the 95 % KS band (p = 0.24–0.49); three of the four |η| "
                "curves leave it (p = 0.004, 0.026, 0.031), only ABC-SMC on FCD surviving "
                "at p = 0.24.",
        footer="All three rejections fall on the same parameter, so this is systematic "
               "rather than multiplicity. Keeping the parameters in separate panels is the "
               "point — a pooled statistic would average the asymmetry away.",
    )

    figure_slide(
        prs,
        kicker="Figure 11",
        title="Why η is the harder coordinate",
        figure="joint_posterior.png",
        caption="Joint posteriors over (G, |η|) for three representative replicates "
                "(likelihood-SMC on FCD); dashed lines and the star mark the truth. The "
                "clouds are ridges with consistently positive correlation (r = +0.59, "
                "+0.77, +0.71): the data constrain a combination of coupling and "
                "excitability more tightly than either alone.",
        footer="The |η| marginal is a projection of that ridge — which is the "
               "mechanism behind its rank departures.",
    )

    figure_slide(
        prs,
        kicker="Figure 12",
        title="The rejection is a width problem, not an identifiability one",
        figure="sbc_recovery_2d.png",
        caption="Posterior mean against the prior-drawn truth for every replicate, rows by "
                "parameter and columns by sampler/feature cell. The |η| points track "
                "the identity closely (r = 0.95–0.99 in all four panels) and the "
                "posterior is 4–11× narrower than the prior it was drawn from, so "
                "the data are clearly informative about η.",
        footer="What fails is the width: bars cover the truth in 81–92 % of replicates "
               "against a nominal 94 %. η is usable as a nuisance parameter to "
               "marginalise over, but its own posterior should not be quoted.",
    )

    # --------------------------------------------------------------- scaling --
    section_slide(prs, number="05", title="Scaling, tolerance, and scope",
                  subtitle="The 88-node connectome, and the one constant that decides whether ABC works")

    bullet_slide(
        prs,
        kicker="Results",
        title="Scaling to the full network: FC gains, FCD does not",
        bullets=[
            ("The experiment.",
             "Both SMC samplers re-run on the full 88-node connectome at G* = 0.2, "
             "particle count held at 1024 so only network size changes."),
            ("FC improves by three orders of magnitude.",
             "|ΔG| falls from 3.5×10⁻² at 10 nodes to 1.5×10⁻⁵ "
             "(ABC-SMC) and 2×10⁻⁶ (likelihood SMC)."),
            ("FCD does not move at all.",
             "7.7–8.0×10⁻³ at 10 nodes against 8.6–8.9×10⁻³ at 88."),
            ("The reason is dimensional.",
             "FC is the upper triangle of an N×N matrix — 45 features at 10 nodes, "
             "3828 at 88. FCD is window-by-window, so its dimension is set by the horizon, "
             "not by N: 231 features either way."),
            ("And it is cheap.",
             "0.31 h against 0.21 h — a factor of 1.5 for an 8.8-fold increase in "
             "nodes, because the node dimension is absorbed into the same vectorized pass."),
        ],
        footer="A statement about the feature as configured here, not about FCD in "
               "principle: exposing the extra information needs a longer horizon or a "
               "re-tuned windowing, not a bigger network.",
    )

    bullet_slide(
        prs,
        kicker="Results",
        title="Tolerance, not method: calibrating ABC recovers the likelihood posterior",
        bullets=[
            ("At the default tolerance ABC looks like a failed method.",
             "Annealed only to σ_obs√m it is uninformative — posterior mean "
                "≈ 0.5 regardless of G*, acceptance ≈ 0.94."),
            ("One constant fixes it.",
             "Anneal to ε = σ_obs instead, at which the Gaussian ABC kernel is "
             "algebraically identical to the Gaussian likelihood: |ΔG| moves from "
             "0.251 to 0.031, an eightfold improvement with no change of algorithm, "
             "hardware or budget."),
            ("So a calibrated ABC is likelihood-tempered SMC.",
             "For a Gaussian observation model. ABC's value here is convenience and "
             "likelihood-free generality, not a distinct accuracy or speed advantage."),
            ("The apparent CPU/GPU accuracy gap was the tolerance.",
             "With ε calibrated and batch matched at 64, the two devices are "
             "indistinguishable (ratio 0.77–1.37, CPU ahead in four of eight cells). "
             "What the device buys is speed: 21.7 h on CPU against 0.75 ks on GPU."),
        ],
        footer="The most portable finding in the paper: reported ABC failures should be "
               "checked against the tolerance before they are attributed to the method.",
    )

    bullet_slide(
        prs,
        kicker="Scope of the claims",
        title="What has, and has not, been shown",
        bullets=[
            ("Calibration coverage.",
             "SBC covers the two GPU SMC samplers on both features (L = 100 each) and the "
             "joint (G, η) study — not the host-side samplers, and at 10 nodes only."),
            ("Benchmark size.",
             "Every benchmark cell is the 10-node subnetwork at t_end = 30 000; the "
             "88-node runs are reported separately rather than folded into the tables."),
            ("The controlled hardware comparison.",
             "Identical JAX code with only the device changed: all five batched samplers "
             "at batch 64, plus likelihood SMC at 256. Every remaining CPU cell is PyMC, "
             "so those gaps confound framework with device."),
            ("Dimensionality.",
             "G is the sole free parameter outside the two-dimensional study."),
        ],
    )

    # ------------------------------------------------------------ take-home --
    bullet_slide(
        prs,
        kicker="Discussion",
        title="Take-home messages",
        bullets=[
            ("Gradient-free is the practical route, not a fallback.",
             "For a stochastic, chaotic forward model with no available likelihood."),
            ("Cost is set by how well the sampler fills the device.",
             "38–89× in ESS/s between batch 64 and 4096. But the same code with only "
             "the device changed gives just 1.9–3.8× at batch 64 — the GPU is not "
             "intrinsically faster, it is faster once there is enough parallel work."),
            ("A sampler with no batch axis inherits none of this.",
             "PyMC cells cannot be rescued by moving them to a GPU: the chain loop lives "
             "in Python, so the ensemble never reaches the device."),
            ("Accuracy does not pay for the speed.",
             "Batched SMC recovers G to |ΔG| = 8×10⁻³ on FCD in about 12 "
             "minutes, against four hours or more for every PyMC cell."),
            ("The posteriors are trustworthy, and we checked.",
             "SBC finds no miscalibration for either SMC sampler on either feature."),
        ],
    )

    bullet_slide(
        prs,
        kicker="Discussion",
        title="Limitations and where this goes next",
        bullets=[
            ("Repeat SBC at 88 nodes.",
             "The FC result suggests the posterior is far tighter there, and calibration "
             "correspondingly harder to satisfy."),
            ("Widen the two-dimensional study.",
             "The current prior confines |η| to a factor of about 1.2; the interesting "
             "regime is the one where η is genuinely uncertain."),
            ("Run the pipeline on empirical BOLD.",
             "Where the model is misspecified and calibration on simulated data no longer "
             "guarantees honest intervals — the point at which these methods stop being "
             "benchmarked and start being used."),
            ("Flow-augmented samplers.",
             "The joint posteriors are ridges, and an isotropic local proposal fights the "
             "correlation. Normalizing flows learn the reparameterization from samples — "
             "differentiating only through the flow, never through the simulator. The SMC "
             "particle clouds are exactly the training data such a method consumes."),
        ],
    )

    # ------------------------------------------------------------- appendix --
    section_slide(prs, number="A", title="Supplementary figures",
                  subtitle="The remaining couplings, and the excitability sweeps")

    for tag, label in [("G02", "G* = 0.20"), ("G033", "G* = 0.33"),
                       ("G05", "G* = 0.50"), ("G07", "G* = 0.70")]:
        # The G* = 0.2 ESS panel is the body figure (Fig. 4), so it has no _G02 copy.
        figures = []
        if (FIGDIR / f"ess_scaling_{tag}.png").exists():
            figures.append((f"ess_scaling_{tag}.png", "Throughput vs batch width"))
        figures.append((f"accuracy_vs_cost_{tag}.png", "Accuracy against cost"))
        figures.append((f"calibration_sd_vs_err_{tag}.png", "Posterior sd vs error"))
        note = ("" if len(figures) == 3 else
                "  The throughput panel at this coupling is the body figure (Fig. 4).")
        multifigure_slide(
            prs,
            kicker="Supplement",
            title=f"Per-configuration benchmark at {label}",
            figures=figures,
            caption="The body figures restricted to one ground-truth coupling. "
                    "Conventions, colours, markers and axis limits are identical to the "
                    "body figures, so panels can be compared across couplings." + note,
        )

    figure_slide(
        prs,
        kicker="Supplement",
        title="Excitability sweep, full 88-node network (G = 0.5)",
        figure="eta_sweep_G0.5_SC88.png",
        caption="Rows are η; columns match Figure 1. Only η = –4.6 is alive: "
                "below it the network is silent (BOLD settles to a flat line, FC/FCD carry "
                "no structure), above it saturated. The live window is narrow — which "
                "is what makes η awkward to infer jointly with G from these features.",
    )

    figure_slide(
        prs,
        kicker="Supplement",
        title="The same sweep on the 10-node benchmark subnetwork (G = 0.5)",
        figure="eta_sweep_G0.5_SC10.png",
        caption="The live window has moved: the richest row is now η = –4.2 rather "
                "than –4.6, because SC = W/max(W) normalises by the largest edge, so the "
                "submatrix has different row sums and the same G is a weaker effective "
                "coupling. The ground truth η = –4.6 used throughout therefore sits "
                "at the very edge of the live region for the network the inference runs on.",
        footer="Read the BOLD traces rather than the matrices when comparing the two "
               "figures: a 10×10 FC estimated from noise looks textured even when the "
               "network is silent, simply because it has few entries.",
    )

    prs.save(OUTPUT)
    return OUTPUT


if __name__ == "__main__":
    if not FIGDIR.is_dir():
        sys.exit(f"figure directory not found: {FIGDIR}")
    path = build()
    print(f"wrote {path}")
