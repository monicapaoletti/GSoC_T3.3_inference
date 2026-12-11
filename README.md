# GSoC_T3.3_inference

Bayesian inference of the global coupling parameter **G** (and, in the 2-D runs, the
excitability **η**) in a whole-brain Montbrió–Pazó–Roxin (MPR) network model, benchmarking
gradient-free samplers (SMC, MCMC) against gradient-based NUTS, implemented in **JAX** for
GPU-batched execution. Built during Google Summer of Code 2025 (INCF), mentors Meysam
Hashemi, Katya Zossimova and Daniele Marinazzo. See `GSoC_final_submission.md` for the
formal submission writeup.

This README is a short version of the paper (`paper/`, a separate Overleaf project not
tracked in this repo — see [The paper](#the-paper)) with figures pulled from
`results/paper_figures/`, followed by a full reference for every script in
`scripts/functions/`.

## The model and the question, in short

Each brain region is an MPR neural mass, coupled to the others through the structural
connectome (scaled by **G**) and mapped to a BOLD signal through a Balloon–Windkessel
model. Depending on **G**, the decoupled node sits in a low-activity *down* state, a
high-activity *up* state, or — in between — is **bistable**, switching between the two
under noise. That switching is what gives the network's functional connectivity dynamics
(FCD) their characteristic block structure; static functional connectivity (FC) alone
cannot see it.

![Phase diagram](results/paper_figures/phase_diagram.png)

*Figure 1 (paper Fig. 1).* Left: FCD fluidity swept finely over G, peaking sharply where
the bistable regime is widest. Right: the decoupled node's fixed points from the
mean-field analysis — stable down/up branches and the unstable saddle between them — with
the basin-size asymmetry that makes the switching regime detectable in FCD.

![Model dynamics](results/paper_figures/model_dynamics_sweepG_tend300000.png)

*Figure 2 (paper Fig. 2).* One representative $G^\star$ per regime — down (0.2), switching
(0.5), up (0.7) — showing regional firing rates, BOLD traces, and the resulting FC/FCD
matrices. The off-diagonal block structure in FCD only appears for the switching regime.

![Feature distributions](results/paper_figures/feature_sweep_violin.png)

*Figure 3 (paper Fig. 3).* Full distributions (not just summary bars) of FC off-diagonal
values, FCD values, firing rate and BOLD standard deviation, across the three regimes —
the quantitative counterpart to Figure 2.

Fitting **G** (and η) to FC/FCD from fMRI-like data is hard: the signal-to-noise ratio is
low, recordings are long, and the bistable forward model has noise-driven transitions
between attractors, so autodiff gradients through the simulation tend to explode
(confirmed in this repo — see `mpr_jax.py`'s `grad_horizon`). The project's central
contribution is therefore a **hardware-accelerated, batched** formulation of several
gradient-free samplers (particles or chains evaluated in one vectorized forward pass),
benchmarked against NUTS and against each other for both accuracy and GPU/CPU throughput,
then checked for calibration with simulation-based calibration (SBC), not just recovery
error.

![Experimental workflow](results/paper_figures/experimental_workflow.png)

*Figure 4 (paper Fig. 4).* The computational workflow for a single benchmark cell: ground
truth → forward simulation → FC/FCD feature → sampler → posterior → recovery/calibration
metrics. `scripts/functions/mpr_jax_numpyro.py` runs one cell; `scripts/functions/sbc_run.py`
loops it over SBC replicates; both are what the tutorial notebooks below actually drive.

![Simulation runtime](results/paper_figures/sim_runtime_tend30000.png)

*Figure 6 (paper Fig. 6).* Forward-simulation cost (not yet batched) is markedly *higher*
on GPU than CPU at this scale — the scan is small and sequential, so the GPU sits mostly
idle. The GPU only wins once the forward pass is vmap-batched over many particles/chains
(see the ESS/s scaling figures the benchmark produces), which is exactly what the
batched samplers above exploit.

![SBC 2D recovery](results/paper_figures/sbc_recovery_2d.png)

*Figure 16 (paper Fig. 16).* Per-replicate posterior-mean recovery for the joint $(G,\eta)$
problem on the 88-node connectome: how close the posterior mean lands to the true value
across the SBC prior draws, for both samplers and both features. Recovery error alone is
not sufficient evidence of a trustworthy posterior — pair it with the rank-ECDF SBC check
(paper Fig. 14) before trusting it; a collapsed/overconfident posterior can still show
small recovery error.

![Accuracy vs cost](results/paper_figures/accuracy_vs_cost.png)

*Figure 10 (paper Fig. 10).* Every benchmark cell (sampler × feature × coupling) as one
point: recovery accuracy against wall-clock cost, for the 88-node connectome — the figure
the sampler recommendation in the paper is actually read off.

The headline finding (see the paper abstract for the precise statement): at the 10-node
scale the batched gradient-free samplers are calibrated on both features; at the 88-node
scale, FC-based inference looks *more* confident but SBC shows that confidence is a
collapsed, overconfident posterior rather than real information gain, while FCD-based
inference stays only mildly (and genuinely) miscalibrated. Read `paper/main.tex` for the
full argument, limitations and discussion.

## Repository layout

```
GSoC_T3.3_inference/
├── data/                    # Structural connectivity (public SC matrices, weights) + a
│                            #   cached 11-value G sweep used by the notebooks' caching
├── results/                 # Run outputs. Only four subfolders are tracked in git:
│   ├── mpr_jax/                                  #   -> scripts/notebooks/mpr_jax.ipynb
│   ├── inference_grid_search_and_optimization/   #   -> .../inference_grid_search_and_optimization.ipynb
│   ├── montecarlo_algorithms_benchmarking/       #   -> .../montecarlo_algorithms_benchmarking.ipynb
│   └── paper_figures/                            #   the figures embedded above
│                            # Everything else under results/ is a local, gitignored run.
├── scripts/
│   ├── notebooks/           # Tutorial notebooks (see below)
│   ├── functions/           # Core simulation, inference and plotting code (see below)
│   └── campaigns/           # Cluster-specific SLURM/bash drivers for the real campaigns;
│                            #   see scripts/campaigns/README.md for per-script rationale
├── paper/                   # Gitignored clone of the Overleaf manuscript project
├── container/               # Pinned environment: laptop dev container + cluster image;
│                            #   see container/HOWTO.md
├── GSoC_final_submission.md
└── CLAUDE.md                # Working notes for AI-assisted development on this repo
```

### Tutorial notebooks (`scripts/notebooks/`)

Three polished notebooks, each self-contained and runnable from a laptop. Every cell
caches its outputs under `results/<notebook_name>/`: it first looks for the cached file
and only re-runs the simulation if it is missing, so re-running a notebook top-to-bottom
after the first time is fast.

- **`mpr_jax.ipynb`** — the simulation notebook. Loads the structural connectome, runs
  single forward simulations, then an 11-value G sweep (0.0–1.0) reproducing paper
  Figures 1–3 from the same cached sweep data.
- **`inference_grid_search_and_optimization.ipynb`** — grid-search inference of G against
  FC/FCD, on both a small (10-node) and the whole (88-node) connectome, plus a
  `scipy.optimize.minimize_scalar`-based optimization section as a faster alternative to
  the grid.
- **`montecarlo_algorithms_benchmarking.ipynb`** — a toy-scale tour of the real benchmarking
  pipeline: it drives `mpr_jax_numpyro.py` and `sbc_run.py` as subprocesses (the same way
  the real campaigns do), just with a small network and small sampler budgets, covering
  all six samplers, both features, and a 2-D SBC run. Read this one first if you want to
  know how to run the actual code yourself.

## The paper

`paper/` is a separate, gitignored Overleaf clone (it will not compile locally —
`elsarticle.cls` is missing). Tables and figures under it are generated, not hand-written:
regenerate them with `scripts/functions/make_paper_assets.py` (and the individual
`plot_*.py` scripts below), not by editing the `.tex`/`.png` output directly.

## Cloned before 2026-09-20?

The history was rewritten (commit authors only — no file content changed), so `git pull`
will not work. Instead:

```bash
git fetch origin
git reset --hard origin/main                      # no local commits (discards local changes)
git rebase --onto origin/main <base> <branch>     # or this, to keep local commits
```

## `scripts/functions/` reference

Every file here is either part of the model/inference core, a figure/table generator for
the paper, or a benchmarking driver. `.sh` files are SLURM batch scripts (cluster-specific
— see `CLAUDE.md` for which cluster is usable for what).

### Core model

| File | What it is | How to use it |
|---|---|---|
| `mpr.py` | MPR whole-brain model, Numba implementation (from the [VBI](https://github.com/ins-amu/vbi) package). Kept as the CPU reference the JAX port is checked against. | `import mpr`; see `benchmarking_simuations.py` for a usage example. |
| `mpr_jax.py` | MPR whole-brain model in JAX: stochastic Heun integration + Balloon–Windkessel BOLD mapping, nested-scan for memory efficiency, a `fast_bold` flag (~1.4× speedup, feature-preserving), and `grad_horizon` (truncated BPTT) for when an honest autodiff gradient is wanted instead of one that explodes through the chaotic regime. This is the model every inference script below builds on. | `from mpr_jax import MPR_sde`; `MPR_sde.create(params).run(...)`. |
| `FCD.py` | Reference (non-JAX) FCD extraction, from the VBI/`vbi` lineage. Kept for cross-checking. | `import FCD`. |
| `FCD_jax.py` | JAX FCD/FC extraction: `extract_FCD_jax` (sliding-window correlation-of-correlations), `precompute_shift_and_starts` (window geometry, with a `stride1` option matching `vbi`'s windowing), `fluidity` (the variance statistic swept in Fig. 1). | `from FCD_jax import extract_FCD_jax, precompute_shift_and_starts`. |
| `paper_style.py` | One shared matplotlib style (fonts, colors, regime color convention) so every paper figure looks consistent. | `import paper_style` at the top of any `plot_*.py`/`make_*.py` script. |
| `utils.py` | Project paths: `PROJECT_ROOT`, `RESULTS_ROOT`, `DATA_ROOT`, and `results_folder()` (today-dated results directory). | `import utils; utils.results_folder()`. |

### Inference engines

| File | What it is | How to use it |
|---|---|---|
| `mcmc_jax.py` | JAX-native, chain-vmapped gradient-free MCMC: random-walk Metropolis (`rwmh`), DE-Metropolis (`demc`), slice sampling (`slice`) — all chains evaluated in one vmapped forward pass. | Called internally by `mpr_jax_numpyro.py --sampler {rwmh,demc,slice}`. |
| `smc_jax.py` | JAX-native, particle-vmapped Sequential Monte Carlo: likelihood-tempered SMC (`smc_lik`) and ABC-SMC (`smc_abc`). The other half of the project's "batched samplers" contribution. | Called internally by `mpr_jax_numpyro.py --sampler {smc_lik,smc_abc}`. |
| `mpr_jax_numpyro.py` | **The main inference entry point.** Runs one (sampler × feature × coupling) benchmark cell end to end: simulate ground truth → extract FC/FCD → fit G (optionally also η) → save posterior + timing/recovery metrics. Supports NumPyro NUTS/HMC/HMCECS/SGLD/SGHMC, BlackJAX NUTS/Pathfinder, and the JAX-native samplers above. | `python mpr_jax_numpyro.py --sampler smc_lik --which_stat FCD --G 0.5 --SC_type data --SC_size 10 --t_end 30000 --tr 1 --cut 10 --n_particles 200 --n_stages 15 --n_mcmc 5 --fast_bold --save_dir <dir>`. Run `--help` for the full flag list (gradient controls, standardization, ABC/eta options, etc.). |
| `mpr_jax_pymc.py` | Same inference problem (FC + FCD), implemented against PyMC+JAX instead of NumPyro — the comparison point for "which PPF" rather than "which sampler". | `python mpr_jax_pymc.py --help`. |
| `benchmark_utils.py` | Shared sampler-benchmark metrics (recovery error, ESS, calibration diagnostics) used identically by `mpr_jax_numpyro.py` and `mpr_jax_pymc.py`, so every sampler/backend is scored the same way. | Imported by the two scripts above; not run directly. |

### Calibration

| File | What it is | How to use it |
|---|---|---|
| `sbc_run.py` | Simulation-based calibration (Talts et al. 2018) driver: draws `L` replicates from the prior, runs `mpr_jax_numpyro.py`'s inference on each, and aggregates posterior ranks. Resumes automatically (skips a replicate whose output already exists). Supports the 2-D (G, η) joint case via `--infer_eta`. | `python sbc_run.py --L 100 --sampler smc_lik --which_stat FCD --SC_size 88 --infer_eta --out_dir <dir>`. |
| `sbc_grid.py` | Grid-posterior SBC for the 1-D (G-only) problem: the *exact* posterior from a dense grid, no sampler involved — the ground truth SBC is checked against. | `python sbc_grid.py --help`. |

### Early-stage grid search and benchmarking

These predate the batched-sampler work; kept because the grid-search notebook
(`inference_grid_search_and_optimization.ipynb`) still exercises the same idea at toy
scale, and the SLURM scripts are the production-scale versions of it.

| File | What it is | How to use it |
|---|---|---|
| `grid_search_fc.py` / `grid_search_fcd.py` | Infer G by a dense grid search minimizing a KS/KL distance between simulated and observed FC (resp. FCD), rather than sampling a posterior. | `python grid_search_fc.py --true_g 0.5 --t_end 300000`. |
| `grid_search_fc.sh` / `grid_search_fcd.sh` | SLURM wrappers for the two scripts above (Leonardo-specific; see `CLAUDE.md`). | `sbatch grid_search_fc.sh`. |
| `benchmarking_simuations.py` | Numba vs. JAX runtime comparison for the raw forward model (no inference). | `python benchmarking_simuations.py`. |
| `benchmarking_simuations.sh` / `benchmarking_simuations_gpu.sh` | SLURM wrappers for the above, CPU and GPU respectively. | `sbatch benchmarking_simuations_gpu.sh`. |
| `benchmark_sweep_ulysses.sh` | CPU benchmark sweep (ulysses): the full {PyMC, NumPyro} × sampler × {FC, FCD} × grad-method matrix as a SLURM job array, one cell per node. | `sbatch benchmark_sweep_ulysses.sh`. |

### Throughput and scaling measurements

| File | What it is | How to use it |
|---|---|---|
| `microbench_batch.py` | Does `jax.vmap(forward_fn)` over a batch of G-values stay flat in wall-time as batch size grows (i.e., does batching actually fill the GPU)? | `python microbench_batch.py --help`. |
| `sim_batch_throughput.py` | Batch-size sweep for the raw MPR simulation (no inference): JAX-CPU vs JAX-GPU throughput. | `python sim_batch_throughput.py --help`. |
| `run_gpu_pool.py` | Two-GPU work-queue runner for the doslis multi-process GPU batching benchmark (CUDA MPS required — see `scripts/campaigns/mps_ctl.sh`). | `python run_gpu_pool.py --help`. |
| `plot_forward_throughput.py` | Builds paper Fig. 5 (forward-model GPU vs CPU throughput) from `microbench_batch.py`'s saved CSVs. | `python plot_forward_throughput.py --outdir <measurement_dir> --out <dest>`. |
| `plot_sim_batch_throughput.py` | Overlays JAX-CPU vs JAX-GPU throughput from `sim_batch_throughput.py`'s CSVs. | `python plot_sim_batch_throughput.py --help`. |
| `plot_sim_runtime.py` | Builds paper Fig. 6 (raw simulation cost, Numba vs JAX) from a saved `.npz` measurement. | `python plot_sim_runtime.py --npz <file> --t_end 30000 --out <dest>`. |
| `plot_cpu_working_set.py` | Supplementary figure: why CPU forward-model throughput plateaus with batch width (the batch×nodes≈640 working-set effect, not core oversubscription). | `python plot_cpu_working_set.py --help`. |
| `plot_ess_scaling.py` | ESS/second against on-device batch width, per sampler — the figure the paper's throughput claims are read off (replaces two earlier, weaker figures). | `python plot_ess_scaling.py --master <master_results.csv> --out <dest> --name ess_scaling.png [--G <g>] [--pool_G]`. |
| `plot_sampler_bars.py` | The benchmark comparison as bar charts, one panel per metric, for a quick cross-sampler look. | `python plot_sampler_bars.py --help`. |

### Paper figure generators

| File | What it is | How to use it |
|---|---|---|
| `plot_phase_diagram.py` | Builds paper Fig. 1: empirical FCD fluidity sweep (left) + analytical mean-field fixed-point/bifurcation diagram (right), solving the decoupled node's quartic fixed-point equation. | `python plot_phase_diagram.py --out <dest>`. |
| `plot_fluidity_sweep.py` | Computes the fine G-sweep of FCD fluidity that Fig. 1's left panel plots (run once, cached, then reused by `plot_phase_diagram.py`). | `python plot_fluidity_sweep.py --out <dest>`. |
| `plot_model_dynamics.py` | Builds paper Fig. 2 (and the eta-sweep supplementary figures): regional firing rates, BOLD traces, FC/FCD matrices, one row per regime. | `python plot_model_dynamics.py --out <dest>` (add `--eta <values>` for an eta sweep instead of a G sweep). |
| `plot_feature_sweep.py` | Earlier (bar-chart) version of Fig. 3: the four summary features against coupling. | `python plot_feature_sweep.py --help`. |
| `plot_feature_sweep_dist.py` | Current Fig. 3: full violin distributions (not bars) of FC/FCD/firing-rate/BOLD-sd across regimes. | `python plot_feature_sweep_dist.py --out <dest>`. |
| `make_workflow_diagram.py` | Builds paper Fig. 4: the computational-workflow box diagram for the Experimental Setup section. | `python make_workflow_diagram.py --out <dest>`. |
| `make_paper_assets.py` | Aggregates every benchmark CSV (`master_results.csv`) into the paper's recovery/accuracy/calibration/SBC figures and LaTeX tables in one pass — the main results→manuscript pipeline. | `python make_paper_assets.py --results <results_root> --out <paper_dir>`. Run with `~/anaconda3/envs/myenv/bin/python` per `CLAUDE.md`. |
| `make_paper_figures.sh` | The figure-by-figure regeneration recipe mapping every `\includegraphics` in `main.tex` to the exact command that produces it (default: fast figures from stored measurements + `git commit`/push to Overleaf; `--slow` also re-runs the simulations behind Figs. 1–2/eta sweeps; `--no-publish` skips the Overleaf push). Predates the Fig. 1 phase-diagram insertion, so its figure-number comments lag the current numbering — the mapping of script→output file is still correct. | `bash make_paper_figures.sh --no-publish` to check locally before ever pushing. |

### Slide deck and intro figures

| File | What it is | How to use it |
|---|---|---|
| `make_presentation.py` | **Source of truth for the slide deck** (`GSoC_T3.3_paper_presentation.pptx`): one slide per figure, walking through the paper. Any change to the deck goes into this script *and* regenerates the `.pptx`, never the other way around. | `python make_presentation.py`. |
| `make_results_slides.py` | A three-slide status-update deck specifically on the n=88 results (used for interim progress updates, not the full deck). | `python make_results_slides.py`. |
| `make_intro_figures.py` | Two small schematic figures for the deck's introductory slide. | `python make_intro_figures.py`. |

### Larter–Breakspear side comparison (Leonardo-only)

Kept for now; flagged for eventual removal once the comparison is written up — not part of
the MPR/G-inference pipeline above.

| File | What it is | How to use it |
|---|---|---|
| `lb_jax.py` | Larter–Breakspear whole-brain model in JAX, ported to be bit-comparable with an EBRAINS/TVB CUDA reference kernel (not the textbook Larter/Breakspear equations). | `import lb_jax`. |
| `lb_quick_compare.py` | One LB simulation from the CUDA kernel and from `lb_jax.py`, plotted side by side. | `python lb_quick_compare.py --help`. |
| `bench_lb_cuda_vs_jax.py` | Runtime/accuracy comparison between the CUDA kernel and `lb_jax.py` on the same GPU. | `python bench_lb_cuda_vs_jax.py --help`. |
