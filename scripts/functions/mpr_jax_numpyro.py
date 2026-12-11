#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Runnable inference script for your FC model using Numpyro + JAX.
Now automatically appends parameter tags to all saved outputs.
"""

import sys
import os
import time
import warnings
from copy import deepcopy
import argparse

import numpy as np
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg") 
import networkx as nx
import seaborn as sns
import pandas as pd
import time

import arviz as az
import numpyro as npr
from numpyro import plate
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, HMC, HMCECS, Predictive, init_to_value#, Pathfinder
import blackjax
from blackjax.sgmcmc.gradients import grad_estimator
from numpyro.infer.util import initialize_model


# local modules
import utils
from FCD_jax import *
import mpr_jax
mpr_jax = __import__("mpr_jax")
import json
from benchmark_utils import benchmark_metrics
from smc_jax import run_tempered_smc, run_abc_smc
from mcmc_jax import run_parallel_rwmh, run_demc, run_slice

# ------------------ Argument parser ------------------
def parse_args():
    parser = argparse.ArgumentParser(description="Run MPR JAX NumPyro inference")

    # Model/simulation parameters
    parser.add_argument("--G", type=float, default=0.33)

    # Statistics
    parser.add_argument("--which_stat", type=str, default="FCD")

    # scale the next three parameters together 
    parser.add_argument("--t_end", type=int, default=3000)
    parser.add_argument("--tr", type=int, default=5)
    parser.add_argument("--cut", type=int, default=10)
    parser.add_argument("--slice_max_expand", type=int, default=4,
                        help="slice stepping-out bound; cost is 2*max_expand+max_shrink "
                             "likelihood evals PER STEP (worst case, always paid under vmap)")
    parser.add_argument("--slice_max_shrink", type=int, default=10,
                        help="slice shrinkage bound; see --slice_max_expand. Old 10/20 "
                             "defaults = 40 evals/step and left R-hat ~2.95 unconverged")

    # These three were DEAD: wrapper_fcd, make_forward_fn and the starts precompute all
    # hardcoded wwidth=30, olap=0.94, so the flags parsed and were ignored. They are live
    # now, and the defaults are set to the hardcoded values (NOT the old --olap 0.5, which
    # never took effect) so every existing result reproduces byte-for-byte.
    parser.add_argument("--wwidth", type=int, default=30,
                        help="FCD sliding-window length, in samples of the decimated BOLD.")
    parser.add_argument("--maxWindows", type=int, default=200)
    parser.add_argument("--olap", type=float, default=0.94,
                        help="FCD window overlap. At the 0.94 default the shift is 2 "
                             "samples, so neighbouring windows share 28 of 30 points and "
                             "the FCD matrix is largely redundant -- which the Gaussian "
                             "likelihood then treats as independent evidence. Lowering it "
                             "trades feature count for independence.")

    # Inference settings
    parser.add_argument("--obs_err", type=float, default=1.0,
                        help="Gaussian likelihood sigma on the (FC/FCD) features. Default 1.0 "
                             "matches vbjax's dist.Normal(mu, 1); kept identical across scripts.")
    parser.add_argument("--n_prior", type=int, default=100)
    parser.add_argument("--n_warmup", type=int, default=20)
    parser.add_argument("--n_samples", type=int, default=20)
    parser.add_argument("--n_chains", type=int, default=1)
    parser.add_argument("--chain_method", type=str, default="vectorized",
                    choices=["parallel", "vectorized", "sequential"],
                    help="NumPyro NUTS chain execution: 'vectorized' vmaps chains on-device "
                         "(fills the GPU -> more chains ~free); 'parallel' spawns host "
                         "processes (CPU-style); 'sequential' one after another.")
    # --- bounded gradient-based controls (nuts/hmc): keep the chaotic-gradient cost finite ---
    parser.add_argument("--max_tree_depth", type=int, default=10,
                    help="NUTS: cap the trajectory at 2^depth leapfrogs (bounds per-step cost).")
    parser.add_argument("--target_accept", type=float, default=0.8,
                    help="target acceptance for step-size adaptation; lower (e.g. 0.6) "
                         "reduces step-size collapse in the chaotic regime.")
    parser.add_argument("--hmc_num_steps", type=int, default=10,
                    help="HMC: fixed number of leapfrog steps per iteration.")
    parser.add_argument("--fixed_step_size", type=float, default=None,
                    help="if set, use this fixed step size and DISABLE adaptation "
                         "(fixed-step HMC / floored NUTS -> avoids the collapse entirely).")
    parser.add_argument("--scale", type=float, default=1.0,
                        help="scale of the HalfNormal(scale) prior on G. Was type=int, "
                             "which silently made every sub-unit prior unexpressible -- "
                             "--scale 0.5 parsed as an error and 0.9 would truncate. "
                             "G is a free multiplier on a max-normalised SC, so the prior "
                             "has no physical ceiling; scale controls where its mass sits.")
    parser.add_argument("--sampler", type=str, default="pathfinder",
                    choices=["nuts", "hmc", "hmcecs", "sgld", "sghmc", "pathfinder",
                             "blackjax", "smc_lik", "smc_abc", "rwmh", "demc", "slice"],
                    help="nuts=NumPyro NUTS, hmcecs=HMC with Energy Conserving Subsampling "
                         "(Gibbs over which FC/FCD components are scored each step), "
                         "sgld/sghmc=BlackJAX Stochastic Gradient Langevin/HMC (same "
                         "FC/FCD-component subsampling idea, no Metropolis correction), "
                         "blackjax=BlackJAX NUTS, pathfinder=BlackJAX "
                         "Pathfinder VI, smc_lik=JAX likelihood-tempered SMC, smc_abc=JAX "
                         "ABC SMC, rwmh=JAX parallel-chain RW-Metropolis, demc=JAX "
                         "DE-Metropolis, slice=JAX slice sampling (all GPU chain-vmapped).")
    parser.add_argument("--subsample_size", type=int, default=None,
                    help="hmcecs/sgld/sghmc: how many of the n_obs FC/FCD components to "
                         "score per step. Required for those samplers; ignored otherwise.")
    parser.add_argument("--num_blocks", type=int, default=4,
                    help="hmcecs only: partition the subsample into this many blocks, "
                         "updating one per step (numpyro.infer.HMCECS's num_blocks).")
    parser.add_argument("--step_size", type=float, default=None,
                    help="sgld/sghmc only: fixed step size (no adaptation, no Metropolis "
                         "correction -- these are approximate samplers by construction). "
                         "Required; no safe default exists since it depends on the "
                         "likelihood's curvature in z=log(G) space, which itself depends "
                         "on subsample_size and obs_err.")
    parser.add_argument("--sg_num_integration_steps", type=int, default=10,
                    help="sghmc only: leapfrog steps per outer step (BlackJAX's "
                         "num_integration_steps).")
    # --- batched-SMC controls (smc_lik / smc_abc); n_particles is the batched axis ---
    parser.add_argument("--n_particles", type=int, default=1000,
                    help="SMC particle-cloud size (the on-device vmap batch).")
    parser.add_argument("--n_stages", type=int, default=50,
                    help="SMC tempering stages (lambda 0->1, or eps schedule length).")
    parser.add_argument("--n_mcmc", type=int, default=5,
                    help="random-walk MH moves per SMC stage.")
    parser.add_argument("--rw_step", type=float, default=0.1,
                    help="log-space random-walk proposal scale for the SMC MH move.")
    parser.add_argument("--std_ref_G", type=float, default=None,
                    help="Compute the feature standardisation at THIS fixed G instead of "
                         "the run's own --G. Default (None) reproduces the historical "
                         "behaviour, which derives the centring and scaling from the "
                         "replicate's ground truth -- a quantity SBC requires to be the "
                         "same for every replicate. Set it to a fixed reference to test "
                         "whether that dependence is what breaks calibration at 88 nodes.")
    parser.add_argument("--profile_grid", type=int, default=0,
                    help="DIAGNOSTIC, no sampling: evaluate the exact log-likelihood and "
                         "the ABC distance on this many values of G, write them beside the "
                         "other outputs, and exit. It answers a question no sampler can: "
                         "where does the LIKELIHOOD itself peak relative to the truth? If "
                         "its optimum sits off G_true, the miscalibration is in the "
                         "forward/statistic/likelihood and every sampler is exonerated. "
                         "Uses the identical obs, standardisation, seed and forward as a "
                         "real run, which is why it lives here and not in a separate "
                         "script that could drift from the pipeline.")
    parser.add_argument("--profile_gmax", type=float, default=None,
                    help="upper end of the --profile_grid sweep (default 4x --G, min 0.05).")
    parser.add_argument("--profile_gmin", type=float, default=None,
                    help="lower end of the sweep (default 1e-4). The default [1e-4, 4G] "
                         "window is USELESS for measuring a small displacement: at 61 "
                         "points its spacing is 0.02-0.08, coarser than the ~0.011 bias "
                         "it would be measuring, and worse, linspace(1e-4, 4G, 61) has a "
                         "node at exactly G+7.5e-5, so it reports 'peak at the truth' "
                         "whenever the peak is merely near it. Pass a tight window around "
                         "the truth to resolve the offset instead.")
    parser.add_argument("--adapt_rw", action="store_true",
                    help="tune the SMC random-walk scale toward 0.234 acceptance instead "
                         "of holding --rw_step fixed (--rw_step then only starts it). At "
                         "88 nodes the fixed 0.1 accepted 0.2%% of smc_lik moves in the "
                         "2-D run, leaving 254-419 unique particles of 4096 while the "
                         "weight ESS still read ~4000. OFF by default: a run with it on "
                         "is only comparable against other runs with it on.")
    parser.add_argument("--adapt_rw_rate", type=float, default=1.0,
                    help="Robbins-Monro gain of that adaptation (see --adapt_rw).")
    parser.add_argument("--abc_eps0", type=float, default=None,
                    help="smc_abc initial (large) epsilon; default = median prior distance.")
    parser.add_argument("--abc_eps_target", type=float, default=None,
                    help="smc_abc final epsilon; default = obs_err * sqrt(n_features).")
    parser.add_argument("--abc_fresh_noise", action="store_true",
                    help="smc_abc only: every simulation draws NEW simulator noise instead of "
                         "reusing the observed data's own noise seed (frozen noise, the "
                         "default). The forward then no longer knows the noise that made "
                         "the data, as on real data. With the Gaussian kernel at "
                         "eps=obs_err this ABC targets the exact posterior of "
                         "obs = sim(theta, fresh noise) + N(0, obs_err^2) (Wilkinson 2013), "
                         "which is how --noisy_obs builds the observed -- but the kernel "
                         "value now fluctuates with the noise, so expect low acceptance "
                         "unless --abc_eps_target is raised or --abc_n_noise averaged. "
                         "Recorded as sampler 'smc_abc_fresh'. OFF by default.")
    parser.add_argument("--abc_n_noise", type=int, default=1,
                    help="with --abc_fresh_noise: noise draws per particle. The kernel is "
                         "averaged over them (log-mean-exp), an unbiased estimate of the ABC "
                         "likelihood, so the sampler stays valid while its variance drops "
                         "~1/K. Costs K forward runs per evaluation.")
    parser.add_argument("--smc_move", type=str, default="rw", choices=["rw", "demc"],
                    help="within-stage SMC kernel: 'rw' = multiplicative random walk "
                         "(default, unchanged); 'demc' = tempered DE-MC, i.e. the "
                         "ensemble-difference proposal drawn from the particle cloud. "
                         "Recorded as sampler '<smc_lik|smc_abc>_demc' so it is a "
                         "separate benchmark row, not a retuning of the parent.")

    # Misc
    parser.add_argument("--save_dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=int(time.time()))
    # SC matrix type
    parser.add_argument("--SC_type", type=str, default="data",
                    help="Type of structural connectivity: 'sim' for simulated, 'data' for real data")
    parser.add_argument("--SC_size", type=int, default=88,
                        help="Number of nodes if using simulated SC") #change to 6 or 10 for small networks

    # --- gradient-based knobs (see mpr_jax.py) ---
    parser.add_argument("--grad_horizon", type=int, default=0,
                        help="Truncated-BPTT horizon in neural steps (0=full BPTT). ~200 tames chaotic gradient explosion.")
    parser.add_argument("--clip_mode", type=str, default="hard", choices=["hard", "soft", "none"],
                        help="Derivative bounding in f_mpr: hard=jnp.clip, soft=tanh (smooth, gradient-friendly), none=unbounded.")
    parser.add_argument("--fast_bold", action="store_true",
                        help="Integrate BOLD once per rv_decimate block (approx, ~1.4x faster).")
    parser.add_argument("--fcd_stride1", action=argparse.BooleanOptionalAction, default=True,
                        help="Use vbi-style FCD windowing (shift=1 sample) instead of the "
                             "overlap-fraction shift; pairs with the hardcoded triu offset k=30. "
                             "Pass --no-fcd_stride1 to revert to the prior overlap windowing.")
    parser.add_argument("--fc_eps", type=float, default=0.0,
                        help="Stabilise FC/FCD correlation denominator (e.g. 1e-6) to keep gradients finite.")
    parser.add_argument("--fcd_band", type=int, default=0,
                        help="Keep only FCD lags in [k, k+FCD_BAND) instead of every lag >= k "
                             "(k=30). The default k=30 cut is NOT scale-invariant: at 51 windows "
                             "it keeps ~18%% of the FCD matrix, at 861 windows ~93%%, so FCD "
                             "features are not the same statistic across t_end. Banding fixes the "
                             "lag range in physical time so long-t_end runs stay comparable. "
                             "0 (default) = old behaviour, every lag >= k.")
    parser.add_argument("--infer_eta", action="store_true",
                        help="Infer the MPR excitability eta jointly with G (2-D "
                             "posterior) instead of holding it at its default -4.6. "
                             "eta is NEGATIVE but the samplers work in z=log(theta) and "
                             "need positive support, so what is actually sampled is the "
                             "MAGNITUDE eta_mag = -eta > 0; results are reported as "
                             "eta_mag. Supported for smc_lik/smc_abc/demc only -- slice "
                             "and the gradient-based samplers are still scalar-only.")
    parser.add_argument("--eta", type=float, default=-4.6,
                        help="GROUND-TRUTH excitability the synthetic data is generated "
                             "at (the model stores eta negative). Distinct from "
                             "--eta_prior_scale, which is the width of the PRIOR when "
                             "eta is inferred. Needed for a 2-D SBC, where the truth "
                             "varies per replicate.")
    parser.add_argument("--eta_prior_scale", type=float, default=0.5,
                        help="sigma of the LogNormal(log 4.6, sigma) prior on eta_mag. "
                             "LogNormal rather than HalfNormal: it is positive, centred "
                             "on the default |eta|=4.6, and does not pile mass at 0.")
    parser.add_argument("--eta_center", type=float, default=4.6,
                        help="MEDIAN |eta| of the LogNormal prior when eta is inferred. "
                             "MUST be a fixed constant, never the run's own --eta: SBC "
                             "requires every replicate to be fitted under the SAME prior "
                             "the truths were drawn from. This used to default to the "
                             "run's ground truth (ETA_MAG_DEFAULT), which re-centred the "
                             "prior on the truth in every replicate and made the 2-D SBC "
                             "test something other than calibration.")
    parser.add_argument("--save_draws", action="store_true",
                        help="Save the posterior draws of each parameter to draws_<TAG>.npz. "
                             "The run otherwise persists only the ArviZ SUMMARY, which is not "
                             "enough for rank-based diagnostics such as SBC.")
    # --- likelihood feature scaling (mirror of mpr_jax_pymc.py) ---
    parser.add_argument("--fisher_z", action=argparse.BooleanOptionalAction, default=True,
                        help="arctanh (Fisher z) on correlation features: variance-stabilizes and "
                             "unbounds them so a fixed-sigma Gaussian is well-specified (no extra sims).")
    parser.add_argument("--standardize_features", action=argparse.BooleanOptionalAction, default=True,
                        help="Z-score each feature by its scatter across noise seeds so obs_err is a "
                             "unit-scale sigma and FC/FCD are comparable (applied to model + observed).")
    parser.add_argument("--n_ref_seeds", type=int, default=8,
                        help="Noise seeds for the per-feature scatter estimate (--standardize_features).")
    parser.add_argument("--noisy_obs", action=argparse.BooleanOptionalAction, default=True,
                        help="Add N(0, obs_err) to the synthetic observed data so it is a genuine "
                             "draw from the model (needed for honest calibration).")
    parser.add_argument("--keep_negative_fc", action=argparse.BooleanOptionalAction, default=True,
                        help="Keep negative (anti-)correlations instead of the default ReLU.")
    parser.add_argument("--grad_method", type=str, default="autodiff", choices=["fd", "autodiff"],
                        help="Gradient for NUTS/BlackJAX: autodiff (exact; explodes for G gtrsim 0.37 in "
                             "this model's chaotic regime -- that is now the default experiment, not a "
                             "bug to route around) or fd=central finite differences via custom_vjp "
                             "(bounded everywhere, kept available, no longer the default as of "
                             "2026-12-03: it showed no accuracy advantage over autodiff below the "
                             "chaotic threshold and costs 2x the forward sims per step).")
    parser.add_argument("--fd_h", type=float, default=1e-2, help="Finite-difference step for grad_method=fd.")

    return parser.parse_args()


# ------------------ Timer decorator ------------------
def timer(func):
    def wrapper_timer(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        print(f"{func.__name__} took {time.time() - start:.2f} seconds")
        return result
    return wrapper_timer


# ------------------ Wrapper ------------------
def _fisher_z(v, eps=1e-4):
    """Fisher z-transform arctanh(r): variance-stabilizes correlation features and
    maps [-1,1]->R so a fixed-sigma Gaussian likelihood is well-specified. Mirrors
    mpr_jax_pymc._fisher_z. Applied inside the forward so the FD gradient sees it."""
    return jnp.arctanh(jnp.clip(v, -1.0 + eps, 1.0 - eps))


def _apply_theta(par, theta):
    """Write a parameter vector into the model dict.

    theta is either a scalar G (1-D, the historical case) or [G, eta_mag]. eta is stored
    NEGATED because the MPR excitability is negative (-4.6) while the samplers require
    positive support; see --infer_eta.
    """
    t = jnp.atleast_1d(jnp.asarray(theta))
    par["G"] = t[0]
    if t.shape[0] > 1:
        par["eta"] = -t[1] * jnp.ones_like(jnp.asarray(par["eta"]))
    return par


def _fcd_indices(n_win, k=30, band=0):
    """Indices of the FCD entries used as features.

    band=0 reproduces the original `triu_indices(n_win, k=30)`: every lag >= k. That
    cut is not scale-invariant -- the number of windows grows with t_end, so the SAME
    k keeps ~18% of the matrix at 51 windows but ~93% at 861. Two runs at different
    t_end then compare different statistics.

    band>0 keeps only lags in [k, k+band), i.e. a diagonal strip, which fixes the lag
    range in physical time and makes long-t_end FCD comparable to short-t_end FCD.
    """
    # Built with NUMPY, not jnp: n_win comes from a static array shape, so these are
    # compile-time constants. Selecting with a jnp boolean mask instead raises
    # NonConcreteBooleanIndexError the moment the forward is traced/jitted.
    if band <= 0:
        rows, cols = np.triu_indices(n_win, k=k)
    else:
        rows, cols = np.triu_indices(n_win, k=k)
        keep = (cols - rows) < (k + band)
        rows, cols = rows[keep], cols[keep]
    return jnp.asarray(rows), jnp.asarray(cols)

@timer
def wrapper_fc(G, par, cut, tr, starts, nn, grad_horizon=0, fast_bold=False, eps=0.0,
               fisher_z=False, keep_negative=False, fcd_band=0):   # fcd_band unused (no windows)
    par = deepcopy(par)
    par = _apply_theta(par, G)
    sde = mpr_jax.MPR_sde.create(par)
    data = sde.run({}, record_rv=False, fast_bold=fast_bold, grad_horizon=grad_horizon)
    bold_d = data["bold_d"]

    FC_full = get_fc(bold_d[int(cut):].T, eps=eps, keep_negative=keep_negative)   # <<< ensure int(cut)
    #print(FC_full)
    tri_idx = jnp.triu_indices(FC_full.shape[0], k=1)
    v = FC_full[tri_idx]
    return _fisher_z(v) if fisher_z else v

@timer
def wrapper_fcd(G, par, cut, tr, starts, nn, grad_horizon=0, fast_bold=False, eps=0.0,
                fisher_z=False, keep_negative=False, fcd_band=0, wwidth=30, olap=0.94):
    par = deepcopy(par)
    par = _apply_theta(par, G)
    sde = mpr_jax.MPR_sde.create(par)
    data = sde.run({}, record_rv=False, fast_bold=fast_bold, grad_horizon=grad_horizon)
    bold_d = data["bold_d"]

    bold_d_sub = bold_d[cut::tr].T

    # non-jitted extract (we're already inside numpyro's traced/jitted model, and
    # this lets eps be a concrete float for the stabilised correlation)
    FCD_full = extract_FCD_jax(bold_d_sub, starts, nn, wwidth=wwidth, olap=olap, eps=eps, keep_negative=keep_negative)
    #print(FCD_full)
    tri_idx = _fcd_indices(FCD_full.shape[0], k=30, band=fcd_band)
    v = FCD_full[tri_idx]
    return _fisher_z(v) if fisher_z else v


# ------------------ per-feature scatter (for --standardize_features) ------------------
def feature_reference_scatter(par, which_stat, cut, tr, starts, nn,
                              fast_bold=False, eps=0.0, n_ref=8, base_seed=10_000,
                              fcd_band=0, wwidth=30, olap=0.94,
                              fisher_z=False, keep_negative=False):
    """Per-feature mean/std of the FC/FCD statistic over n_ref noise seeds. Mirrors
    mpr_jax_pymc.feature_reference_scatter; extraction matches wrapper_fc/fcd so the
    standardized features stay congruent with model + observed."""
    wrap = wrapper_fc if which_stat == "FC" else wrapper_fcd
    reps = []
    for i in range(n_ref):
        p = dict(par); p["seed"] = base_seed + i
        # fcd_band MUST match the model's: this scatter standardises the features, so
        # an unbanded reference against a banded forward is a straight shape mismatch
        # (345696 vs 24495 at t_end=300000) that only appears at long horizons.
        _kw = {} if which_stat == "FC" else {"wwidth": wwidth, "olap": olap}
        v = wrap(G=p["G"], par=p, cut=cut, tr=tr, starts=starts, nn=nn, fcd_band=fcd_band, **_kw,
                 grad_horizon=0, fast_bold=fast_bold, eps=eps, fisher_z=fisher_z,
                 keep_negative=keep_negative)
        reps.append(np.asarray(v, dtype=np.float32))
    reps = np.stack(reps, 0)
    mu = reps.mean(0).astype(np.float32)
    sd = np.maximum(reps.std(0, ddof=1), 1e-6).astype(np.float32)
    return mu, sd


# ------------------ Forward model (shared by NumPyro NUTS + BlackJAX) ------------------
def make_forward_fn(par, which_stat, cut, tr, starts, nn, grad_horizon=0, fcd_band=0,
                    fast_bold=False, eps=0.0, grad_method="fd", fd_h=1e-2,
                    fisher_z=False, keep_negative=False, wwidth=30, olap=0.94,
                    keyed=False):
    """Return forward_fn(G) -> flat FC/FCD statistic, matching wrapper_fc/fcd.
    keyed=True returns forward(G, key) with the noise taken from `key` (no gradient).

    grad_method="autodiff": plain JAX forward (autodiff gradient — unreliable in
    the chaotic regime). grad_method="fd": wraps the forward in jax.custom_vjp so
    that jax.grad returns the CENTRAL FINITE-DIFFERENCE gradient (valid because the
    noise is frozen). This lets NumPyro/BlackJAX NUTS run on-device with the
    reliable FD gradient instead of the exploding autodiff one."""
    base = dict(par)
    _wwidth, _olap = wwidth, olap

    def raw(G, key=None):
        # key=None: the noise comes from base["seed"] (frozen, the historical behaviour).
        # A key draws that realisation instead (--abc_fresh_noise).
        p = _apply_theta(dict(base), G)
        sde = mpr_jax.MPR_sde.create(p, key=key)
        bold = sde.run({}, record_rv=False, fast_bold=fast_bold, grad_horizon=grad_horizon)["bold_d"]
        if which_stat == "FC":
            F = get_fc(bold[int(cut):].T, eps=eps, keep_negative=keep_negative)
            v = F[jnp.triu_indices(F.shape[0], k=1)]
        else:
            sub = bold[cut::tr].T
            F = extract_FCD_jax(sub, starts, nn, wwidth=_wwidth, olap=_olap, eps=eps, keep_negative=keep_negative)
            v = F[_fcd_indices(F.shape[0], k=30, band=fcd_band)]
        return _fisher_z(v) if fisher_z else v

    if keyed:
        return raw
    if grad_method == "autodiff":
        return raw

    @jax.custom_vjp
    def fwd(G):
        return raw(G)

    def fwd_fwd(G):
        return raw(G), G                       # save G for the backward pass

    def fwd_bwd(G, ct):
        # Central FD (frozen noise -> valid). The two +/-h simulations are run in
        # ONE vmapped call, so on GPU they execute in parallel (and XLA fuses them
        # on CPU) instead of two sequential sims per leapfrog step.
        both = jax.vmap(raw)(jnp.stack([G + fd_h, G - fd_h]))  # (2, m)
        jacv = (both[0] - both[1]) / (2.0 * fd_h)              # d(stat)/dG, (m,)
        return (jnp.vdot(ct, jacv),)                           # scalar cotangent wrt G

    fwd.defvjp(fwd_fwd, fwd_bwd)
    return fwd


# ------------------ Helpers ------------------
def calcula_map(chains_):
    params_map = []
    for i in range(int(chains_.shape[0])):
        y = np.asarray(chains_[i])
        y = y[np.isfinite(y)]                       # a diverged sampler (e.g. pathfinder)
        if y.size == 0:                             # can produce all-NaN chains; record
            params_map.append(float("nan"))         # NaN instead of crashing np.histogram
            continue
        hist, bin_edges = np.histogram(y, bins=50)
        x_value_at_peak = (bin_edges[np.argmax(hist)] + bin_edges[np.argmax(hist) + 1]) / 2
        params_map.append(x_value_at_peak)
    return params_map


def plot_trace_chains(mcmc, theta_true, var_names, savepath=None):
    #az_obj = az.from_numpyro(mcmc)
    out = az.plot_trace(
        #az_obj,
        mcmc,
        var_names=var_names,
        compact=True,
        kind="trace",
        backend_kwargs={"layout": "constrained", "figsize": (6, 3 * len(var_names))},
    )
    if isinstance(out, tuple):
        fig, axes = out
    else:
        axes = np.atleast_2d(out)
        fig = axes[0, 0].figure

    axes = np.atleast_2d(axes)
    for i, true_val in enumerate(theta_true):
        for ax in [axes[i, 0]]:
            ax.axvline(x=true_val, color="red", linestyle="--")
        for ax in [axes[i, 1]]:
            ax.axhline(y=true_val, color="red", linestyle="--")

    fig.suptitle("Posterior samples", fontsize=16)
    fig.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=300, bbox_inches="tight")
        print(f"Trace plot saved to: {savepath}")
    plt.close(fig)


def plot_posterior_pooled(var_names, theta_true, prior_predictions, chains_pooled, title, savepath=None):
    params_map_pooled = calcula_map(chains_pooled)
    n_params = len(var_names)
    fig, ax = plt.subplots(nrows=n_params, ncols=1, figsize=(6, 4 * n_params))
    if n_params == 1:
        ax = [ax]
    for i, prm in enumerate(var_names):
        a = ax[i]
        a.set_xlabel(prm)
        a.axvline(theta_true[i], color='r', linestyle='--', label='true')
        a.axvline(params_map_pooled[i], color='lightblue', linestyle='--', lw=2, label='MAP')
        if prior_predictions is not None and prm in prior_predictions:
            sns.kdeplot(prior_predictions[prm], ax=a, color='lime', alpha=0.5, lw=2, label='prior', fill=True)
        sns.kdeplot(chains_pooled[i, :], ax=a, color='darkblue', alpha=0.2, lw=2, label='posterior', fill=True)
        a.legend()
    fig.suptitle(title, fontsize=18)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    if savepath:
        fig.savefig(savepath, dpi=300, bbox_inches='tight')
        print(f"Pooled posterior plot saved to: {savepath}")
    plt.close(fig)
    return fig, ax


# ------------------ Model ------------------
# HMCECS (--sampler hmcecs) needs the observation plate to carry a subsample_size so it
# has a data axis to Gibbs-update over; every other sampler leaves data["subsample_size"]
# unset and gets the exact same full-batch plate as before (bit-for-bit unchanged).
# Subsampling the FC/FCD feature vector itself as the "data": the Gaussian likelihood is
# literally a sum over these components regardless of how correlated they are, so the
# subsampling estimator stays unbiased for that sum -- see the discussion with Monica,
# 2026-12-03, on why correlation affects estimator variance, not validity.
def model_fc(data, prior_specs):
    FC_obs = data["FC_obs"]
    n_obs = FC_obs.shape[0]
    G = npr.sample("G", dist.HalfNormal(scale=prior_specs['scale_G']))#dist.Beta(2.0, 3.0)
    FC_hat_flat = data["forward_fn"](G)   # config-baked forward (custom_vjp FD or autodiff)
    obs_err = data["obs_err"]
    ss = data.get("subsample_size")
    if ss is None:
        with plate("fc_elements", n_obs):
            npr.sample("FC_obs", dist.Normal(FC_hat_flat, obs_err), obs=FC_obs)
    else:
        with plate("fc_elements", n_obs, subsample_size=ss) as idx:
            npr.sample("FC_obs", dist.Normal(FC_hat_flat[idx], obs_err), obs=FC_obs[idx])
    npr.deterministic("FC_hat", FC_hat_flat)


def model_fcd(data, prior_specs):
    FC_obs = data["FC_obs"]
    n_obs = FC_obs.shape[0]
    G = npr.sample("G", dist.HalfNormal(scale=prior_specs['scale_G']))#dist.Beta(2.0, 3.0)
    FC_hat_flat = data["forward_fn"](G)   # config-baked forward (custom_vjp FD or autodiff)
    obs_err = data["obs_err"]
    ss = data.get("subsample_size")
    if ss is None:
        with plate("fc_elements", n_obs):
            npr.sample("FC_obs", dist.Normal(FC_hat_flat, obs_err), obs=FC_obs)
    else:
        with plate("fc_elements", n_obs, subsample_size=ss) as idx:
            npr.sample("FC_obs", dist.Normal(FC_hat_flat[idx], obs_err), obs=FC_obs[idx])
    npr.deterministic("FC_hat", FC_hat_flat)


# ------------------ Main ------------------
def main():
    args = parse_args()

    # --- unpack args ---
    G, t_end, tr, cut = args.G, args.t_end, args.tr, args.cut
    wwidth, maxWindows, olap = args.wwidth, args.maxWindows, args.olap
    obs_err, n_prior, n_warmup, n_samples, n_chains = (
        args.obs_err, args.n_prior, args.n_warmup, args.n_samples, args.n_chains
    )
    seed = args.seed
    SC_type = args.SC_type.lower()
    SC_size = args.SC_size
    scale = args.scale
    sampler = args.sampler
    which_stat = args.which_stat.upper()
    resultspath = args.save_dir or utils.results_folder()

    # Per-stage sampler diagnostics, bound by the sampler branches below. Initialised here
    # so the save block can test it: the NUTS path never binds it (it reports through its
    # own `infos`), and reading an unbound name there would be a NameError.
    info = None

    print("Running inference with parameters:")
    print(f"G = {G}, t_end = {t_end}, tr = {tr}, cut = {cut}, wwidth = {wwidth}, "
          f"maxWindows = {maxWindows}, olap = {olap}")
    print(f"obs_err = {obs_err}, n_prior = {n_prior}, n_warmup = {n_warmup}, "
          f"n_samples = {n_samples}, n_chains = {n_chains}")

    # backend (gpu/cpu) + chain_method go into the tag so parallel sweep cells
    # (GPU-vectorized vs CPU-parallel at the same n_chains) don't overwrite each other.
    backend = jax.devices()[0].platform

    # --- parameter tag for filenames ---  # <<< added
    # Tempered DE-MC is a DISTINCT algorithm, not a tuning of smc_lik/smc_abc, so it gets
    # its own label -> its own filename tag and its own row in the benchmark table.
    sampler_label = sampler
    if args.smc_move == "demc" and sampler in ("smc_lik", "smc_abc"):
        sampler_label = f"{sampler}_demc"
    if args.abc_fresh_noise:
        if sampler != "smc_abc":
            raise SystemExit("--abc_fresh_noise applies to --sampler smc_abc only")
        sampler_label += "_fresh" + (f"K{args.abc_n_noise}" if args.abc_n_noise > 1 else "")

    # eta enters the tag ONLY when it differs from the historical default, so every
    # filename produced before --eta existed stays byte-identical and sbc_run's resume
    # keeps matching them. A 2-D SBC varies eta per replicate and needs it in the name or
    # replicates would overwrite one another.
    _eta_tag = "" if abs(float(args.eta) - (-4.6)) < 1e-9 else f"_eta{args.eta}"
    tag = f"G{G}{_eta_tag}_cut{cut}_tr{tr}_seed{seed}_tend{t_end}_ns{n_samples}_nc{n_chains}_SC_{SC_size}_sampler_{sampler_label}_which_stat_{which_stat}_{backend}_cm{args.chain_method}_np{args.n_particles}"
    print(f"\nSaving all outputs with tag: {tag}\n")

    # --- file paths ---  # <<< added
    fname_prior_pred = os.path.join(resultspath, f"prior_predictive_G_{tag}.png")
    fname_trace = os.path.join(resultspath, f"trace_G_{tag}.png")
    fname_posteriors = os.path.join(resultspath, f"pooled_posteriors_{tag}.png")
    fname_logjoint = os.path.join(resultspath, f"log_joint_density_{tag}.png")
    fname_postpred_summary = os.path.join(resultspath, f"posterior_predictive_summary_{tag}.png")
    fname_summary_csv = os.path.join(resultspath, f"summary_{tag}.csv")
    fname_netcdf = os.path.join(resultspath, f"inference_results_{tag}.nc")
    fname_benchmark_csv = os.path.join(resultspath, f"benchmark_{tag}.csv")
    fname_benchmark_params_csv = os.path.join(resultspath, f"benchmark_params_{tag}.csv")
    fname_benchmark_json = os.path.join(resultspath, f"benchmark_{tag}.json")

    # --- setup params ---
    if SC_type == "sim":
        SC = nx.to_numpy_array(nx.complete_graph(SC_size))
    elif SC_type == "data":
        datapath = utils.DATA_ROOT
        weights = np.loadtxt(os.path.join(datapath, "weights.txt"))
        weights = weights[:SC_size,:SC_size]
        nn = len(weights)
        SC = jnp.array(weights) / jnp.max(weights)
    else:
        raise ValueError(f"Invalid SC_type '{SC_type}'. Must be 'sim' or 'data'.")
    params = {
        "G": G, "weights": SC, "t_end": t_end,
        "dt": 0.01, "eta": jnp.array([float(args.eta)]), "rv_decimate": 10,
        "noise_amp": 0.037, "tr": 300.0, "seed": seed,  # model BOLD TR; 300 (=ParMPR default,
        # matches pymc) -> ~90 BOLD frames. tr=1.0 gave 30000 frames -> FCD OOM & incomparable.
        "clip_mode": args.clip_mode,
    }

    # --- setup model features  and data --
    if which_stat == "FC":
        wrapper = wrapper_fc
        model = model_fc
    elif which_stat == "FCD":
        wrapper = wrapper_fcd
        model = model_fcd
    else:
        raise ValueError(f"Invalid Functional Connectivity type '{which_stat}'. Must be 'FC' or 'FCD'.")

    # FCD window starts must be computed from the ACTUAL reference-BOLD length after
    # cut+tr subsampling. The model decimates BOLD internally (t_end=30000 -> 90 frames),
    # so (t_end-cut)//tr massively overcounts windows -> a ~30000x30000 FCD matrix -> OOM.
    # Mirror mpr_jax_pymc, which measures the real BOLD length.
    if which_stat == "FCD":
        _ref_bold = mpr_jax.MPR_sde.create(params).run(
            {}, record_rv=False, fast_bold=args.fast_bold)["bold_d"]
        T = int(_ref_bold[cut::tr].shape[0])
    else:
        T = (t_end - cut) // tr
    shift, starts = precompute_shift_and_starts(T, wwidth=args.wwidth, olap=args.olap,
                                                stride1=args.fcd_stride1)

    # observed data uses fast_bold/eps/fisher_z for consistency with the model;
    # grad_horizon is irrelevant here (no gradient) so we leave it at 0.
    _wrapper_fcd_kw = ({"wwidth": args.wwidth, "olap": args.olap} if which_stat == "FCD" else {})
    FC_obs_flat = wrapper(G=G, par=params, cut=cut, tr=tr, starts=starts, nn=nn,
                          grad_horizon=0, fast_bold=args.fast_bold, eps=args.fc_eps,
                          fisher_z=args.fisher_z, keep_negative=args.keep_negative_fc,
                          fcd_band=args.fcd_band, **_wrapper_fcd_kw)
    # Single config-baked forward used by the model (custom_vjp FD gradient by
    # default so NUTS/BlackJAX get the reliable finite-difference gradient).
    forward_fn = make_forward_fn(params, which_stat, cut, tr, starts, nn,
                                 wwidth=args.wwidth, olap=args.olap,
                                 grad_horizon=args.grad_horizon, fcd_band=args.fcd_band,
                                 fast_bold=args.fast_bold,
                                 eps=args.fc_eps, grad_method=args.grad_method, fd_h=args.fd_h,
                                 fisher_z=args.fisher_z, keep_negative=args.keep_negative_fc)

    # --- optional per-feature standardization (mirror of pymc): affine (x-mu)/sd on
    # both the model forward and the observed, so a scalar obs_err is a unit-scale
    # sigma. Identity when off -> unchanged behaviour. ---
    if args.standardize_features:
        # The reference simulations default to params (hence to the run's own true G).
        # --std_ref_G pins them to a fixed G so the standardisation is identical across
        # replicates, which is what SBC's uniformity result assumes.
        _std_par = dict(params)
        if args.std_ref_G is not None:
            _std_par["G"] = float(args.std_ref_G)
            print(f"Standardisation reference pinned to G={args.std_ref_G} "
                  f"(run's own G_true={float(params['G']):.6f})")
        feat_mu, feat_sd = feature_reference_scatter(
            _std_par, which_stat, cut, tr, starts, nn, fast_bold=args.fast_bold,
            wwidth=args.wwidth, olap=args.olap,
            eps=args.fc_eps, n_ref=args.n_ref_seeds, fisher_z=args.fisher_z,
            keep_negative=args.keep_negative_fc, fcd_band=args.fcd_band)
        print(f"Standardizing {which_stat} features over {args.n_ref_seeds} noise seeds: "
              f"dim={feat_sd.shape[0]}, median feature sd={np.median(feat_sd):.4g}")
        _mu_j, _sd_j = jnp.asarray(feat_mu), jnp.asarray(feat_sd)
        _fwd0 = forward_fn
        forward_fn = lambda G, _f=_fwd0: (_f(G) - _mu_j) / _sd_j
        _std = (_mu_j, _sd_j)
    else:
        _std = None
    # Noise-keyed forward for --abc_fresh_noise, standardised exactly like forward_fn.
    forward_keyed = None
    if args.abc_fresh_noise:
        _fk = make_forward_fn(params, which_stat, cut, tr, starts, nn,
                              wwidth=args.wwidth, olap=args.olap, fcd_band=args.fcd_band,
                              fast_bold=args.fast_bold, eps=args.fc_eps,
                              fisher_z=args.fisher_z, keep_negative=args.keep_negative_fc,
                              keyed=True)
        forward_keyed = (_fk if _std is None else
                         (lambda G, k, _f=_fk, _m=_std[0], _s=_std[1]: (_f(G, k) - _m) / _s))
        FC_obs_flat = (jnp.asarray(FC_obs_flat) - _mu_j) / _sd_j

    # --- optional observation noise: make the synthetic observed a real draw from
    # the model (N(0, obs_err)); needed for honest calibration. ---
    if args.noisy_obs:
        _rng_obs = np.random.default_rng(seed)
        FC_obs_flat = jnp.asarray(FC_obs_flat) + jnp.asarray(
            _rng_obs.normal(0.0, obs_err, size=np.asarray(FC_obs_flat).shape), dtype=jnp.float32)
        print(f"Added observation noise N(0, {obs_err}) to observed "
              f"({np.asarray(FC_obs_flat).shape[0]} features).")
    print(FC_obs_flat)
    if sampler == "hmcecs" and args.subsample_size is None:
        raise SystemExit("--sampler hmcecs requires --subsample_size (how many of the "
                          "FC/FCD components to score per Gibbs step).")
    data = {"FC_obs": FC_obs_flat, "params": params, "obs_err": obs_err, "cut": cut, "tr":tr, "starts":starts, "nn":nn,
            "grad_horizon": args.grad_horizon, "fast_bold": args.fast_bold, "eps": args.fc_eps,
            "forward_fn": forward_fn, "forward_keyed": forward_keyed,
            "subsample_size": args.subsample_size if sampler == "hmcecs" else None}
    prior_specs = {"scale_G": scale}

    # --- diagnostic: profile the likelihood over G, then stop (see --profile_grid) ---
    if args.profile_grid > 0:
        _gmax = args.profile_gmax if args.profile_gmax is not None else max(4.0 * G, 0.05)
        _gmin = args.profile_gmin if args.profile_gmin is not None else 1e-4
        _grid = jnp.linspace(max(_gmin, 1e-6), _gmax, args.profile_grid)
        _obs = jnp.asarray(FC_obs_flat)
        _ll = jax.vmap(lambda g: jnp.sum(dist.Normal(forward_fn(g), obs_err).log_prob(_obs)))(_grid)
        _d = jax.vmap(lambda g: jnp.sqrt(jnp.sum((forward_fn(g) - _obs) ** 2)))(_grid)
        _grid, _ll, _d = (np.asarray(x) for x in (_grid, _ll, _d))
        _fin = np.isfinite(_ll)
        _gml = float(_grid[_fin][np.argmax(_ll[_fin])]) if _fin.any() else float("nan")
        _gmd = float(_grid[np.argmin(_d)])
        os.makedirs(resultspath, exist_ok=True)
        _fp = os.path.join(resultspath, f"profile_{tag}.csv")
        pd.DataFrame({"G": _grid, "loglik": _ll, "abc_dist": _d}).to_csv(_fp, index=False)
        print(f"[profile] stat={which_stat} SC={SC_size} std_ref_G={args.std_ref_G} "
              f"window=[{float(_grid[0]):.6f},{float(_grid[-1]):.6f}] "
              f"spacing={float(_grid[1]-_grid[0]):.6f}")
        print(f"[profile] G_true={G:.6f}  argmax loglik={_gml:.6f}  argmin dist={_gmd:.6f}  "
              f"rel_err_ll={(_gml - G) / max(G, 1e-12):+.4f}  "
              f"rel_err_dist={(_gmd - G) / max(G, 1e-12):+.4f}")
        print(f"[profile] wrote {_fp}")
        return

    os.makedirs(resultspath, exist_ok=True)

    # --- prior predictive ---
    rng_key = jax.random.PRNGKey(seed)
    
    prior_predictive = Predictive(model, num_samples=n_prior)
    prior_predictions = prior_predictive(rng_key, data, prior_specs)

    plt.hist(np.asarray(prior_predictions["G"]), bins=20, color="#295785", alpha=0.8)
    plt.axvline(params["G"], color="r", linestyle="--", label="True G")
    plt.title("Prior Predictive Check for G")
    plt.xlabel("G"); plt.legend(frameon=False); plt.tight_layout()
    plt.savefig(fname_prior_pred, dpi=300); plt.close()

    # --- inference ---
    # eta is stored negative in the model; the sampled quantity is its magnitude.
    ETA_MAG_DEFAULT = float(np.abs(np.asarray(params["eta"]).ravel()[0]))
    # The TRUTH this replicate was generated at (above) and the CENTRE of the prior it is
    # fitted under (below) are different things, and conflating them is what invalidated
    # the 2-D SBC of 2026-09-09: the prior was rebuilt around ETA_MAG_DEFAULT, so every
    # replicate got a prior sitting exactly on its own truth while sbc_run.py drew those
    # truths from one fixed LogNormal(log 4.6, sigma). Keep them separate.
    ETA_PRIOR_CENTER = float(args.eta_center)
    if args.infer_eta:
        theta_true = np.array([params["G"], ETA_MAG_DEFAULT])
        var_names = ["G", "eta_mag"]
        # The green prior band was missing from the eta panel of every 2-D posterior plot.
        # prior_predictions comes from Predictive(model, ...), and model_fc/model_fcd sample
        # only G -- eta lives entirely outside the numpyro model, in the hand-written
        # logprior_fn of the SMC/DE-MC branches. So `prm in prior_predictions` was simply
        # False for eta_mag and the band was skipped. Inference was never affected: the
        # LogNormal below IS the prior those branches sample and score against. Draw from
        # it here so the panel shows what the sampler actually used.
        prior_predictions = dict(prior_predictions)
        prior_predictions["eta_mag"] = np.asarray(
            dist.LogNormal(float(np.log(ETA_PRIOR_CENTER)), args.eta_prior_scale)
            .sample(jax.random.PRNGKey(seed + 1), (n_prior,)))
    else:
        theta_true = np.array([params["G"]])
        var_names = ["G"]
    if args.infer_eta and sampler not in ("smc_lik", "smc_abc", "demc"):
        raise SystemExit(
            f"--infer_eta is not supported for sampler '{sampler}'. Only smc_lik, "
            "smc_abc and demc are generalised to a parameter axis; slice is univariate "
            "by construction and the gradient-based samplers are still scalar-only. "
            "Erroring rather than silently inferring G alone.")
    runtime = float("nan")

    rng_key, rng_key_run = jax.random.split(rng_key)

    if sampler in ("nuts", "hmc"):
        print(f"Running {sampler.upper()} inference "
              f"(max_tree_depth={args.max_tree_depth}, target_accept={args.target_accept}, "
              f"fixed_step_size={args.fixed_step_size})...")
        tails_5th = jnp.percentile(prior_predictions["G"], 5, axis=0)
        init_to_low_prob = init_to_value(values={"G": tails_5th})
        # bounded gradient-based: cap trajectory (max_tree_depth / fixed num_steps) and,
        # optionally, floor the step size (fixed_step_size) to avoid the chaotic collapse.
        kw = dict(init_strategy=init_to_low_prob, target_accept_prob=args.target_accept)
        if args.fixed_step_size is not None:
            kw.update(step_size=args.fixed_step_size, adapt_step_size=False)
        if sampler == "nuts":
            kernel = NUTS(model, max_tree_depth=args.max_tree_depth, **kw)
        else:  # fixed-trajectory HMC
            kernel = HMC(model, num_steps=args.hmc_num_steps, **kw)
        mcmc = MCMC(kernel, num_warmup=n_warmup, num_samples=n_samples,
                    num_chains=n_chains, chain_method=args.chain_method)
        start_time = time.time()
        mcmc.run(rng_key_run, data, prior_specs, extra_fields=("potential_energy", "num_steps", "diverging"))
        runtime = time.time() - start_time
        posterior_samples = az.from_numpyro(mcmc)

        # --- potential energy ---
        lp = -mcmc.get_extra_fields()["potential_energy"]
        plt.figure()
        plt.plot(lp, label="Potential energy")
        plt.xlabel("Iteration"); plt.ylabel("Log joint density")
        plt.title("Potential energy over sampling")
        plt.legend(frameon=False)
        plt.tight_layout()
        plt.savefig(fname_logjoint, dpi=300)
        plt.close()

        # --- summary CSV ---
        az_summary = az.summary(mcmc, var_names=var_names).reset_index().rename(columns={"index": "parameter"})
        az_summary["runtime_sec"] = runtime
        az_summary.to_csv(fname_summary_csv, index=False)
        print(f"Summary saved to {fname_summary_csv}")


    elif sampler == "hmcecs":
        print(f"Running HMCECS inference (subsample_size={args.subsample_size}/"
              f"{data['FC_obs'].shape[0]}, num_blocks={args.num_blocks}, "
              f"max_tree_depth={args.max_tree_depth}, target_accept={args.target_accept})...")
        # Three things learned validating this against NumPyro 0.19 before trusting it on
        # cluster time (2026-12-03): (1) chain_method="vectorized" crashes HMCECS's Gibbs
        # state init (it wants a single PRNGKey, not a batched array) -- "sequential" is
        # the only verified-working option here, so it is forced regardless of
        # --chain_method. (2) extra_fields must use the INNER kernel's nested state
        # (hmc_state.potential_energy, not potential_energy) since HMCECSState wraps it.
        # (3) az.from_numpyro's default log_likelihood=True re-traces the model, which
        # the subsampling plate cannot do outside the Gibbs loop -- pass
        # log_likelihood=False and summarise THAT InferenceData, not the raw mcmc object
        # (az.summary(mcmc, ...) re-converts internally and hits the same crash).
        if args.chain_method != "sequential":
            print(f"[hmcecs] --chain_method={args.chain_method} is not supported by "
                  "HMCECS; forcing 'sequential'.")
        tails_5th = jnp.percentile(prior_predictions["G"], 5, axis=0)
        init_to_low_prob = init_to_value(values={"G": tails_5th})
        inner_kw = dict(init_strategy=init_to_low_prob, target_accept_prob=args.target_accept)
        if args.fixed_step_size is not None:
            inner_kw.update(step_size=args.fixed_step_size, adapt_step_size=False)
        inner_kernel = NUTS(model, max_tree_depth=args.max_tree_depth, **inner_kw)
        kernel = HMCECS(inner_kernel, num_blocks=args.num_blocks)
        mcmc = MCMC(kernel, num_warmup=n_warmup, num_samples=n_samples,
                    num_chains=n_chains, chain_method="sequential")
        start_time = time.time()
        mcmc.run(rng_key_run, data, prior_specs,
                  extra_fields=("hmc_state.potential_energy", "hmc_state.num_steps",
                                "hmc_state.diverging"))
        runtime = time.time() - start_time
        posterior_samples = az.from_numpyro(mcmc, log_likelihood=False)

        # --- potential energy ---
        lp = -mcmc.get_extra_fields()["hmc_state.potential_energy"]
        plt.figure()
        plt.plot(lp, label="Potential energy")
        plt.xlabel("Iteration"); plt.ylabel("Log joint density")
        plt.title("Potential energy over sampling (HMCECS)")
        plt.legend(frameon=False)
        plt.tight_layout()
        plt.savefig(fname_logjoint, dpi=300)
        plt.close()

        # --- summary CSV --- (summarise the already-converted InferenceData, not mcmc
        # directly, since az.summary(mcmc, ...) would re-trigger the same log_likelihood
        # crash that log_likelihood=False above was for)
        az_summary = az.summary(posterior_samples, var_names=var_names).reset_index().rename(
            columns={"index": "parameter"})
        az_summary["runtime_sec"] = runtime
        az_summary.to_csv(fname_summary_csv, index=False)
        print(f"Summary saved to {fname_summary_csv}")


    elif sampler == "blackjax":
        print("Running NUTS inference via BlackJAX...")
        # Unconstrained potential from the NumPyro model (handles the prior
        # transform); its gradient uses the model's forward_fn -> custom_vjp FD.
        rng_key, rng_key_init = jax.random.split(rng_key_run)
        param_info, potential_fn, postprocess_fn, *_ = initialize_model(
            rng_key_init, model, model_args=(data, prior_specs), dynamic_args=True)
        logdensity_fn = lambda z: -potential_fn(data, prior_specs)(z)
        initial_position = param_info.z

        # Window adaptation (step size + mass matrix) on one chain.
        rng_key, rng_key_warmup = jax.random.split(rng_key)
        warmup = blackjax.window_adaptation(blackjax.nuts, logdensity_fn)
        (warm_state, parameters), _ = warmup.run(rng_key_warmup, initial_position, num_steps=n_warmup)
        kernel = blackjax.nuts(logdensity_fn, **parameters)

        def inference_loop(rng_key, init_state, n):
            def one(state, key):
                state, info = kernel.step(key, state)
                return state, (state.position, info)
            keys = jax.random.split(rng_key, n)
            _, (positions, infos) = jax.lax.scan(one, init_state, keys)
            return positions, infos

        # n_chains vectorized on-device (vmap), all from the adapted state, distinct RNG.
        rng_key, rng_key_chains = jax.random.split(rng_key)
        chain_keys = jax.random.split(rng_key_chains, n_chains)
        init_state = kernel.init(initial_position)
        start_time = time.time()
        positions, infos = jax.vmap(lambda k: inference_loop(k, init_state, n_samples))(chain_keys)
        jax.block_until_ready(positions)
        runtime = time.time() - start_time

        # Unconstrained z -> constrained params, per (chain, draw); keep just "G".
        samples = jax.vmap(jax.vmap(lambda z: postprocess_fn(data, prior_specs)(z)))(positions)
        posterior = {"G": np.asarray(samples["G"])}   # (chain, draw)
        sample_stats = {
            "diverging": np.asarray(infos.is_divergent),
            "acceptance_rate": np.asarray(infos.acceptance_rate),
            "num_steps": np.asarray(infos.num_integration_steps),
            "lp": -np.asarray(infos.energy),
        }
        posterior_samples = az.from_dict(posterior=posterior, sample_stats=sample_stats)
        mcmc = posterior_samples

        az_summary = az.summary(posterior_samples, var_names=var_names).reset_index().rename(columns={"index": "parameter"})
        az_summary["runtime_sec"] = runtime
        az_summary.to_csv(fname_summary_csv, index=False)
        print(f"Summary saved to {fname_summary_csv}")


    elif sampler == "pathfinder":
        print("Running Pathfinder inference via BlackJAX...")

        # Initialize the model in unconstrained space
        rng_key, rng_key_init = jax.random.split(rng_key_run)
        param_info, potential_fn, postprocess_fn, *_ = initialize_model(
            rng_key_init, model, model_args=(data, prior_specs), dynamic_args=True
        )
        initial_position = param_info.z  # unconstrained initial position
        print('initial_position',initial_position)
        # Define log density function for Pathfinder
        logdensity_fn = lambda z: -potential_fn(data, prior_specs)(z)  # use original args

        # Run Pathfinder approximation
        rng_key, rng_key_pf = jax.random.split(rng_key)
        pf_state, diagnostics = blackjax.vi.pathfinder.approximate(
            rng_key=rng_key_pf, 
            logdensity_fn=logdensity_fn, 
            initial_position=initial_position, 
            num_samples=200,
            ftol=1e-05,#1e-4, #
            maxiter=30,#200, #
            maxcor=10, #100, 
            gtol=1e-08,#1e-06 #
            #num_steps=100
        )
        print(pf_state)
        print('diagnostics',diagnostics)

        #import pdb; pdb.set_trace() #debug mode for tracing the code and inspect variables manually

        # Sample from the approximate posterior
        rng_key, rng_key_samp = jax.random.split(rng_key)
        samples_unconstrained, _ = blackjax.vi.pathfinder.sample(
            rng_key=rng_key_samp, 
            state=pf_state, 
            num_samples=1000
        )
        print(samples_unconstrained)

        # Transform to constrained (original) space
        samples = jax.vmap(
            lambda z: postprocess_fn(data, prior_specs)(z)
            )(samples_unconstrained)
        print(samples)

        # Convert to ArviZ InferenceData
        posterior_samples = az.from_dict(posterior={k: np.asarray(v) for k, v in samples.items()})
        mcmc = posterior_samples
        print(posterior_samples)


    elif sampler in ("smc_lik", "smc_abc"):
        which = "likelihood-tempered" if sampler == "smc_lik" else "ABC epsilon-tempered"
        print(f"Running {which} SMC ({args.n_particles} particles vmapped on-device, "
              f"{args.n_stages} stages x {args.n_mcmc} MH moves)...")
        fwd = data["forward_fn"]                 # config-baked forward (vmaps over G)
        obs = jnp.asarray(FC_obs_flat)
        scale_G = prior_specs["scale_G"]
        rng_key, k_init, k_smc = jax.random.split(rng_key_run, 3)
        if args.infer_eta:
            # theta = [G, eta_mag]. Independent priors, so the joint log-prior is the
            # sum; both have positive support, which is what the log-space move needs.
            _eta_prior = dist.LogNormal(float(np.log(ETA_PRIOR_CENTER)), args.eta_prior_scale)
            def logprior_fn(theta):
                return (dist.HalfNormal(scale_G).log_prob(theta[0])
                        + _eta_prior.log_prob(theta[1]))
            k_g, k_e = jax.random.split(k_init)
            init_particles = jnp.stack([
                dist.HalfNormal(scale_G).sample(k_g, (args.n_particles,)),
                _eta_prior.sample(k_e, (args.n_particles,)),
            ], axis=-1)                                   # (n_particles, 2)
        else:
            logprior_fn = lambda G: dist.HalfNormal(scale_G).log_prob(G)
            init_particles = dist.HalfNormal(scale_G).sample(k_init, (args.n_particles,))

        if sampler == "smc_lik":
            # exact Normal-likelihood posterior (same target as NUTS/BlackJAX)
            loglik_fn = lambda G: jnp.sum(dist.Normal(fwd(G), obs_err).log_prob(obs))
            start_time = time.time()
            parts, info = run_tempered_smc(k_smc, init_particles, logprior_fn, loglik_fn,
                                           n_stages=args.n_stages, n_mcmc=args.n_mcmc,
                                           rw_step=args.rw_step, move=args.smc_move,
                                           adapt_rw=args.adapt_rw,
                                           adapt_rate=args.adapt_rw_rate)
            jax.block_until_ready(parts)
            runtime = time.time() - start_time
        else:  # smc_abc  (likelihood-free)
            if args.abc_fresh_noise:
                # Fresh noise: distance_fn(G, key) runs K new realisations and returns K
                # distances. The key stream is folded off the run seed, so it never
                # reproduces the observed data's own realisation (PRNGKey(seed)).
                _fk, _K = data["forward_keyed"], int(args.abc_n_noise)
                def distance_fn(G, key):
                    ks = jax.random.split(key, _K)
                    sims = jax.vmap(lambda k: _fk(G, k))(ks)
                    return jnp.sqrt(jnp.sum((sims - obs) ** 2, axis=-1))       # (K,)
                k_smc = jax.random.fold_in(k_smc, 0xF5E5)
                print(f"  ABC with FRESH simulator noise, {_K} draw(s) per evaluation")
            else:
                distance_fn = lambda G: jnp.sqrt(jnp.sum((fwd(G) - obs) ** 2))
            n_feat = int(obs.shape[0])
            # target epsilon = the PER-FEATURE noise sd = obs_err (NOT obs_err*sqrt(n_feat)).
            # The Gaussian ABC kernel -0.5*(dist/eps)^2 with dist=||sim-obs|| EQUALS the
            # Gaussian log-likelihood -0.5*sum((sim-obs)/obs_err)^2 exactly when eps=obs_err;
            # annealing only to obs_err*sqrt(n_feat) (~sqrt(n_feat)x too loose) leaves the
            # kernel flat over G -> accept~0.94, uninformative posterior. So eps_target=obs_err
            # calibrates ABC to the likelihood (it then recovers G like smc_lik).
            eps_target = args.abc_eps_target if args.abc_eps_target is not None else float(obs_err)
            if args.abc_eps0 is not None:
                eps0 = args.abc_eps0
            else:
                if args.abc_fresh_noise:
                    _k0 = jax.random.split(jax.random.fold_in(k_smc, 1), init_particles.shape[0])
                    d0 = np.asarray(jax.vmap(distance_fn)(init_particles, _k0)).min(-1)
                else:
                    d0 = np.asarray(jax.vmap(distance_fn)(init_particles))
                eps0 = float(np.percentile(d0, 90))          # start loose
            eps0 = max(eps0, eps_target * 3.0)               # guarantee a real decreasing schedule
            eps_schedule = jnp.geomspace(eps0, eps_target, args.n_stages + 1)
            print(f"  ABC epsilon schedule: {eps0:.3g} -> {eps_target:.3g}")
            start_time = time.time()
            parts, info = run_abc_smc(k_smc, init_particles, logprior_fn, distance_fn,
                                      eps_schedule, n_mcmc=args.n_mcmc, rw_step=args.rw_step,
                                      move=args.smc_move, adapt_rw=args.adapt_rw,
                                      adapt_rate=args.adapt_rw_rate,
                                      fresh_noise=bool(args.abc_fresh_noise))
            jax.block_until_ready(parts)
            runtime = time.time() - start_time

        _raw = np.asarray(parts)                             # (N,) or (N, D)
        # Build the posterior from the RAW cloud. The old reshape(1, -1) flattens a
        # (N, D) cloud into (1, N*D), which silently destroys the parameter axis and
        # left every variable with a single draw.
        if _raw.ndim == 1:
            _post = {"G": _raw[None, :]}
        else:
            _post = {nm: _raw[None, :, j] for j, nm in enumerate(var_names)}
        parts_np = _raw.reshape(1, -1) if _raw.ndim == 1 else _raw[None, :, 0]
        posterior_samples = az.from_dict(posterior=_post)
        mcmc = posterior_samples
        print(f"SMC done in {runtime:.1f}s | posterior G mean={parts_np.mean():.4f} "
              f"sd={parts_np.std():.4f} | mean accept={float(np.mean(np.asarray(info['accept']))):.2f} "
              f"| final ESS={float(np.asarray(info['ess'])[-1]):.1f}")

        az_summary = az.summary(posterior_samples, var_names=var_names).reset_index().rename(columns={"index": "parameter"})
        az_summary["runtime_sec"] = runtime
        az_summary["n_particles"] = args.n_particles
        az_summary.to_csv(fname_summary_csv, index=False)
        print(f"Summary saved to {fname_summary_csv}")


    elif sampler in ("rwmh", "demc", "slice"):
        # GPU chain-vmapped gradient-free samplers (mcmc_jax). The batched axis is
        # n_chains: N independent chains run at once, so every forward eval is a vmap
        # over chains -> the GPU-batching win, with no gradient (no NUTS pathology).
        names = {"rwmh": "parallel RW-Metropolis", "demc": "DE-Metropolis", "slice": "slice"}
        print(f"Running {names[sampler]} ({n_chains} chains vmapped on-device, "
              f"{n_warmup} tune + {n_samples} draws)...")
        fwd = data["forward_fn"]
        obs = jnp.asarray(FC_obs_flat)
        scale_G = prior_specs["scale_G"]
        if args.infer_eta:
            _eta_prior = dist.LogNormal(float(np.log(ETA_PRIOR_CENTER)), args.eta_prior_scale)
            def logprior_G(theta):
                return (dist.HalfNormal(scale_G).log_prob(theta[0])
                        + _eta_prior.log_prob(theta[1]))
        else:
            logprior_G = lambda G: dist.HalfNormal(scale_G).log_prob(G)
        loglik_G = lambda G: jnp.sum(dist.Normal(fwd(G), obs_err).log_prob(obs))

        rng_key, k_init, k_run = jax.random.split(rng_key_run, 3)
        if args.infer_eta:
            k_g, k_e = jax.random.split(k_init)
            init_G = jnp.stack([
                dist.HalfNormal(scale_G).sample(k_g, (n_chains,)),
                dist.LogNormal(float(np.log(ETA_PRIOR_CENTER)),
                               args.eta_prior_scale).sample(k_e, (n_chains,)),
            ], axis=-1)                                   # (n_chains, 2)
        else:
            init_G = dist.HalfNormal(scale_G).sample(k_init, (n_chains,))
        sampler_fn = {"rwmh": run_parallel_rwmh, "demc": run_demc, "slice": run_slice}[sampler]

        # slice pays 2*max_expand+max_shrink evals/step at WORST case under vmap
        # (no early exit per lane), so these bounds set its cost directly.
        extra = {}
        if sampler == "slice":
            extra = {"max_expand": args.slice_max_expand, "max_shrink": args.slice_max_shrink}
            print(f"  slice bracket bounds: max_expand={extra['max_expand']} "
                  f"max_shrink={extra['max_shrink']} "
                  f"-> {2*extra['max_expand']+extra['max_shrink']} evals/step")

        start_time = time.time()
        G_draws, info = sampler_fn(k_run, init_G, logprior_G, loglik_G, n_warmup, n_samples, **extra)
        jax.block_until_ready(G_draws)
        runtime = time.time() - start_time

        _gd = np.asarray(G_draws)                       # (chain, draw) or (chain, draw, D)
        posterior = ({"G": _gd} if _gd.ndim == 2
                     else {nm: _gd[..., j] for j, nm in enumerate(var_names)})
        posterior_samples = az.from_dict(posterior=posterior)
        mcmc = posterior_samples
        print(f"{sampler} done in {runtime:.1f}s | posterior G mean={float(np.mean(G_draws)):.4f} "
              f"sd={float(np.std(G_draws)):.4f} | accept={float(np.asarray(info['accept'])):.2f}")

        az_summary = az.summary(posterior_samples, var_names=var_names).reset_index().rename(columns={"index": "parameter"})
        az_summary["runtime_sec"] = runtime
        az_summary.to_csv(fname_summary_csv, index=False)
        print(f"Summary saved to {fname_summary_csv}")


    elif sampler in ("sgld", "sghmc"):
        # BlackJAX stochastic-gradient MCMC: same subsampling idea as hmcecs (score a
        # random subset of the FC/FCD components per step, scaled by n_obs/subsample_size
        # inside blackjax's grad_estimator -- see model_fc's docstring on why this stays
        # an unbiased estimator of the log-likelihood SUM regardless of how correlated the
        # components are). Unlike hmcecs these have NO Metropolis correction at all, so
        # they are approximate by construction; z=log(G) reparameterisation follows
        # mcmc_jax.py's existing convention (logpost_z = logprior_G(exp z) + z + loglik),
        # here split into logprior_fn (full, every step) and loglikelihood_fn (the
        # per-component piece grad_estimator subsamples and rescales).
        if args.subsample_size is None:
            raise SystemExit(f"--sampler {sampler} requires --subsample_size")
        if args.step_size is None:
            raise SystemExit(f"--sampler {sampler} requires --step_size (no safe default, "
                              "see --help)")
        fwd = data["forward_fn"]
        obs = jnp.asarray(FC_obs_flat)
        scale_G = prior_specs["scale_G"]
        n_obs_sg = int(obs.shape[0])
        print(f"Running {sampler.upper()} via BlackJAX ({n_chains} chains vmapped, "
              f"subsample_size={args.subsample_size}/{n_obs_sg}, step_size={args.step_size})...")

        logprior_G = lambda G: dist.HalfNormal(scale_G).log_prob(G)

        def logprior_fn(position):
            z = position["z"]
            return logprior_G(jnp.exp(z)) + z    # +z: log-Jacobian of G = exp(z)

        def loglikelihood_fn(position, idx):
            # forward_fn(G) depends only on `position` (not on `idx`), so under
            # grad_estimator's internal vmap over idx this is computed once per step,
            # not once per subsampled component -- JAX's vmap batching rules propagate an
            # unbatched (in_axes=None) argument without replicating ops that only depend
            # on it; only the final indexing/log_prob is actually batched over idx.
            G = jnp.exp(position["z"])
            pred = fwd(G)
            return dist.Normal(pred[idx], obs_err).log_prob(obs[idx])

        grad_fn = grad_estimator(logprior_fn, loglikelihood_fn, data_size=n_obs_sg)
        kernel = (blackjax.sgld(grad_fn) if sampler == "sgld"
                  else blackjax.sghmc(grad_fn, num_integration_steps=args.sg_num_integration_steps))

        rng_key, k_init, k_run = jax.random.split(rng_key_run, 3)
        init_z = jnp.log(dist.HalfNormal(scale_G).sample(k_init, (n_chains,)))
        ss = args.subsample_size

        def run_one_chain(key, z0):
            state = kernel.init({"z": z0})
            def one_step(state, step_key):
                key_batch, key_step = jax.random.split(step_key)
                idx = jax.random.choice(key_batch, n_obs_sg, shape=(ss,), replace=False)
                new_state = kernel.step(key_step, state, idx, args.step_size)
                return new_state, new_state["z"]
            keys = jax.random.split(key, n_warmup + n_samples)
            _, z_trace = jax.lax.scan(one_step, state, keys)
            return z_trace[n_warmup:]

        chain_keys = jax.random.split(k_run, n_chains)
        start_time = time.time()
        z_draws = jax.vmap(run_one_chain)(chain_keys, init_z)   # (n_chains, n_samples)
        jax.block_until_ready(z_draws)
        runtime = time.time() - start_time
        G_draws = np.asarray(jnp.exp(z_draws))

        posterior_samples = az.from_dict(posterior={"G": G_draws})
        mcmc = posterior_samples
        print(f"{sampler} done in {runtime:.1f}s | posterior G mean={float(G_draws.mean()):.4f} "
              f"sd={float(G_draws.std()):.4f}")

        az_summary = az.summary(posterior_samples, var_names=["G"]).reset_index().rename(
            columns={"index": "parameter"})
        az_summary["runtime_sec"] = runtime
        az_summary.to_csv(fname_summary_csv, index=False)
        print(f"Summary saved to {fname_summary_csv}")


    # --- diagnostics and plots ---
    summary = az.summary(mcmc, var_names=var_names)
    print(summary)

    #az_obj = az.from_numpyro(mcmc)
    #print(mcmc['G'])
    #print(az_obj)
    #az.to_netcdf(posterior_samples, fname_netcdf)

    # (n_params, n_draws). plot_posterior_pooled indexes chains_pooled[i] per variable,
    # so passing only G raised IndexError as soon as a second parameter existed.
    chains_pooled = np.vstack([
        np.asarray(posterior_samples.posterior[nm].values).reshape(1, -1)
        for nm in var_names])

    # Only the ArviZ SUMMARY is persisted by default, which cannot support rank-based
    # diagnostics (SBC needs the rank of the true value among the draws). Save the raw
    # draws compactly on request -- .npz of float32, not the full netcdf trace.
    if args.save_draws:
        fname_draws = os.path.join(resultspath, f"draws_{tag}.npz")
        # Sampler-health diagnostics travel WITH the draws. Without them a non-uniform SBC
        # histogram cannot be attributed: genuinely miscalibrated inference and a degenerate
        # sampler look identical in the ranks. `diag_ess` is the per-stage importance-weight
        # ESS (1/sum(w^2) from smc_jax) -- NOT the ess_bulk in the summary csv, which is
        # ArviZ's autocorrelation ESS and is meaningless for an exchangeable particle cloud.
        # `diag_accept` is the per-stage acceptance of the MH rejuvenation moves: near 0 means
        # resampled duplicates never separated. `n_unique` measures the resulting
        # impoverishment directly, and is the one diagnostic recoverable from draws alone.
        _diag = {}
        if info is not None:
            for _k in ("ess", "accept", "step"):
                if _k in info:
                    _diag[f"diag_{_k}"] = np.asarray(info[_k], dtype=np.float32)
        _g = np.asarray(posterior_samples.posterior["G"].values).ravel()
        _diag["n_unique"] = np.int64(np.unique(_g[np.isfinite(_g)]).size)
        np.savez_compressed(
            fname_draws,
            G=np.asarray(posterior_samples.posterior["G"].values, dtype=np.float32),
            G_true=np.float32(theta_true[0]),
            seed=np.int64(seed),
            var_names=np.array(var_names),
            theta_true=np.asarray(theta_true, dtype=np.float32),
            **_diag,
            **{nm: np.asarray(posterior_samples.posterior[nm].values, dtype=np.float32)
               for nm in var_names if nm != "G"},
        )
        print(f"saved posterior draws -> {fname_draws}")
    # Both plots are non-essential and both sit AFTER the draws save and BEFORE the
    # benchmark write, each guarded: a figure that cannot be drawn must never cost the
    # cell it describes. plot_trace_chains used to run unguarded, hours earlier, right
    # after az.summary -- and arviz's per-chain KDE raises
    # `OverflowError: cannot convert float infinity to integer` on a degenerate chain,
    # so 22 finished n=88 cells (2.5-3.5 h of sampling each) died with no benchmark row.
    # Worse, it needs a stuck chain to fire, so it deleted exactly the worst-mixing cells
    # (the lost G=0.33 FCD rwmh nc256 had r_hat 3.32) -- a silent bias toward flattering
    # rwmh and demc, which is the one failure mode a sampler benchmark cannot tolerate.
    try:
        plot_trace_chains(mcmc, theta_true, var_names, savepath=fname_trace)
    except Exception as _e:
        print(f"WARNING: plot_trace_chains failed ({type(_e).__name__}: {_e}); "
              f"continuing to benchmark save.")
    try:
        plot_posterior_pooled(var_names, theta_true, prior_predictions, chains_pooled, "Pooled Posteriors", savepath=fname_posteriors)
    except Exception as _e:
        print(f"WARNING: plot_posterior_pooled failed ({type(_e).__name__}: {_e}); continuing to benchmark save.")

    # --- comprehensive benchmark metrics (same schema/file as mpr_jax_pymc.py) ---
    try:
        fwd_eval = make_forward_fn(params, which_stat, cut, tr, starts, nn,
                                   wwidth=args.wwidth, olap=args.olap,
                                   grad_horizon=0, fcd_band=args.fcd_band,
                                   fast_bold=args.fast_bold,
                                   eps=args.fc_eps, grad_method="autodiff")
        obs_np = np.asarray(FC_obs_flat)
        # Posterior mean/MAP of EVERY sampled parameter. Evaluating the forward at a
        # bare Gmean would leave eta at its default, so fit_mean/fit_map would describe
        # a model the posterior never proposed.
        theta_mean = np.array([float(np.mean(posterior_samples.posterior[nm].values))
                               for nm in var_names])
        theta_map = np.asarray(calcula_map(chains_pooled), dtype=float)
        Gmean, Gmap = float(theta_mean[0]), float(theta_map[0])
        _arg = (lambda v: jnp.float32(v[0]) if len(var_names) == 1
                else jnp.asarray(v, dtype=jnp.float32))
        xs_mean = np.asarray(fwd_eval(_arg(theta_mean)))
        xs_map = np.asarray(fwd_eval(_arg(theta_map)))
        # With >1 parameter a single scalar error is ambiguous; report the RMS across
        # parameters so the run row summarises all of them. The PER-PARAMETER errors are
        # unaffected and still written to benchmark_params_<TAG>.csv.
        rmse = {
            "param_mean": float(np.sqrt(np.mean((theta_mean - theta_true) ** 2))),
            "param_map": float(np.sqrt(np.mean((theta_map - theta_true) ** 2))),
            "fit_mean": float(np.sqrt(np.mean((xs_mean - obs_np) ** 2))),
            "fit_map": float(np.sqrt(np.mean((xs_map - obs_np) ** 2))),
        }
        prior_sd = {"G": float(np.std(np.asarray(prior_predictions["G"]).ravel(), ddof=1))}
        # benchmark_metrics loops over var_names and indexes prior_sd by name; without
        # an entry for every sampled parameter it raises and the whole benchmark row is
        # lost inside the surrounding try/except (the 2-D run wrote no benchmark CSV).
        if "eta_mag" in var_names:
            # sd of LogNormal(mu, sigma) is exp(mu + sigma^2/2)*sqrt(exp(sigma^2)-1).
            # Using sigma itself (0.5) understates it by ~5x (true ~2.45 at mu=log 4.6),
            # which would make eta's `shrinkage` look far worse than it is.
            _mu, _sg = float(np.log(ETA_PRIOR_CENTER)), float(args.eta_prior_scale)
            prior_sd["eta_mag"] = float(np.exp(_mu + 0.5 * _sg ** 2)
                                        * np.sqrt(np.expm1(_sg ** 2)))
        meta = {
            "sampler": sampler_label, "framework": "numpyro/blackjax", "which_stat": which_stat,
            "SC_type": SC_type, "SC_size": SC_size, "G_true": float(params["G"]),
            "t_end": t_end, "cut": cut, "obs_err": obs_err, "seed": seed,
            "n_warmup": n_warmup, "grad_method": args.grad_method, "clip_mode": args.clip_mode,
            "platform": backend, "chain_method": args.chain_method,
            "n_particles": args.n_particles,
            "adapt_rw": bool(args.adapt_rw),
            "fcd_stride1": bool(args.fcd_stride1), "fisher_z": bool(args.fisher_z),
            "standardize_features": bool(args.standardize_features), "noisy_obs": bool(args.noisy_obs),
            "keep_negative_fc": bool(args.keep_negative_fc),
        }
        run_row, param_rows = benchmark_metrics(posterior_samples, theta_true, var_names,
                                                prior_sd, runtime, rmse, meta)
        pd.DataFrame([run_row]).to_csv(fname_benchmark_csv, index=False)
        pd.DataFrame(param_rows).to_csv(fname_benchmark_params_csv, index=False)
        with open(fname_benchmark_json, "w") as fh:
            json.dump({"run": run_row, "params": param_rows}, fh, indent=2)
        print(f"Benchmark metrics saved to: {fname_benchmark_csv}")
        print(f"  runtime={runtime:.1f}s  max_r_hat={run_row['max_r_hat']:.3f}  "
              f"min_ess_bulk={run_row['min_ess_bulk']:.1f}  "
              f"rmse_param_mean={run_row['rmse_param_mean']:.4f}")
    except Exception as e:
        print(f"WARNING: benchmark_metrics failed: {e}")

    print(f"\nAll results and plots saved in:\n{resultspath}\n")


if __name__ == "__main__":
    main()
