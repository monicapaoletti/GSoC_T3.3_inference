#!/usr/bin/env bash
# Cheap diagnostic: how much does capping NUTS's max_tree_depth save in wall-clock, and
# how much does it cost in recovery, versus the adaptive depth-6 pilot that already
# failed to finish in 12h (results/2026-11-26_leonardo_n88/nuts_n88_leonardo)? Also one
# fixed-trajectory HMC cell as a non-adaptive alternative, and a same-config G*=0.5 cell
# to start documenting the autodiff collapse above the chaotic threshold (G gtrsim 0.37).
#
# Every cell here uses --grad_method autodiff by default (2026-12-03 decision: fd is no
# longer the DEFAULT, kept available) and the SAME short budget (n_chains=32, n_warmup=50,
# n_samples=50) so wall-clock and recovery are directly comparable across rows. This is
# NOT a converged posterior for any cell; it is the measurement the full sweep's budget
# should be calibrated from.
#
# 2026-12-09 finding: even G*=0.2 (nominally below the chaotic threshold, where autodiff
# was expected to be fine and cheaper than fd) came back biased and unconverged at the one
# depth that finished (d1: G_hat=0.073 vs true 0.2, r_hat=2.46, ess_bulk=5); d3/d6/hmc all
# got walltime-killed mid-warmup with per-iteration cost still climbing. That is the
# chaotic-gradient pathology documented in memory (gradient_based_inference_mpr /
# grad_horizon_zeroes_gradient) showing up below the threshold too, at this network size --
# not just the already-expected G*=0.5 collapse. GRAD_METHOD=fd reruns the exact same
# cells with the validated bounded gradient (2x forward sims/step, but correct everywhere)
# to test whether that removes the step-size collapse, into a separate output dir.
#
# Usage:  ./nuts_n88_depth_probe.sh FCD        # one statistic (default FCD)
#         DRY=1 ./nuts_n88_depth_probe.sh FCD  # print sbatch lines, submit nothing
#         HMC_STEPS=8 ./nuts_n88_depth_probe.sh FCD   # override the fixed-step guess
#         GRAD_METHOD=fd ./nuts_n88_depth_probe.sh FCD   # the fd-gradient rerun above
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/config.sh"

STAT="${1:-FCD}"
case "$STAT" in FC|FCD) ;; *) echo "STAT must be FC or FCD" >&2; exit 2;; esac
HMC_STEPS="${HMC_STEPS:-8}"     # ~ the worst case of max_tree_depth=3 (up to 2^3=8 steps)
GRAD_METHOD="${GRAD_METHOD:-autodiff}"
case "$GRAD_METHOD" in autodiff|fd) ;; *) echo "GRAD_METHOD must be autodiff or fd" >&2; exit 2;; esac
OUT="$LEO_RESULTS/nuts_n88_depth_probe"; [ "$GRAD_METHOD" = "fd" ] && OUT="${OUT}_fd"
mkdir -p "$OUT/logs"
mapfile -t FLAGS < <(leo_sbatch_flags)

MODEL="--SC_type data --fast_bold --cut 10 --tr 1 --t_end 30000 --seed 42 --which_stat $STAT"
EPS=""; [ "$STAT" = "FCD" ] && EPS="--fc_eps 1e-6"
# n_chains=4, not 32: reverse-mode autodiff at 88 nodes/t_end=30000/grad_horizon=0 (full,
# untruncated -- truncating it zeros the gradient instead of taming it, so that is not a
# usable knob) needs ~2.6 GB/chain for the stored backward-pass trajectory. 32 chains
# OOM'd at ~83 GB (verified on Leonardo, 2026-12-03, all 5 configs failed identically);
# 4 chains should need ~10 GB. NCHAINS= overrides if this guess is still wrong. fd does not
# store a backward-pass trajectory (custom_vjp, 2 forward sims per grad call instead), so
# this memory argument does not apply to it, but 4 is kept as the comparable default.
NCHAINS="${NCHAINS:-4}"
BUDGET="--n_chains $NCHAINS --n_warmup 50 --n_samples 50 --grad_method $GRAD_METHOD --chain_method vectorized"

submit () {          # submit <name> <hours> <extra mpr_jax_numpyro.py args...>
  local name="$1" hours="$2"; shift 2
  local cmd="$LEO_ENV_SETUP
export PYTHONUNBUFFERED=1
python -c 'import jax; print(\"jax\", jax.__version__, jax.devices())'
cd $GSOC_REPO/scripts/functions
/usr/bin/time -v python mpr_jax_numpyro.py $MODEL $BUDGET $EPS $* --SC_size 88 --save_dir $OUT --save_draws"
  if [ -n "${DRY:-}" ]; then echo "[dry] ${name} (${hours}h): $*"; return; fi
  sbatch --parsable "${FLAGS[@]}" --job-name="$name" --time="${hours}:00:00" \
    --output="$OUT/logs/${name}-%j.out" --wrap="$cmd"
  echo "[submit] $name"
}

GMTAG=""; [ "$GRAD_METHOD" = "fd" ] && GMTAG="fd"
# --- G*=0.2 (below the chaotic threshold): the depth/cost/accuracy comparison ---
for DEPTH in 6 3 1; do
  submit "probe_nuts${GMTAG}_d${DEPTH}_G02_${STAT}" 2 --sampler nuts --max_tree_depth "$DEPTH" --G 0.2
done
submit "probe_hmc${GMTAG}_n${HMC_STEPS}_G02_${STAT}" 2 --sampler hmc --hmc_num_steps "$HMC_STEPS" --G 0.2

# --- G*=0.5 (at/above the threshold): same cheapest config, to see the collapse start ---
submit "probe_nuts${GMTAG}_d3_G05_${STAT}" 2 --sampler nuts --max_tree_depth 3 --G 0.5

echo "[note] compare across logs: grep -h 'num_steps\|runtime_sec\|rel_err' $OUT/logs/*.out"
echo "[note] /usr/bin/time -v in each log gives wall-clock even if the python summary CSV"
echo "       is incomplete (e.g. truncated by a NaN/divergence at G*=0.5)."
