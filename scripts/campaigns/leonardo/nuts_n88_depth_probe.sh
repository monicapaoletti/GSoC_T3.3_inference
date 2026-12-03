#!/usr/bin/env bash
# Cheap diagnostic: how much does capping NUTS's max_tree_depth save in wall-clock, and
# how much does it cost in recovery, versus the adaptive depth-6 pilot that already
# failed to finish in 12h (results/2026-11-26_leonardo_n88/nuts_n88_leonardo)? Also one
# fixed-trajectory HMC cell as a non-adaptive alternative, and a same-config G*=0.5 cell
# to start documenting the autodiff collapse above the chaotic threshold (G gtrsim 0.37).
#
# Every cell here uses --grad_method autodiff (2026-12-03 decision: fd is no longer the
# default, kept available but not used in this probe) and the SAME short budget
# (n_chains=32, n_warmup=50, n_samples=50) so wall-clock and recovery are directly
# comparable across rows. This is NOT a converged posterior for any cell; it is the
# measurement the full sweep's budget should be calibrated from.
#
# Usage:  ./nuts_n88_depth_probe.sh FCD        # one statistic (default FCD)
#         DRY=1 ./nuts_n88_depth_probe.sh FCD  # print sbatch lines, submit nothing
#         HMC_STEPS=8 ./nuts_n88_depth_probe.sh FCD   # override the fixed-step guess
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/config.sh"

STAT="${1:-FCD}"
case "$STAT" in FC|FCD) ;; *) echo "STAT must be FC or FCD" >&2; exit 2;; esac
HMC_STEPS="${HMC_STEPS:-8}"     # ~ the worst case of max_tree_depth=3 (up to 2^3=8 steps)
OUT="$LEO_RESULTS/nuts_n88_depth_probe"
mkdir -p "$OUT/logs"
mapfile -t FLAGS < <(leo_sbatch_flags)

MODEL="--SC_type data --fast_bold --cut 10 --tr 1 --t_end 30000 --seed 42 --which_stat $STAT"
EPS=""; [ "$STAT" = "FCD" ] && EPS="--fc_eps 1e-6"
# n_chains=4, not 32: reverse-mode autodiff at 88 nodes/t_end=30000/grad_horizon=0 (full,
# untruncated -- truncating it zeros the gradient instead of taming it, so that is not a
# usable knob) needs ~2.6 GB/chain for the stored backward-pass trajectory. 32 chains
# OOM'd at ~83 GB (verified on Leonardo, 2026-12-03, all 5 configs failed identically);
# 4 chains should need ~10 GB. NCHAINS= overrides if this guess is still wrong.
NCHAINS="${NCHAINS:-4}"
BUDGET="--n_chains $NCHAINS --n_warmup 50 --n_samples 50 --grad_method autodiff --chain_method vectorized"

submit () {          # submit <name> <hours> <extra mpr_jax_numpyro.py args...>
  local name="$1" hours="$2"; shift 2
  local cmd="$LEO_ENV_SETUP
python -c 'import jax; print(\"jax\", jax.__version__, jax.devices())'
cd $GSOC_REPO/scripts/functions
/usr/bin/time -v python mpr_jax_numpyro.py $MODEL $BUDGET $EPS $* --SC_size 88 --save_dir $OUT --save_draws"
  if [ -n "${DRY:-}" ]; then echo "[dry] ${name} (${hours}h): $*"; return; fi
  sbatch --parsable "${FLAGS[@]}" --job-name="$name" --time="${hours}:00:00" \
    --output="$OUT/logs/${name}-%j.out" --wrap="$cmd"
  echo "[submit] $name"
}

# --- G*=0.2 (below the chaotic threshold): the depth/cost/accuracy comparison ---
for DEPTH in 6 3 1; do
  submit "probe_nuts_d${DEPTH}_G02_${STAT}" 2 --sampler nuts --max_tree_depth "$DEPTH" --G 0.2
done
submit "probe_hmc_n${HMC_STEPS}_G02_${STAT}" 2 --sampler hmc --hmc_num_steps "$HMC_STEPS" --G 0.2

# --- G*=0.5 (at/above the threshold): same cheapest config, to see the collapse start ---
submit "probe_nuts_d3_G05_${STAT}" 2 --sampler nuts --max_tree_depth 3 --G 0.5

echo "[note] compare across logs: grep -h 'num_steps\|runtime_sec\|rel_err' $OUT/logs/*.out"
echo "[note] /usr/bin/time -v in each log gives wall-clock even if the python summary CSV"
echo "       is incomplete (e.g. truncated by a NaN/divergence at G*=0.5)."
