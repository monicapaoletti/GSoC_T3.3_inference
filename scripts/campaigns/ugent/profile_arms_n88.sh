#!/usr/bin/env bash
# The two arms profile_likelihood_n88.sh does not reach.
#
# That job contrasts n=88 against n=10 on FCD, which isolates the NETWORK/forward. It does
# not separate the forward from the STATISTIC, and it cannot see whether deriving the
# feature standardisation from each replicate's own ground truth is what breaks SBC --
# because the centring cancels out of the likelihood's optimum and only the scaling
# reweights it. Two extra arms, same 12 replicates, same grid, so every curve is comparable:
#
#   ARM B (statistic):      identical runs on FC instead of FCD. If the FC likelihood peaks
#                           on G_true where the FCD one does not, the defect is in the FCD
#                           statistic, not in the simulation that feeds it.
#   ARM C (standardisation): FCD at n=88 with --std_ref_G pinned to a fixed G, so the
#                           standardisation no longer depends on the replicate's truth. If
#                           the offset disappears, that dependence is the cause.
#
# The reference for ARM C is 0.2922, the median of the 100 SBC prior draws -- a value fixed
# in advance and shared by every replicate, which is exactly the property the truth-derived
# version lacks.
#
# NOT tested here, deliberately: --obs_err. It multiplies the whole log-likelihood by a
# constant, so it cannot move the optimum at all -- it sets the posterior's WIDTH. The
# failure we are chasing is a SHIFT (the truth lands low on 48% of replicates), and a width
# error produces U-shaped or arched ranks instead. So obs_err is disfavoured by the symptom
# before any run, and a profile could not test it regardless.
#
# Usage:  sbatch profile_arms_n88.sh      (or DRY=1 ./profile_arms_n88.sh)
#SBATCH --job-name=p88arms
#SBATCH --time=03:00:00
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=120G
set -uo pipefail

source "$VSC_DATA_VO_USER/env.sh"
cd "$GSOC_REPO/scripts/functions"

OUT="$VSC_DATA_VO_USER/results/profile_n88"
mkdir -p "$OUT"
STD_REF=0.2922

REPS="1072:0.571119 1008:1.208647 1005:0.308322 1097:0.366551 1033:0.613689 1034:0.093482
      1015:0.919122 1049:0.028167 1048:0.457376 1044:1.157088 1002:0.796018 1042:0.640058"

run_one () {   # run_one <stat> <SC> <label> [extra flags...]
  local STAT="$1" SC="$2" LABEL="$3"; shift 3
  for RS in $REPS; do
    local SEED="${RS%%:*}" GT="${RS##*:}"
    if [ -n "${DRY:-}" ]; then echo "[dry] $LABEL stat=$STAT SC=$SC seed=$SEED G*=$GT $*"; continue; fi
    echo "=== $LABEL stat=$STAT SC=$SC seed=$SEED G_true=$GT ==="
    python mpr_jax_numpyro.py --sampler smc_lik --which_stat "$STAT" \
      --G "$GT" --seed "$SEED" --save_dir "$OUT/$LABEL" \
      --SC_type data --SC_size "$SC" --t_end 30000 --tr 1 --cut 10 \
      --scale 0.5 --fast_bold --profile_grid 61 "$@" 2>&1 \
      | grep -E "^\[profile\]|Error|Traceback"
  done
}

run_one FC  88 armB_FC_n88
run_one FC  10 armB_FC_n10
run_one FCD 88 armC_stdref_n88 --std_ref_G "$STD_REF"
echo "[profile] arms done -> $OUT"
