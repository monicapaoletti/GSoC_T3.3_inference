#!/usr/bin/env bash
# Where does the LIKELIHOOD peak, relative to the truth that generated the data?
#
# WHY. The n=88 1-D SBC fails (KS p=4e-4 / 9e-4) with the truth landing low in the
# posterior on 48% of replicates, while the same pipeline at n=10 is textbook-calibrated
# (p=0.86/0.87). smc_lik and smc_abc fail identically and agree replicate-by-replicate at
# r=0.92, which rules out the sampler: two different algorithms cannot share one artefact
# that precisely. So the defect is upstream of the sampler, in the shared part -- forward
# model, FCD statistic, standardisation, or the likelihood's noise model.
#
# This removes the sampler from the question entirely. --profile_grid evaluates the exact
# Gaussian log-likelihood and the ABC distance on a grid of G, using the identical obs,
# seed, standardisation and forward a real run would use, and reports where each peaks.
#   argmax sits ABOVE G_true systematically -> the defect is in the forward/statistic, and
#     every sampler is exonerated for good.
#   argmax sits ON G_true -> the likelihood is fine and the bias appears downstream of it
#     (prior handling, the SMC target, the rank computation).
#
# THE SAME 12 REPLICATES ARE RUN AT n=88 AND n=10, and they are not a random dozen: six
# have the LOWEST SBC ranks and six the highest. If the likelihood's offset tracks the rank
# across those two groups, the mechanism is confirmed on the very replicates that produced
# the failure. n=10 is the control -- the size at which this pipeline is known to calibrate.
#
# Cheap: one batched forward sweep per replicate, no sampling. Minutes, not GPU-hours, so
# it can share the cluster with a running SBC campaign.
#
# Usage:  sbatch profile_likelihood_n88.sh        (or DRY=1 ./profile_likelihood_n88.sh)
#SBATCH --job-name=p88prof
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

# seed G_true  -- six lowest-rank then six highest-rank replicates of the corrected 1-D SBC
REPS="1072:0.571119 1008:1.208647 1005:0.308322 1097:0.366551 1033:0.613689 1034:0.093482
      1015:0.919122 1049:0.028167 1048:0.457376 1044:1.157088 1002:0.796018 1042:0.640058"

for SC in 88 10; do
  for RS in $REPS; do
    SEED="${RS%%:*}"; GT="${RS##*:}"
    # Every flag mirrors what sbc_run.py passes, so the profiled likelihood is byte-for-byte
    # the one the failing replicate was fitted under. --scale is irrelevant here (no prior
    # is used) but is kept so the run tag matches its SBC sibling.
    CMD=(python mpr_jax_numpyro.py --sampler smc_lik --which_stat FCD
         --G "$GT" --seed "$SEED" --save_dir "$OUT"
         --SC_type data --SC_size "$SC" --t_end 30000 --tr 1 --cut 10
         --scale 0.5 --fast_bold --profile_grid 61)
    if [ -n "${DRY:-}" ]; then echo "[dry] SC=$SC seed=$SEED G*=$GT"; continue; fi
    echo "=== SC=$SC seed=$SEED G_true=$GT ==="
    "${CMD[@]}" 2>&1 | grep -E "^\[profile\]|Error|Traceback"
  done
done
echo "[profile] all done -> $OUT"
