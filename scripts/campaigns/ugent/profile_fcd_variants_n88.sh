#!/usr/bin/env bash
# Can FCD be FIXED at 88 nodes, rather than abandoned for FC?
#
# THE MEASUREMENT. profile_fine_n88.sh established the yardstick: the median distance from
# the likelihood's peak to the truth, over the same 12 replicates. FCD at 88 nodes scores
# 0.0375; FC scores 0.0025, fifteen times sharper; FCD at 10 nodes scores 0.0090. Any FCD
# variant that pulls its score toward FC's is a candidate fix, and this costs one batched
# forward sweep per replicate rather than the ~12 GPU-h of an SBC.
#
# THE HYPOTHESIS BEING TESTED. FCD is extracted with wwidth=30, olap=0.94 -- a shift of TWO
# samples, so neighbouring windows share 28 of their 30 points. The FCD matrix is therefore
# thousands of near-duplicate entries, and the Gaussian likelihood treats every one as
# independent evidence. Over-counting redundant evidence is precisely what makes a
# likelihood too sharp and its peak noise-driven, which is the defect measured. Lowering the
# overlap trades feature count for independence; banding restricts the lag range instead.
#
# These three knobs (--wwidth/--olap/--maxWindows) parsed but were IGNORED until now: every
# call site hardcoded 30/0.94. The CLI defaults were set to 30/0.94 when they were made live,
# so the baseline arm below must reproduce profile_fine_n88.sh exactly -- it is the control
# that proves the plumbing did not change the statistic.
#
#SBATCH --job-name=p88fcdv
#SBATCH --time=06:00:00
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=120G
set -uo pipefail

source "$VSC_DATA_VO_USER/env.sh"
cd "$GSOC_REPO/scripts/functions"

OUT="$VSC_DATA_VO_USER/results/profile_fcdvar_n88"
mkdir -p "$OUT"
HALF=0.12
NPTS=241

REPS="1072:0.571119 1008:1.208647 1005:0.308322 1097:0.366551 1033:0.613689 1034:0.093482
      1015:0.919122 1049:0.028167 1048:0.457376 1044:1.157088 1002:0.796018 1042:0.640058"

run_variant () {   # run_variant <label> <stat> [extra flags...]
  local LABEL="$1" STAT="$2"; shift 2
  echo "########## $LABEL  (stat=$STAT $*) ##########"
  for RS in $REPS; do
    local SEED="${RS%%:*}" GT="${RS##*:}" LO HI
    LO=$(python3 -c "print(max(float('$GT') - $HALF, 1e-4))")
    HI=$(python3 -c "print(float('$GT') + $HALF)")
    if [ -n "${DRY:-}" ]; then echo "[dry] $LABEL seed=$SEED G*=$GT $*"; continue; fi
    python mpr_jax_numpyro.py --sampler smc_lik --which_stat "$STAT" \
      --G "$GT" --seed "$SEED" --save_dir "$OUT/$LABEL" \
      --SC_type data --SC_size 88 --t_end 30000 --tr 1 --cut 10 \
      --scale 0.5 --fast_bold \
      --profile_grid "$NPTS" --profile_gmin "$LO" --profile_gmax "$HI" "$@" 2>&1 \
      | grep -E "^\[profile\] G_true|Standardizing|Error|Traceback"
  done
}

# Control: must reproduce profile_fine_n88.sh arm A (median 0.0375) exactly.
run_variant V0_baseline        FCD --olap 0.94
# Less redundant windows: shift 6, 15, 30 samples instead of 2.
run_variant V1_olap080         FCD --olap 0.80
run_variant V2_olap050         FCD --olap 0.50
run_variant V3_olap000         FCD --olap 0.00
# Longer windows: a steadier per-window FC, fewer of them.
run_variant V4_w60_olap050     FCD --wwidth 60 --olap 0.50
# Restrict the lag range in physical time instead of thinning the windows.
run_variant V5_band50          FCD --olap 0.94 --fcd_band 50
echo "[profile] FCD variant sweep done -> $OUT"
