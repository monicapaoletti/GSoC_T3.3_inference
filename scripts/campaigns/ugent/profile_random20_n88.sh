#!/usr/bin/env bash
# The UNSELECTED companion to profile_fine_n88.sh: 20 replicates drawn at random.
#
# WHY IT EXISTS. profile_fine_n88.sh profiled the six LOWEST-rank and six HIGHEST-rank
# replicates. That design detects the CORRELATION between the likelihood's displacement and
# the SBC rank beautifully (it found r=-0.71, p=0.010 at n=88, and no such coupling at
# n=10) -- and it destroys any estimate of the MEAN displacement, because it is balanced
# across ranks by construction. Its sample mean was -0.002 and means nothing.
#
# These 20 are drawn with no reference to rank (numpy default_rng(7) over the 100 SBC
# replicates), so their mean offset IS an estimate of the population's. That decides the
# open question: a net SHIFT of the likelihood, an UNDER-DISPERSION of the posterior
# relative to a displacement that averages out, or both.
#
# SUPERSEDES profile_likelihood_n88.sh / profile_arms_n88.sh, which were under-resolved.
# Those swept [1e-4, 4*G_true] in 61 points: spacing 0.02-0.08, against a displacement of
# about 0.011. The offset was a fraction of one grid cell. Worse, linspace(1e-4, 4G, 61)
# happens to place a node at exactly G+7.5e-5, so every replicate dutifully reported
# "argmax = G_true + 0.000075" -- a restatement of the grid, not a measurement. A grid that
# cannot miss the answer cannot confirm it either.
#
# Here the window is G_true +/- 0.12 (about four posterior sd) at 241 points, so spacing is
# ~0.001 and a 0.011 displacement spans ~11 cells. The window is clamped above zero for the
# small truths, and G_true is NOT forced onto the grid.
#
# FOUR ARMS, same 12 replicates throughout (six lowest-rank and six highest-rank from the
# corrected 1-D SBC), so every curve is comparable:
#   A  FCD n=88   the configuration that fails SBC
#   B  FCD n=10   the control: same code, same statistic, the size that calibrates
#   C  FC  n=88   changes only the statistic -> isolates FCD from the simulation
#   D  FCD n=88 with --std_ref_G fixed -> removes the standardisation's dependence on the
#      replicate's own truth, which is both the suspect and, if it works, the fix
#
# Reading it: if A shows a positive offset that B does not, the defect is the forward model
# at 88 nodes. If C removes it, the defect is FCD. If D removes it, the defect is the
# truth-derived standardisation. If none of them move, the likelihood is innocent and the
# bias enters downstream of it.
#
#SBATCH --job-name=p88rand
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=120G
set -uo pipefail

source "$VSC_DATA_VO_USER/env.sh"
cd "$GSOC_REPO/scripts/functions"

OUT="$VSC_DATA_VO_USER/results/profile_rand_n88"
mkdir -p "$OUT"
HALF=0.12
NPTS=241
STD_REF=0.2922

REPS="1000:0.389765 1004:0.140262 1011:0.783468 1012:0.505983 1019:0.186412 1025:0.126701 1027:0.090956 1046:0.687256 1047:0.249208 1049:0.028167 1051:0.233451 1056:0.742413 1066:0.073785 1072:0.571119 1075:0.301689 1076:0.451484 1078:0.219176 1080:0.155317 1084:0.094675 1097:0.366551"

run_arm () {   # run_arm <label> <stat> <SC> [extra flags...]
  local LABEL="$1" STAT="$2" SC="$3"; shift 3
  echo "########## $LABEL  (stat=$STAT SC=$SC $*) ##########"
  for RS in $REPS; do
    local SEED="${RS%%:*}" GT="${RS##*:}"
    local LO HI
    LO=$(python3 -c "print(max(float('$GT') - $HALF, 1e-4))")
    HI=$(python3 -c "print(float('$GT') + $HALF)")
    if [ -n "${DRY:-}" ]; then echo "[dry] $LABEL seed=$SEED G*=$GT window=[$LO,$HI]"; continue; fi
    python mpr_jax_numpyro.py --sampler smc_lik --which_stat "$STAT" \
      --G "$GT" --seed "$SEED" --save_dir "$OUT/$LABEL" \
      --SC_type data --SC_size "$SC" --t_end 30000 --tr 1 --cut 10 \
      --scale 0.5 --fast_bold \
      --profile_grid "$NPTS" --profile_gmin "$LO" --profile_gmax "$HI" "$@" 2>&1 \
      | grep -E "^\[profile\] G_true|Error|Traceback"
  done
}

run_arm A_FCD_n88 FCD 88
run_arm B_FCD_n10 FCD 10
run_arm D_stdref_n88 FCD 88 --std_ref_G "$STD_REF"
echo "[profile] fine sweep done -> $OUT"
