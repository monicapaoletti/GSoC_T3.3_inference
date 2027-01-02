#!/usr/bin/env bash
# One-off (2027-01-02): the 108 n=10 cells lost to walltime in bench_n10_leonardo_grid9_fixed.
# smc_abc never started (all 72 cells); smc_abc_demc lacks batches 1024 and 4096 (36 cells).
# Same flags and same output directory as bench_n10_submit.sh, so the matrix ends complete.
# 36 jobs, ~27 min per cell.
#
# Usage:  ./bench_n10_fill_smc.sh        (DRY=1 to preview)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/config.sh"
OUT="$LEO_RESULTS/bench_n10_leonardo${OUT_SUFFIX:-_grid9_fixed}"
mkdir -p "$OUT/logs"
mapfile -t FLAGS < <(leo_sbatch_flags)
FAILED=""

submit () {          # submit <name> <hours> <run_gpu_pool args...>
  local name="$1" hours="$2"; shift 2
  local cmd="$LEO_ENV_SETUP
cd $GSOC_REPO/scripts/functions
python run_gpu_pool.py $* --SC_size 10 --t_end 30000 --gpu_only --gpu_concurrency 1 --results_dir $OUT"
  if [ -n "${DRY:-}" ]; then echo "[dry] $name (${hours}h) -> ${OUT##*/}: $*"; return; fi
  local id try
  for try in 1 2 3 4 5; do
    # A timed-out sbatch may still have been accepted: look before resubmitting.
    [ "$try" -gt 1 ] && id=$(squeue -u "$USER" -h -n "$name" -o %i | head -1) && [ -n "$id" ] && break
    id=$(sbatch --parsable "${FLAGS[@]}" --job-name="$name" --time="${hours}:00:00" \
           --output="$OUT/logs/${name}-%j.out" --wrap="$cmd" | cut -d';' -f1) && break
    id=""; echo "[retry $try/5] $name" >&2; sleep "$((try * 5))"
  done
  if [ -z "$id" ]; then FAILED="$FAILED $name"; else echo "[submit] $id  $name"; fi
  sleep 0.4
}

for STAT in FC FCD; do
  for G in 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9; do
    C="--suite smc --smc_samplers smc_abc --adapt_rw --which_stat $STAT --G $G --n_stages 50 --n_mcmc 5"
    submit "b10F_abc_${STAT}_G${G}"  4 $C
    submit "b10F_demc_${STAT}_G${G}" 2 $C --smc_move demc --batch_sizes 1024 4096
  done
done
echo "DONE. failed:${FAILED:- none}"
