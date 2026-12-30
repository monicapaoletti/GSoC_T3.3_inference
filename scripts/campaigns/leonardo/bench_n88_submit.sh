#!/usr/bin/env bash
# The n=88 sampler-comparison matrix on Leonardo Booster -- the same matrix the UGent
# campaign ran (scripts/campaigns/ugent/bench_n88_submit.sh, results pulled to
# results/2026-09-24_paper_assets_n88/), with ONE deliberate change and one control.
#
# THE CHANGE: SMC cells run with --adapt_rw. At UGent the SMC kernel used the fixed
# rw_step=0.1 and the FC posteriors collapsed (G_sd exactly 0 in most cells, truth >3 sd
# away in 43 of 48). Those numbers cannot go in the paper, so this run fixes the kernel.
#
# THE CONTROL (EXACT=1, default): smc_lik + smc_abc at G=0.5 on FC and FCD, re-run with
# the UGent fixed step, into a separate directory. That cell is the cross-cluster
# reproducibility check for the SMC arm. The MCMC cells (rwmh, demc) need no separate
# control: --adapt_rw does not touch them, so every MCMC cell here IS an exact replica of
# its UGent counterpart and compares one-to-one.
#
# ONE JOB PER (sampler, stat, G, batch) FOR MCMC. A UGent MCMC cell was a 4-point sweep
# over n_chains taking ~11 h on an H100 NVL; on an A100 that may not fit a 24 h cap. One
# point per job (~3.4 h on H100 at nc4096) leaves room for a slower card, and a lost point
# is a one-job resubmit. SMC cells stay as 4-point sweeps (~1.8 h on H100).
#
# Walltimes set from the Leonardo probe (2026-11-25): A100/H100 = 1.20-1.37 over batches
# 64-4096, applied to UGent's recorded run times. Longest predicted job: MCMC point 4.6 h
# (7 h asked), SMC cell 3.6 h (5 h), SMC-DEMC cell 1.8 h (3 h).
#
# SLICE IS ABSENT, as at UGent: at rwmh's 1000/1000 budget it costs ~64 h per batch size
# at 88 nodes. Report its absence as a result about the sampler.
#
# Usage:  (account Sis26_piasini is the default, see config.sh)
#         ./bench_n88_submit.sh FC FCD      # both statistics, full 9-point G grid (default)
#         DRY=1 ./bench_n88_submit.sh FC FCD
#         EXACT=0 ./bench_n88_submit.sh FCD # skip the fixed-step control
#         ONLY=smc ./bench_n88_submit.sh FC # just the SMC arm (or ONLY=mcmc)
#         DEP=afterany:123 ./bench_n88_submit.sh FC
#
#         GS="0.0 0.1 ... 1.0" OUT_SUFFIX=_grid11 ./bench_n88_submit.sh FC FCD
#           # override the default grid/output dir (e.g. finer/coarser G); OUT_SUFFIX
#           # always defaults to _grid9 (the 0.1-0.9 default grid's own results dir) so a
#           # bare run never collides with an earlier campaign's output directory.
#         T_END=300000 ./bench_n88_submit.sh FC FCD
#           # longer horizon. Cost scales ~linearly with T_END (measured: a 10x horizon
#           # is ~10x wall-clock for one forward pass). At T_END=300000 the scaled mcmc
#           # and smc(rw) asks blow past LEO_MAXH (24h default) -- the script refuses to
#           # submit those arms and tells you so, rather than letting sbatch clamp the
#           # walltime and have the job die mid-run with zero draws (see the NUTS n=88
#           # pilot: that is exactly what a walltime-killed cell looks like). Get a
#           # longer-walltime QOS (LEO_QOS) and raise LEO_MAXH to actually run it, or
#           # pass FORCE=1 to submit anyway and accept the clamp.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/config.sh"

if [ $# -eq 0 ]; then STATS=(FC FCD); else STATS=("$@"); fi
# Default grid is the clean 9-point 0.1-0.9 sweep (2026-12-30), replacing the old
# 4-point {0.2, 0.33, 0.5, 0.7} set rather than topping it up -- override via GS.
IFS=' ' read -r -a GS <<< "${GS:-0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9}"
BATCHES=(64 256 1024 4096)
T_END="${T_END:-30000}"
SUFFIX="${OUT_SUFFIX:-_grid9}"
OUT="$LEO_RESULTS/bench_n88_leonardo${SUFFIX}"            # adaptive SMC + all MCMC
OUT_EXACT="$LEO_RESULTS/bench_n88_leonardo_fixedstep${SUFFIX}"
mkdir -p "$OUT/logs" "$OUT_EXACT/logs"
mapfile -t FLAGS < <(leo_sbatch_flags)

# Walltime asks below (7h/5h/3h) were set at T_END=30000 from the Leonardo probe
# (2026-11-25): predicted actuals MCMC 4.6h, SMC(rw) 3.6h, SMC-DEMC 1.8h, with a
# ~1.4-1.7x margin baked into the asks. Scale both the predicted actual and the ask by
# T_END/30000 and refuse the arms that would need clamping instead of silently eating it.
RATIO=$(awk -v t="$T_END" 'BEGIN{printf "%.6f", t/30000}')
scale_hours () { awk -v b="$1" -v r="$RATIO" 'BEGIN{v=b*r; h=(v==int(v))?v:int(v)+1; print (h<1)?1:h}'; }
MCMC_H=$(scale_hours 7); SMC_H=$(scale_hours 5); SMCDEMC_H=$(scale_hours 3)
if [ "$T_END" != "30000" ]; then
  echo "[t_end] ${T_END} = ${RATIO}x of 30000 -> asks: mcmc ${MCMC_H}h, smc ${SMC_H}h, smc_demc ${SMCDEMC_H}h (cap ${LEO_MAXH}h)" >&2
  if { [ "$MCMC_H" -gt "$LEO_MAXH" ] || [ "$SMC_H" -gt "$LEO_MAXH" ]; } && [ "${FORCE:-0}" != "1" ]; then
    echo "[abort] mcmc and/or smc(rw) asks exceed the ${LEO_MAXH}h cap at T_END=${T_END}." \
         "Raise LEO_MAXH (and get a matching LEO_QOS), set FORCE=1 to submit anyway" \
         "knowing those cells will be clamped and likely walltime-killed mid-run, or drop" \
         "back to T_END=30000 (default)." >&2
    exit 1
  fi
fi

SUBMITTED=""
FAILED=""
submit () {          # submit <name> <hours> <outdir> <run_gpu_pool args...>
  local name="$1" hours; hours=$(leo_hours "$2"); local out="$3"; shift 3
  local dep=(); [ -n "${DEP:-}" ] && dep=(--dependency="$DEP")
  local cmd="$LEO_ENV_SETUP
cd $GSOC_REPO/scripts/functions
python run_gpu_pool.py $* --SC_size 88 --t_end $T_END --gpu_only --gpu_concurrency 1 --results_dir $out"
  if [ -n "${DRY:-}" ]; then echo "[dry] ${name} (${hours}h) -> ${out##*/}: $*"; return; fi
  # sbatch occasionally times out talking to slurmctld ("Socket timed out on send/recv
  # operation") when ~180 jobs are submitted back to back -- transient control-plane
  # congestion, not a problem with the job itself (seen 2026-12-30: 8/182 and 27/180
  # submitted before one such hiccup, under set -e, silently killed the rest of each run).
  # Retry with backoff instead, and keep going on the rest of the grid if a cell still
  # can't get through after 5 tries.
  local id="" try err
  for try in 1 2 3 4 5; do
    id=$(sbatch --parsable "${dep[@]}" "${FLAGS[@]}" --job-name="$name" \
           --time="${hours}:00:00" --output="$out/logs/${name}-%j.out" \
           --wrap="$cmd" 2>"/tmp/sbatch_err_$$_${try}" | cut -d';' -f1) && break
    err=$(cat "/tmp/sbatch_err_$$_${try}" 2>/dev/null); rm -f "/tmp/sbatch_err_$$_${try}"
    echo "[retry ${try}/5] $name: ${err:-sbatch failed}" >&2
    id=""; sleep "$((try * 3))"
  done
  if [ -z "$id" ]; then
    echo "[FAILED] $name -- gave up after 5 attempts, not submitted" >&2
    FAILED="${FAILED:+$FAILED }$name"
    return 0
  fi
  SUBMITTED="${SUBMITTED:+$SUBMITTED:}$id"
  echo "[submit] $id  $name"
  sleep 0.4     # pace submissions so slurmctld isn't hit with ~180 requests back to back
}

for STAT in "${STATS[@]}"; do
  for G in "${GS[@]}"; do
    if [ "${ONLY:-}" != "smc" ]; then
      for S in rwmh demc; do
        for B in "${BATCHES[@]}"; do
          submit "b88L_${S}_${STAT}_G${G}_nc${B}" "$MCMC_H" "$OUT" \
            --suite mcmc --mcmc_samplers "$S" --batch_sizes "$B" \
            --which_stat "$STAT" --G "$G" --n_warmup 1000 --n_samples 1000
        done
      done
    fi
    if [ "${ONLY:-}" != "mcmc" ]; then
      submit "b88L_smc_${STAT}_G${G}"     "$SMC_H" "$OUT" --suite smc --smc_samplers smc_lik smc_abc \
        --adapt_rw --which_stat "$STAT" --G "$G" --n_stages 50 --n_mcmc 5
      submit "b88L_smcdemc_${STAT}_G${G}" "$SMCDEMC_H" "$OUT" --suite smc --smc_samplers smc_abc \
        --smc_move demc --adapt_rw --which_stat "$STAT" --G "$G" --n_stages 50 --n_mcmc 5
    fi
  done
  # Fixed-step control: same flags as UGent, no --adapt_rw, separate directory.
  if [ "${EXACT:-1}" = "1" ] && [ "${ONLY:-}" != "mcmc" ]; then
    submit "b88L_smcFIXED_${STAT}_G0.5" "$SMC_H" "$OUT_EXACT" --suite smc \
      --smc_samplers smc_lik smc_abc --which_stat "$STAT" --G 0.5 --n_stages 50 --n_mcmc 5
  fi
done
echo "[submit] out_dir: $OUT  (control: $OUT_EXACT)"
echo "JOBIDS=$SUBMITTED"
if [ -n "$FAILED" ]; then
  n=$(wc -w <<< "$FAILED")
  echo "[warn] ${n} job(s) never got submitted after 5 retries each -- resubmit just these:" >&2
  tr ' ' '\n' <<< "$FAILED" >&2
  echo "FAILED=$FAILED"
  exit 1
fi
