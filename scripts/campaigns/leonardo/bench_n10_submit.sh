#!/usr/bin/env bash
# The n=10 sampler-comparison matrix on Leonardo Booster -- same structure and same
# run_gpu_pool.py as bench_n88_submit.sh, just --SC_size 10 and much smaller walltime
# asks (the 10-node network is far cheaper per forward pass than the 88-node one).
#
# WHY THIS EXISTS (2026-12-30): the n=10 matrix in master_results.csv only ever covered
# G* in {0.2, 0.33, 0.5, 0.7} (same four points used at n=88), generated piecemeal on
# doslis over several months, not as one reproducible driver. Monica wants a clean
# 9-point grid (0.1-0.9) at BOTH scales, discarding the old 4-point set rather than
# topping it up, so this script mirrors bench_n88_submit.sh's structure exactly (same
# flags, same --adapt_rw SMC fix, same 5-sampler core: rwmh, demc, smc_lik, smc_abc,
# smc_abc_demc; slice excluded at both scales as too expensive for a full G sweep) so the
# two result sets are produced the same way and are directly comparable.
#
# WALLTIMES are NOT re-probed on Leonardo for n=10 (no probe run yet at this scale on
# this cluster). Scaled down from the doslis/laptop measurements already in
# master_results.csv (core grid: rwmh/demc up to ~2.0h at batch 4096, smc_lik/smc_abc up
# to ~0.7h), with a similar ~1.5x margin to bench_n88_submit.sh's. Leonardo's A100/H100
# should be at least as fast as doslis's L4s, so these are conservative upper bounds, not
# tight estimates -- if a cell times out, raise MCMC_H/SMC_H via the env and resubmit
# just that job.
#
# NO FIXED-STEP CONTROL (EXACT) by default: that control in bench_n88_submit.sh exists
# because the UGent n=88 campaign's fixed SMC step collapsed the FC posterior and this
# script's --adapt_rw fix needed a same-cluster A/B check. Nothing at n=10 has shown that
# failure mode, so there is no baseline to reproduce here. Pass EXACT=1 if you want it
# anyway (same mechanics as the n88 script, G=0.5 only).
#
# Usage:  (account Sis26_piasini is the default, see config.sh)
#         ./bench_n10_submit.sh FC FCD      # both statistics, full 9-point G grid (default)
#         DRY=1 ./bench_n10_submit.sh FC FCD                    # preview, no sbatch
#         GS="0.0 0.1 ... 1.0" OUT_SUFFIX=_grid11 ./bench_n10_submit.sh FC FCD
#           # override the default grid/output dir; OUT_SUFFIX always defaults to _grid9
#           # so a bare run never collides with an earlier campaign's output directory.
#         ONLY=smc ./bench_n10_submit.sh FC # just the SMC arm (or ONLY=mcmc)
#         DEP=afterany:123 ./bench_n10_submit.sh FC
#         T_END=300000 ./bench_n10_submit.sh FC FCD   # see bench_n88_submit.sh for the
#           # scaling/abort logic this shares verbatim.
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
OUT="$LEO_RESULTS/bench_n10_leonardo${SUFFIX}"            # adaptive SMC + all MCMC
OUT_EXACT="$LEO_RESULTS/bench_n10_leonardo_fixedstep${SUFFIX}"
mkdir -p "$OUT/logs" "$OUT_EXACT/logs"
mapfile -t FLAGS < <(leo_sbatch_flags)

# Walltime asks below (originally 3h/2h/1h) are set at T_END=30000 from doslis-measured runtimes
# (master_results.csv core grid, SC_size=10): worst observed MCMC cell ~2.0h, worst SMC
# cell ~0.7h, with margin. Same scaling/abort behaviour as bench_n88_submit.sh.
RATIO=$(awk -v t="$T_END" 'BEGIN{printf "%.6f", t/30000}')
scale_hours () { awk -v b="$1" -v r="$RATIO" 'BEGIN{v=b*r; h=(v==int(v))?v:int(v)+1; print (h<1)?1:h}'; }
# Raised 2027-01-02 from 3/2/1: on Leonardo an n=10 SMC point takes ~27 min at ANY batch
# width, so 8 of them (smc) and 4 (smc_demc) never fitted and all 36 SMC jobs timed out;
# MCMC points ran up to 2.9 h. bench_n10_fill_smc.sh fills the cells that were lost.
MCMC_H=$(scale_hours 5); SMC_H=$(scale_hours 6); SMCDEMC_H=$(scale_hours 3)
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
python run_gpu_pool.py $* --SC_size 10 --t_end $T_END --gpu_only --gpu_concurrency 1 --results_dir $out"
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
          submit "b10L_${S}_${STAT}_G${G}_nc${B}" "$MCMC_H" "$OUT" \
            --suite mcmc --mcmc_samplers "$S" --batch_sizes "$B" \
            --which_stat "$STAT" --G "$G" --n_warmup 1000 --n_samples 1000
        done
      done
    fi
    if [ "${ONLY:-}" != "mcmc" ]; then
      submit "b10L_smc_${STAT}_G${G}"     "$SMC_H" "$OUT" --suite smc --smc_samplers smc_lik smc_abc \
        --adapt_rw --which_stat "$STAT" --G "$G" --n_stages 50 --n_mcmc 5
      submit "b10L_smcdemc_${STAT}_G${G}" "$SMCDEMC_H" "$OUT" --suite smc --smc_samplers smc_abc \
        --smc_move demc --adapt_rw --which_stat "$STAT" --G "$G" --n_stages 50 --n_mcmc 5
    fi
  done
  if [ "${EXACT:-0}" = "1" ] && [ "${ONLY:-}" != "mcmc" ]; then
    submit "b10L_smcFIXED_${STAT}_G0.5" "$SMC_H" "$OUT_EXACT" --suite smc \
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
