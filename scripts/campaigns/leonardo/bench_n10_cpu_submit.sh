#!/usr/bin/env bash
# The CPU side of the n=10 benchmark on Leonardo, for the same 9 couplings as
# bench_n10_submit.sh. Two arms, as in the paper's earlier n=10 comparison:
#
#   jax   same JAX code as the GPU cells, only the device changes: rwmh, demc, smc_lik,
#         smc_abc, smc_abc_demc at batch 64, the narrowest GPU width, same budgets and
#         --adapt_rw. 8 cores, i.e. the share of a node that comes with one GPU.
#   pymc  the host-side reference: Metropolis, DEMetropolis, DEMetropolisZ, slice, SMC and
#         ABC-SMC at 1000/1000. epsilon=1 (= obs_err, calibrated), not the old default 10.
#         4 cores. Needs the env from setup_env_pymc.sh.
#
# Runs on CPU cores of the Booster partition with no GPU requested: the project has no
# budget on the DCGP (CPU) partition.
#
# One SLURM array per sampler, task 0-17 = (FC,FCD) x 9 G*. A task whose benchmark file
# already exists is skipped, so re-running this script only fills gaps.
#
# WALLTIMES: at least 2.5x the slowest run on record for that sampler (ulysses/doslis).
# PyMC SMC took up to 26.6 h there, hence the 4-day QOS for the three slow samplers.
#
# Usage:  PILOT=1 ./bench_n10_cpu_submit.sh      # every sampler, tiny budget, G*=0.5
#         ./bench_n10_cpu_submit.sh              # both arms
#         ./bench_n10_cpu_submit.sh jax          # one arm (or pymc)
#         DRY=1 ./bench_n10_cpu_submit.sh
#         ONLY="slice smclik" ./bench_n10_cpu_submit.sh pymc
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYMC_SETUP="$(LEO_CONDA_ENV="${PYMC_ENV:-jax_n88_pymc}"; source "$HERE/config.sh"; printf '%s' "$LEO_ENV_SETUP")"
source "$HERE/config.sh"

ARMS=("$@"); [ $# -eq 0 ] && ARMS=(jax pymc)
OUT="$LEO_RESULTS/bench_n10_leonardo_cpu_grid9"
TASKS="0-17"; NW=1000; NS=1000; STAGES=50
if [ -n "${PILOT:-}" ]; then
  OUT="${OUT}_pilot"; TASKS="4,13"; NW=20; NS=20; STAGES=3      # tasks 4, 13 = G*=0.5
fi
[ -n "${DRY:-}" ] || mkdir -p "$OUT/logs"
FAILED=""

PRE='set -eo pipefail
GS=(0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9); STATS=(FC FCD)
G=${GS[$((SLURM_ARRAY_TASK_ID % 9))]}; STAT=${STATS[$((SLURM_ARRAY_TASK_ID / 9))]}
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
have () { compgen -G "$1" > /dev/null; }
echo "G=$G stat=$STAT host=$(hostname) cpus=$SLURM_CPUS_PER_TASK start=$(date)"'

submit () {          # submit <name> <hours> <cpus> <mem> <body>
  local name="$1" hours="$2" cpus="$3" mem="$4" body="$5" qos=()
  [ -n "${ONLY:-}" ] && [[ " $ONLY " != *" ${name#*_} "* ]] && return 0
  [ -n "${PILOT:-}" ] && hours=4
  [ "$hours" -gt 24 ] && qos=(--qos=boost_qos_lprod)
  if [ -n "${DRY:-}" ]; then
    echo "[dry] $name array=$TASKS ${hours}h ${cpus}cpu ${mem} ${qos[*]:-}"; return 0
  fi
  local id="" try
  for try in 1 2 3 4 5; do
    # A timed-out sbatch may still have been accepted: look before resubmitting.
    if [ "$try" -gt 1 ]; then
      id=$(squeue -u "$USER" -h -n "$name" -o %F | head -1); [ -n "$id" ] && break
    fi
    id=$(sbatch --parsable --account="$LEO_ACCOUNT" --partition="$LEO_PARTITION" \
           "${qos[@]}" --nodes=1 --ntasks=1 --cpus-per-task="$cpus" --mem="$mem" \
           --array="$TASKS" --job-name="$name" --time="${hours}:00:00" \
           --output="$OUT/logs/${name}-%A_%a.out" --wrap="$body" | cut -d';' -f1) && break
    id=""; echo "[retry $try/5] $name" >&2; sleep "$((try * 5))"
  done
  if [ -z "$id" ]; then FAILED="$FAILED $name"; else echo "[submit] $id  $name"; fi
}

# COMMON mirrors run_gpu_pool.py, so a JAX CPU cell differs from its GPU twin by device only.
COMMON="--grad_method fd --grad_horizon 100 --SC_type data --SC_size 10 --fast_bold \
--cut 10 --tr 1 --t_end 30000 --seed 42 --save_dir $OUT"

jax_body () {        # jax_body <sampler tag> <flags...>   (one run)
  local tag="$1"; shift
  echo "have \"$OUT/benchmark_G\${G}_*_sampler_${tag}_which_stat_\${STAT}_cpu_*.csv\" || \
python mpr_jax_numpyro.py $* --which_stat \$STAT --G \$G $COMMON"
}

for ARM in "${ARMS[@]}"; do case "$ARM" in
jax)
  HEAD="$LEO_ENV_SETUP
$PRE
cd $GSOC_REPO/scripts/functions"
  for S in rwmh demc; do
    submit "b10Cjax_$S" 12 8 60G "$HEAD
$(jax_body "$S" --sampler "$S" --n_chains 64 --n_warmup $NW --n_samples $NS)"
  done
  SMC="--n_particles 64 --n_stages $STAGES --n_mcmc 5 --adapt_rw"
  submit "b10Cjax_smc" 10 8 60G "$HEAD
$(jax_body smc_lik --sampler smc_lik $SMC)
$(jax_body smc_abc --sampler smc_abc $SMC)
$(jax_body smc_abc_demc --sampler smc_abc --smc_move demc $SMC)" ;;
pymc)
  for SPEC in metropolis:12:2 demetropolisz:12:2 demetropolis:24:4 slice:48:2 smclik:72:2 smcabc:72:2; do
    IFS=: read -r S H NC <<< "$SPEC"
    submit "b10Cpymc_$S" "$H" 4 30G "$PYMC_SETUP
$PRE
# one compile cache per task: shared, 100+ tasks queue on its lock
export PYTENSOR_FLAGS=base_compiledir=\$(mktemp -d)
cd $GSOC_REPO/scripts/functions
have \"$OUT/benchmark_G\${G}_*_sampler_${S}_which_stat_\${STAT}_epsilon_*.csv\" || \
python mpr_jax_pymc.py --sampler $S --which_stat \$STAT --epsilon 1.0 --G \$G \
--SC_type data --SC_size 10 --fast_bold --cut 10 --tr 1 --t_end 30000 \
--n_warmup $NW --n_samples $NS --n_chains $NC --sample_cores 2 --n_prior 1000 \
--seed 42 --save_dir $OUT"
  done ;;
*) echo "arm must be jax or pymc" >&2; exit 2 ;;
esac; done
echo "DONE. out: $OUT  failed:${FAILED:- none}"
