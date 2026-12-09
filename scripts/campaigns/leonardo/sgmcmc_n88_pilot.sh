#!/usr/bin/env bash
# First-ever SGLD/SGHMC run at n=88 (BlackJAX, --sampler sgld|sghmc). Same subsampling
# idea as hmcecs_n88_pilot.sh, but NO Metropolis correction at all -- these are
# approximate samplers by construction, and unlike HMCECS/NUTS there is no safe default
# step size: it depends on the likelihood's curvature in z=log(G) space, which itself
# depends on subsample_size and obs_err. STEP_SIZE below is a conservative GUESS (1e-7),
# validated only on a toy linear forward model locally, never on the real 88-node model --
# treat this run as "does it run and what order of magnitude does G land in", not a fit.
# If G_draws come out NaN or wildly off, the step size is almost certainly too large or
# too small respectively; retry with STEP_SIZE=<value> an order of magnitude either way.
#
# Usage:  ./sgmcmc_n88_pilot.sh FCD sgld         # stat + sampler (required)
#         DRY=1 ./sgmcmc_n88_pilot.sh FCD sghmc
#         STEP_SIZE=1e-8 SUBSAMPLE=100 ./sgmcmc_n88_pilot.sh FC sgld
#
# 2026-12-03 FIRST RUN DIAGNOSIS (2026-12-09): both sgld and sghmc were walltime-killed at
# 2h with ZERO output beyond the module-load banner -- not even the `jax.devices()` probe
# line that runs before the model import. That print should be near-instant; its absence
# means stdout was just buffered, not that nothing happened (Python block-buffers when
# --output redirects to a file), so this run is UNDIAGNOSED, not necessarily a hang.
# PYTHONUNBUFFERED=1 is now set below so a re-run's log shows where time actually goes.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/config.sh"

STAT="${1:?usage: sgmcmc_n88_pilot.sh <FC|FCD> <sgld|sghmc>}"
SAMPLER="${2:?usage: sgmcmc_n88_pilot.sh <FC|FCD> <sgld|sghmc>}"
case "$STAT" in FC|FCD) ;; *) echo "STAT must be FC or FCD" >&2; exit 2;; esac
case "$SAMPLER" in sgld|sghmc) ;; *) echo "SAMPLER must be sgld or sghmc" >&2; exit 2;; esac
if [ "$STAT" = "FC" ]; then DEFAULT_SS=500; else DEFAULT_SS=50; fi
SS="${SUBSAMPLE:-$DEFAULT_SS}"
STEP="${STEP_SIZE:-1e-7}"
GRAD_METHOD="${GRAD_METHOD:-autodiff}"
case "$GRAD_METHOD" in autodiff|fd) ;; *) echo "GRAD_METHOD must be autodiff or fd" >&2; exit 2;; esac
OUT="$LEO_RESULTS/sgmcmc_n88_pilot"; [ "$GRAD_METHOD" = "fd" ] && OUT="${OUT}_fd"
mkdir -p "$OUT/logs"
mapfile -t FLAGS < <(leo_sbatch_flags)

MODEL="--SC_type data --fast_bold --cut 10 --tr 1 --t_end 30000 --seed 42 --which_stat $STAT"
EPS=""; [ "$STAT" = "FCD" ] && EPS="--fc_eps 1e-6"
BUDGET="--sampler $SAMPLER --subsample_size $SS --step_size $STEP --n_chains 8 --n_warmup 100 --n_samples 200 --grad_method $GRAD_METHOD"

submit () {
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

submit "${SAMPLER}_pilot_ss${SS}_G02_${STAT}" 2 --G 0.2

echo "[note] check: grep -h 'runtime_sec\|posterior G mean' $OUT/logs/*.out"
echo "[note] G mean wildly off or NaN -> step size is wrong; see header comment."
