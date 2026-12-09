#!/usr/bin/env bash
# First-ever HMCECS run at n=88: does it run at all, how long per iteration, what does it
# recover? Cheap and short on purpose (same philosophy as nuts_n88_depth_probe.sh) --
# this calibrates a real campaign's budget, it is not one itself.
#
# subsample_size defaults: FC has 3828 components at n=88, FCD a fixed 231 regardless of
# N (see the paper's feature-dimension discussion) -- so the two get different defaults,
# both roughly 15-20% of their n_obs. chain_method is forced to 'sequential' inside
# mpr_jax_numpyro.py itself (HMCECS is not vmap-compatible under NumPyro 0.19, verified
# 2026-12-03), so n_chains here mainly trades wall-clock for more post-warmup samples,
# not parallelism -- keep it small for the pilot.
#
# Usage:  ./hmcecs_n88_pilot.sh FCD              # one statistic (default FCD)
#         DRY=1 ./hmcecs_n88_pilot.sh FCD        # print sbatch lines, submit nothing
#         SUBSAMPLE=800 ./hmcecs_n88_pilot.sh FC # override the default subsample_size
#         GRAD_METHOD=fd ./hmcecs_n88_pilot.sh FCD   # see nuts_n88_depth_probe.sh header:
#           the 2026-12-03 autodiff default drove NUTS's step size to collapse even below
#           the chaotic threshold at this network size; this pilot's first run (autodiff,
#           2026-12-03) showed the identical signature (step 2.34 -> 1.79e-4 by iter 5,
#           per-iter cost 47s -> 1090s by iter 10, walltime-killed with zero draws) since
#           it differentiates the same (sub-sampled) likelihood. fd tests the same fix.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/config.sh"

STAT="${1:-FCD}"
case "$STAT" in FC|FCD) ;; *) echo "STAT must be FC or FCD" >&2; exit 2;; esac
if [ "$STAT" = "FC" ]; then DEFAULT_SS=500; else DEFAULT_SS=50; fi
SS="${SUBSAMPLE:-$DEFAULT_SS}"
GRAD_METHOD="${GRAD_METHOD:-autodiff}"
case "$GRAD_METHOD" in autodiff|fd) ;; *) echo "GRAD_METHOD must be autodiff or fd" >&2; exit 2;; esac
OUT="$LEO_RESULTS/hmcecs_n88_pilot"; [ "$GRAD_METHOD" = "fd" ] && OUT="${OUT}_fd"
mkdir -p "$OUT/logs"
mapfile -t FLAGS < <(leo_sbatch_flags)

MODEL="--SC_type data --fast_bold --cut 10 --tr 1 --t_end 30000 --seed 42 --which_stat $STAT"
EPS=""; [ "$STAT" = "FCD" ] && EPS="--fc_eps 1e-6"
# Short budget, small chain count: this is a "does it run, how fast" check, not a fit.
BUDGET="--sampler hmcecs --subsample_size $SS --num_blocks 4 --n_chains 8 --n_warmup 50 --n_samples 50 --max_tree_depth 6 --grad_method $GRAD_METHOD"

submit () {          # submit <name> <hours> <extra mpr_jax_numpyro.py args...>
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

# G*=0.2 (below the chaotic threshold) -- same reasoning as the NUTS probe.
submit "hmcecs_pilot_ss${SS}_G02_${STAT}" 2 --G 0.2

echo "[note] check: grep -h 'runtime_sec\|rel_err' $OUT/logs/*.out, or tail the log directly --"
echo "       the summary CSV may be absent if it NaNs/diverges, but the log always shows"
echo "       how far it got and /usr/bin/time -v gives wall-clock either way."
