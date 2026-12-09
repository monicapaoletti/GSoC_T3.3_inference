#!/usr/bin/env bash
# Run rerun_missing_n88.sh's SCAN at the end of the campaign, not at submit time.
#
# WHY A JOB AND NOT JUST A COMMAND. rerun_missing_n88.sh derives the gap when it is
# invoked, and its evidence is a summary_*.csv with no matching benchmark_*.csv. That has
# two consequences while cells are still in flight: a point whose job is running right now
# has not written its summary yet, so the scan cannot see it and would leave it out; and a
# point that finished sampling seconds ago is briefly summary-without-row, so the scan would
# resubmit work already in progress. Submitting this as a dependent job moves the scan to
# after the last cell lands, which is the only moment it is both complete and unambiguous.
#
# Chain it on everything still outstanding:
#   DEP=afterany:<id>:<id>... sbatch rerun_missing_final_pass.sh
#
# It asks for a GPU only because litleo is a GPU partition; the work is a directory listing
# and an sbatch, and it exits in seconds.
#SBATCH --job-name=r88final
#SBATCH --time=00:20:00
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
set -uo pipefail

source "$VSC_DATA_VO_USER/env.sh"
module swap cluster/litleo 2>/dev/null || true

cd "$VSC_DATA_VO_USER/campaigns/ugent"

echo "[final] scanning at $(date) — the matrix should be quiescent now"
echo "[final] plan:"
DRY=1 ./rerun_missing_n88.sh

echo "[final] submitting:"
./rerun_missing_n88.sh
rc=$?
if [ "$rc" -ne 0 ]; then
  echo "[final] rerun_missing_n88.sh exited $rc — check whether sbatch is reachable from a"
  echo "[final] compute node; if not, run it by hand from a login node." >&2
fi
exit "$rc"
