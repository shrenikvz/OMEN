#!/usr/bin/env bash
# ===========================================================================
# run_exact_array.sh -- the enumerable benchmark (five variables) as a CPU
# array, then its summary.
#
#     bash run_exact_array.sh <search|final> <num_datasets> <bcnp_run_dir|none>
#
#     bash run_exact_array.sh final 50 \
#         "$OMEN_WORK/results/meta_train/bcnp/bcnp_exact_p5_nps200"
#
# One array task evaluates one model at one sample size (N = 20 or 100): the
# six OMEN runs under $OMEN_WORK/results/meta_train/exact/, the Monte Carlo
# floor, and BCNP when a run directory is given.  That is 14 tasks, or 16
# with BCNP; the task list lives in slurm/exact_eval_array_cpu.sbatch.
#
# What it does:
#   1. asks slurm/exact_eval_array_cpu.sbatch for its number of tasks
#   2. submits the array and waits with slurm/wait_job.sh (sbatch --wait can
#      return before all array tasks have finished)
#   3. exact_summarize.py -> $OMEN_WORK/results/exact/<stage>/summary.json
#
# Exit status: 0 when no task ended abnormally (else 2) and the summary was
# written (else 1).
# ===========================================================================
set -uo pipefail
# shellcheck disable=SC1091
. "$(dirname "${BASH_SOURCE[0]}")/../env.sh"

# ---------------------------------------------------------------------------
# SITE SETTINGS: sbatch arguments of the CPU tasks.  Export OMEN_SBATCH_EXACT
# to change them.
# ---------------------------------------------------------------------------
: "${OMEN_SBATCH_EXACT:=-p mit_normal}"

if [ $# -ne 3 ]; then
    echo "error: usage: run_exact_array.sh <search|final> <num_datasets>" \
         "<bcnp_run_dir|none>" >&2
    exit 1
fi
STAGE="$1"
NUM_DATASETS="$2"
BCNP_RUN="$3"

SLURM_DIR="$OMEN_REPO/paper_results_reproduce/slurm"
EXACT_DIR="$OMEN_WORK/results/exact/$STAGE"
read -ra SBATCH_ARGS <<< "$OMEN_SBATCH_EXACT"

# Run outside Slurm, the job script only prints its number of tasks.
NUM_TASKS="$(bash "$SLURM_DIR/exact_eval_array_cpu.sbatch" "$STAGE" "$NUM_DATASETS" "$BCNP_RUN")"
JOB_ID="$(sbatch --parsable --array="0-$((NUM_TASKS - 1))" "${SBATCH_ARGS[@]}" \
    "$SLURM_DIR/exact_eval_array_cpu.sbatch" "$STAGE" "$NUM_DATASETS" "$BCNP_RUN")" || exit 1
JOB_ID="${JOB_ID%%;*}"
echo "submitted exact array $JOB_ID ($NUM_TASKS tasks)"
bash "$SLURM_DIR/wait_job.sh" "$JOB_ID"

STATUS=0
bad="$(sacct -j "$JOB_ID" -X -n -o State 2>/dev/null \
    | grep -cE "FAILED|NODE_FAIL|TIMEOUT|OUT_OF_ME|CANCELLED")"
if [ "$bad" -gt 0 ]; then
    echo "$bad tasks ended abnormally"
    STATUS=2
fi
"$OMEN_PY" "$OMEN_REPO/paper_results_reproduce/scripts/exact_summarize.py" \
    --dir "$EXACT_DIR" --out "$EXACT_DIR/summary.json" || STATUS=1
exit "$STATUS"
