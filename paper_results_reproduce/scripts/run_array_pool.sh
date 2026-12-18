#!/usr/bin/env bash
# ===========================================================================
# run_array_pool.sh -- run a packed cell list as Slurm arrays, wait, index.
#
#     [CHUNK=n] bash run_array_pool.sh <cell_list> <cpu|gpu> <cap_seconds> \
#         <index_out> <sbatch args...>
#
#     bash run_array_pool.sh benchmark/cell_lists/packed_final_p25_light.txt gpu 43200 \
#         results/bench/index/final_p25_light.json -p <partition> --gres=gpu:1 -t 06:00:00
#
# What it does:
#   1. submits slurm/fair_array.sbatch in chunks of at most CHUNK tasks
#      (default 20).  Chunks do not wait for each other.  A submission that
#      the scheduler rejects because of a per-user submit limit or a
#      transient controller error is retried every 5 minutes, for at most
#      2 days.
#   2. waits for every array with slurm/wait_job.sh (not sbatch --wait, which
#      returns when a job is requeued)
#   3. writes the index of the cell list with index_cells.py
#
# Exit status: 0 unless a submission was given up (1) or a task ended FAILED,
# NODE_FAIL, TIMEOUT, OUT_OF_MEMORY or CANCELLED (2).
# ===========================================================================
set -uo pipefail
# shellcheck disable=SC1091
. "$(dirname "${BASH_SOURCE[0]}")/../env.sh"

if [ $# -lt 4 ]; then
    echo "error: usage: run_array_pool.sh <cell_list> <cpu|gpu> <cap_seconds> <index_out>" \
         "<sbatch args...>" >&2
    exit 1
fi
LIST="$1"
DEVICE="$2"
CAP="$3"
INDEX_OUT="$4"
shift 4

# Defaults
CHUNK="${CHUNK:-20}"
RETRY_SECONDS=300
MAX_TRIES=576           # 576 x 5 min = 2 days

SLURM_DIR="$OMEN_REPO/paper_results_reproduce/slurm"
NUM_TASKS="$(grep -c . "$LIST")"
ERR_FILE="$(mktemp "${TMPDIR:-/tmp}/omen_sbatch_err.XXXXXX")"
STATUS=0
JOB_IDS=()

# ---------------------------------------------------------------------------
# 1. Submit
# ---------------------------------------------------------------------------
for ((start = 0; start < NUM_TASKS; start += CHUNK)); do
    end=$((start + CHUNK - 1))
    [ "$end" -ge "$NUM_TASKS" ] && end=$((NUM_TASKS - 1))
    tries=0
    until job_id="$(sbatch --parsable --array="$start-$end" "$@" \
            "$SLURM_DIR/fair_array.sbatch" "$LIST" "$DEVICE" "$CAP" 2> "$ERR_FILE")"; do
        err="$(head -c 300 "$ERR_FILE")"
        tries=$((tries + 1))
        echo "$(date '+%F %T') submission of tasks $start-$end rejected: $err"
        # Only submit limits and transient controller errors are retried.
        if ! printf '%s' "$err" \
                | grep -qiE "MaxSubmit|AssocMaxSubmit|temporarily|timed out|try again" \
                || [ "$tries" -ge "$MAX_TRIES" ]; then
            echo "error: giving up on tasks $start-$end" >&2
            STATUS=1
            job_id=""
            break
        fi
        sleep "$RETRY_SECONDS"
    done
    [ -z "$job_id" ] && continue
    job_id="${job_id%%;*}"
    JOB_IDS+=("$job_id")
    echo "$(date '+%F %T') submitted array $job_id for tasks $start-$end of $LIST"
done
rm -f "$ERR_FILE"

# ---------------------------------------------------------------------------
# 2. Wait
# ---------------------------------------------------------------------------
for job_id in ${JOB_IDS[@]+"${JOB_IDS[@]}"}; do
    bash "$SLURM_DIR/wait_job.sh" "$job_id"
    bad="$(sacct -j "$job_id" -X -n -o State 2>/dev/null \
        | grep -cE "FAILED|NODE_FAIL|TIMEOUT|OUT_OF_ME|CANCELLED")"
    if [ "$bad" -gt 0 ]; then
        echo "$bad tasks of $job_id ended abnormally"
        STATUS=2
    fi
done

# ---------------------------------------------------------------------------
# 3. Index
# ---------------------------------------------------------------------------
"$OMEN_PY" -I "$OMEN_REPO/paper_results_reproduce/scripts/index_cells.py" \
    "$LIST" "$INDEX_OUT" --sbatch-exit "$STATUS"
exit "$STATUS"
