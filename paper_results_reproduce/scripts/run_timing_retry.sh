#!/usr/bin/env bash
# ===========================================================================
# run_timing_retry.sh -- rerun timing replicates that failed because their
# node could not initialize CUDA, then rewrite the cost summary.
#
#     bash run_timing_retry.sh [nodes-to-exclude]
#
#     bash run_timing_retry.sh <node name>      # passed to sbatch --exclude
#
# A timing replicate is rerun when it has no result and its log contains
# "cuInit" (the CUDA driver failed to start on that node: an infrastructure
# failure, not a failure of the method).  Its old .exit and .log files move
# to $OMEN_WORK/results/bench/timing_superseded/.
#
# What it does:
#   1. writes $OMEN_WORK/benchmark/cell_lists/timing_p25_retry.txt
#   2. submits slurm/timing_array.sbatch over it and waits
#   3. cost_summary.py -> $OMEN_WORK/results/analysis/cost_summary.json
# ===========================================================================
set -uo pipefail
# shellcheck disable=SC1091
. "$(dirname "${BASH_SOURCE[0]}")/../env.sh"

# ---------------------------------------------------------------------------
# SITE SETTINGS: sbatch arguments of the rerun (same GPU type as the timing
# run).  Export OMEN_SBATCH_TIMING_RETRY to change them.
# ---------------------------------------------------------------------------
: "${OMEN_SBATCH_TIMING_RETRY:=-p mit_preemptable,mit_normal_gpu --gres=gpu:l40s:1 -t 06:00:00}"

EXCLUDE_NODES="${1:-}"
CAP=43200               # wall-time cap per replicate, seconds (12 h)
SLURM_DIR="$OMEN_REPO/paper_results_reproduce/slurm"
LIST="$OMEN_WORK/benchmark/cell_lists/timing_p25.txt"
RETRY_LIST="$OMEN_WORK/benchmark/cell_lists/timing_p25_retry.txt"
TIMING_DIR="$OMEN_WORK/results/bench/timing"
SUPERSEDED_DIR="$OMEN_WORK/results/bench/timing_superseded"
read -ra SBATCH_ARGS <<< "$OMEN_SBATCH_TIMING_RETRY"
[ -n "$EXCLUDE_NODES" ] && SBATCH_ARGS+=("--exclude=$EXCLUDE_NODES")

cd "$OMEN_WORK" || exit 1

# ---------------------------------------------------------------------------
# 1. Retry list
# ---------------------------------------------------------------------------
: > "$RETRY_LIST"
while read -r method stage condition n config rep; do
    cell="$method/$condition/n$n/cfg$config"
    if [ ! -f "$TIMING_DIR/$cell/rep$rep.json" ] \
            && grep -q "cuInit" "$TIMING_DIR/$cell/rep$rep.log" 2>/dev/null; then
        mkdir -p "$SUPERSEDED_DIR/$cell"
        mv "$TIMING_DIR/$cell/rep$rep.exit" "$TIMING_DIR/$cell/rep$rep.log" \
            "$SUPERSEDED_DIR/$cell/"
        echo "$method $stage $condition $n $config $rep" >> "$RETRY_LIST"
    fi
done < "$LIST"
NUM_TASKS="$(grep -c . "$RETRY_LIST")"
echo "retrying $NUM_TASKS timing replicates"
cat "$RETRY_LIST"

# ---------------------------------------------------------------------------
# 2. Submit and wait
# ---------------------------------------------------------------------------
if [ "$NUM_TASKS" -gt 0 ]; then
    JOB_ID="$(sbatch --parsable --array="0-$((NUM_TASKS - 1))" "${SBATCH_ARGS[@]}" \
        "$SLURM_DIR/timing_array.sbatch" "$RETRY_LIST" "$CAP")" || exit 1
    JOB_ID="${JOB_ID%%;*}"
    echo "submitted $JOB_ID"
    bash "$SLURM_DIR/wait_job.sh" "$JOB_ID"
fi

# ---------------------------------------------------------------------------
# 3. Summarize
# ---------------------------------------------------------------------------
"$OMEN_PY" "$OMEN_REPO/paper_results_reproduce/scripts/cost_summary.py" --list "$LIST" \
    --out "$OMEN_WORK/results/analysis/cost_summary.json"
