#!/usr/bin/env bash
# ===========================================================================
# run_timing.sh -- the timing run of the cost table.
#
#     bash run_timing.sh
#
# Times one dataset per method and data class: search replicate 100 (a
# tuning dataset, so the final split is not touched) of lin_er_p25 and
# nl_er_p25 at N = 1000, every method with its selected configuration
# (paper_results_reproduce/config/selected_configs_p25.json).  Each replicate
# runs alone on one GPU, with the 12 h cap of the benchmark and no persistent
# compilation cache, so the wall time includes compilation and has no
# contention.  A preempted task is requeued and starts from scratch.
#
# What it does:
#   1. writes $OMEN_WORK/benchmark/cell_lists/timing_p25.txt
#   2. submits slurm/timing_array.sbatch over it and waits
#   3. cost_summary.py -> $OMEN_WORK/results/analysis/cost_summary.json
#
# An earlier revision draft timed four search replicates (not in the paper) and
# reported the median wall time per method and data class:
#
#     OMEN_TIMING_REPS="100 101 102 103" bash run_timing.sh
#
# writes cell_lists/timing_p25_medians.txt instead (one line per replicate,
# condition and method, in that order) and step 3 runs cost_table_medians.py
# -> results/analysis/cost_medians.json and results/analysis/cost_medians.tex.
# ===========================================================================
set -uo pipefail
# shellcheck disable=SC1091
. "$(dirname "${BASH_SOURCE[0]}")/../env.sh"

# ---------------------------------------------------------------------------
# SITE SETTINGS: sbatch arguments of the timing tasks (the paper's cost table
# was measured on L40S GPUs).  Export OMEN_SBATCH_TIMING to change them.
# ---------------------------------------------------------------------------
: "${OMEN_SBATCH_TIMING:=-p mit_preemptable --gres=gpu:l40s:1 -t 14:00:00}"

CAP=43200               # wall-time cap per replicate, seconds (12 h)
: "${OMEN_TIMING_REPS:=100}"   # search replicates to time
SLURM_DIR="$OMEN_REPO/paper_results_reproduce/slurm"
SELECTED="$OMEN_REPO/paper_results_reproduce/config/selected_configs_p25.json"
if [[ "$OMEN_TIMING_REPS" == "100" ]]; then
    LIST="$OMEN_WORK/benchmark/cell_lists/timing_p25.txt"
else
    LIST="$OMEN_WORK/benchmark/cell_lists/timing_p25_medians.txt"
fi
read -ra SBATCH_ARGS <<< "$OMEN_SBATCH_TIMING"

cd "$OMEN_WORK" || exit 1
mkdir -p benchmark/cell_lists

# ---------------------------------------------------------------------------
# 1. Cell list: one line per (condition, method)
# ---------------------------------------------------------------------------
"$OMEN_PY" - "$LIST" "$SELECTED" "$OMEN_TIMING_REPS" <<'PYEOF'
import json
import sys

with open(sys.argv[2]) as fh:
    selected = json.load(fh)["selected"]
methods = ["svidag", "bayesdag", "dds", "bcd", "dibs", "bcnp", "avici", "omen"]
conditions = (("lin_er_p25", "lin_p25"), ("nl_er_p25", "nl_p25"))
reps = [int(r) for r in sys.argv[3].split()]
lines = [f"{method} search {condition} 1000 {selected[method][group]} {rep}"
         for rep in reps for condition, group in conditions for method in methods]
with open(sys.argv[1], "w") as fh:
    fh.write("\n".join(lines) + "\n")
PYEOF

# ---------------------------------------------------------------------------
# 2. Submit and wait
# ---------------------------------------------------------------------------
NUM_TASKS="$(grep -c . "$LIST")"
JOB_ID="$(sbatch --parsable --array="0-$((NUM_TASKS - 1))" "${SBATCH_ARGS[@]}" \
    "$SLURM_DIR/timing_array.sbatch" "$LIST" "$CAP")" || exit 1
JOB_ID="${JOB_ID%%;*}"
echo "submitted timing array $JOB_ID ($NUM_TASKS tasks)"
bash "$SLURM_DIR/wait_job.sh" "$JOB_ID"

# ---------------------------------------------------------------------------
# 3. Summarize
# ---------------------------------------------------------------------------
if [[ "$OMEN_TIMING_REPS" == "100" ]]; then
    "$OMEN_PY" "$OMEN_REPO/paper_results_reproduce/scripts/cost_summary.py" --list "$LIST" \
        --out "$OMEN_WORK/results/analysis/cost_summary.json"
else
    "$OMEN_PY" "$OMEN_REPO/paper_results_reproduce/scripts/cost_table_medians.py" \
        --work "$OMEN_WORK" --list "$LIST" \
        --json "$OMEN_WORK/results/analysis/cost_medians.json" \
        --tex "$OMEN_WORK/results/analysis/cost_medians.tex"
fi
