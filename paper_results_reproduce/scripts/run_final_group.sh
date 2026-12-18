#!/usr/bin/env bash
# ===========================================================================
# run_final_group.sh -- one final-stage run for a group of packed cell lists.
#
#     bash run_final_group.sh <tag> <packed_prefix>
#
#     bash run_final_group.sh p25 benchmark/cell_lists/packed_final_p25
#     bash run_final_group.sh abl_p25 benchmark/cell_lists/packed_final_abl_p25
#
# <packed_prefix>_{heavy,light,cpu,amortized}.txt are the lists written by
# pack_cells.py (or make_cell_lists.py ablation); a missing list is skipped.
# Run it from a shell that stays alive for the whole run (it waits for the
# jobs), for example inside a Slurm job on a CPU node.
#
# What it does:
#   1. submits the heavy, light, amortized (GPU) and cpu arrays concurrently
#      and waits for them (run_array_pool.sh)
#   2. reruns once, with the same 12 h cap per replicate, the replicates that
#      were lost to infrastructure (status "missing": Slurm time limit,
#      preemption without requeue, node loss)
#   3. reruns once, with more memory, the replicates that were killed by the
#      memory limit of their allocation (oom_cells.py)
#   4. aggregates every index file of the tag into
#      $OMEN_WORK/results/analysis/final_<tag>_summary.json
#
# Hardware: every cell of a method runs on one GPU type, and a rerun keeps
# the cell's hardware.  In the paper's runs BCD Nets (heavy) ran on H100
# GPUs, SVI-DAG, DiBS (light) and the amortized methods on L40S GPUs, and
# BayesDAG and DDS on CPU nodes.
# ===========================================================================
set -uo pipefail
# shellcheck disable=SC1091
. "$(dirname "${BASH_SOURCE[0]}")/../env.sh"

# ---------------------------------------------------------------------------
# SITE SETTINGS: sbatch arguments (partition, GPU type, time limit) of each
# hardware class.  The defaults are those of the cluster the paper's runs
# used; on another cluster export these variables (or set them in
# paper_results_reproduce/local.env) before running.
# ---------------------------------------------------------------------------
: "${OMEN_SBATCH_H100:=-p mit_preemptable --gres=gpu:h100:1 -t 14:00:00}"       # heavy cells
: "${OMEN_SBATCH_L40S:=-p mit_normal_gpu,mit_preemptable --gres=gpu:l40s:1 -t 06:00:00}"
: "${OMEN_SBATCH_L40S_LONG:=-p mit_preemptable --gres=gpu:l40s:1 -t 14:00:00}"  # L40S reruns
: "${OMEN_SBATCH_CPU:=-p mit_normal -c 8 -t 12:00:00}"                          # cpu cells

if [ $# -ne 2 ]; then
    echo "error: usage: run_final_group.sh <tag> <packed_prefix>" >&2
    exit 1
fi
TAG="$1"
PREFIX="$2"
CAP=43200               # wall-time cap per replicate, seconds (12 h)

SCRIPTS="$OMEN_REPO/paper_results_reproduce/scripts"
RUN_ARRAY="$SCRIPTS/run_array_pool.sh"
INDEX_DIR="$OMEN_WORK/results/bench/index"
read -ra H100 <<< "$OMEN_SBATCH_H100"
read -ra L40S <<< "$OMEN_SBATCH_L40S"
read -ra L40S_LONG <<< "$OMEN_SBATCH_L40S_LONG"
read -ra CPU_ARGS <<< "$OMEN_SBATCH_CPU"

cd "$OMEN_WORK" || exit 1
mkdir -p "$INDEX_DIR"

# Prints the existing index files of this tag among the given classes.
index_files() {
    local _class
    for _class in "$@"; do
        if [ -f "$INDEX_DIR/final_${TAG}_$_class.json" ]; then
            echo "$INDEX_DIR/final_${TAG}_$_class.json"
        fi
    done
}

# ---------------------------------------------------------------------------
# 1. First run: all classes concurrently
# ---------------------------------------------------------------------------
PIDS=()
if [ -s "${PREFIX}_heavy.txt" ]; then
    bash "$RUN_ARRAY" "${PREFIX}_heavy.txt" gpu "$CAP" \
        "$INDEX_DIR/final_${TAG}_heavy.json" "${H100[@]}" &
    PIDS+=($!)
fi
if [ -s "${PREFIX}_light.txt" ]; then
    bash "$RUN_ARRAY" "${PREFIX}_light.txt" gpu "$CAP" \
        "$INDEX_DIR/final_${TAG}_light.json" "${L40S[@]}" &
    PIDS+=($!)
fi
if [ -s "${PREFIX}_cpu.txt" ]; then
    CHUNK=100 bash "$RUN_ARRAY" "${PREFIX}_cpu.txt" cpu "$CAP" \
        "$INDEX_DIR/final_${TAG}_cpu.json" "${CPU_ARGS[@]}" --mem 64G &
    PIDS+=($!)
fi
if [ -s "${PREFIX}_amortized.txt" ]; then
    bash "$RUN_ARRAY" "${PREFIX}_amortized.txt" gpu "$CAP" \
        "$INDEX_DIR/final_${TAG}_amortized.json" "${L40S[@]}" &
    PIDS+=($!)
fi
STATUS=0
for pid in ${PIDS[@]+"${PIDS[@]}"}; do
    wait "$pid" || STATUS=$?
done

# ---------------------------------------------------------------------------
# 2. Lost replicates: one rerun, same cap and hardware (L40S cells get the
#    longer time limit)
# ---------------------------------------------------------------------------
# shellcheck disable=SC2046  # index_files prints one path per line
{
    "$OMEN_PY" "$SCRIPTS/missing_cells.py" $(index_files heavy) > "${PREFIX}_retry_heavy.txt"
    "$OMEN_PY" "$SCRIPTS/missing_cells.py" $(index_files light amortized) \
        > "${PREFIX}_retry.txt"
    "$OMEN_PY" "$SCRIPTS/missing_cells.py" $(index_files cpu) > "${PREFIX}_retry_cpu.txt"
}
if [ -s "${PREFIX}_retry_heavy.txt" ]; then
    bash "$RUN_ARRAY" "${PREFIX}_retry_heavy.txt" gpu "$CAP" \
        "$INDEX_DIR/final_${TAG}_retry_heavy.json" "${H100[@]}" || STATUS=$?
fi
if [ -s "${PREFIX}_retry.txt" ]; then
    bash "$RUN_ARRAY" "${PREFIX}_retry.txt" gpu "$CAP" \
        "$INDEX_DIR/final_${TAG}_retry.json" "${L40S_LONG[@]}" || STATUS=$?
fi
if [ -s "${PREFIX}_retry_cpu.txt" ]; then
    bash "$RUN_ARRAY" "${PREFIX}_retry_cpu.txt" cpu "$CAP" \
        "$INDEX_DIR/final_${TAG}_retry_cpu.json" "${CPU_ARGS[@]}" --mem 64G || STATUS=$?
fi

# ---------------------------------------------------------------------------
# 3. Memory-limit kills: one rerun with more memory, same cap and hardware
# ---------------------------------------------------------------------------
# shellcheck disable=SC2046
{
    "$OMEN_PY" "$SCRIPTS/oom_cells.py" $(index_files heavy retry_heavy) \
        > "${PREFIX}_oom_heavy.txt"
    "$OMEN_PY" "$SCRIPTS/oom_cells.py" $(index_files light amortized retry) \
        > "${PREFIX}_oom.txt"
    "$OMEN_PY" "$SCRIPTS/oom_cells.py" $(index_files cpu retry_cpu) > "${PREFIX}_oom_cpu.txt"
}
if [ -s "${PREFIX}_oom_heavy.txt" ]; then
    bash "$RUN_ARRAY" "${PREFIX}_oom_heavy.txt" gpu "$CAP" \
        "$INDEX_DIR/final_${TAG}_oom_heavy.json" "${H100[@]}" --mem=192G || STATUS=$?
fi
if [ -s "${PREFIX}_oom.txt" ]; then
    bash "$RUN_ARRAY" "${PREFIX}_oom.txt" gpu "$CAP" \
        "$INDEX_DIR/final_${TAG}_oom.json" "${L40S_LONG[@]}" --mem=192G || STATUS=$?
fi
if [ -s "${PREFIX}_oom_cpu.txt" ]; then
    bash "$RUN_ARRAY" "${PREFIX}_oom_cpu.txt" cpu "$CAP" \
        "$INDEX_DIR/final_${TAG}_oom_cpu.json" "${CPU_ARGS[@]}" --mem 160G || STATUS=$?
fi

# ---------------------------------------------------------------------------
# 4. Aggregate
# ---------------------------------------------------------------------------
"$OMEN_PY" "$SCRIPTS/aggregate.py" --stage final \
    --index "results/bench/index/final_${TAG}_*.json" \
    --out "results/analysis/final_${TAG}_summary.json" || STATUS=$?
exit "$STATUS"
