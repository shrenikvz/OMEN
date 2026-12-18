#!/usr/bin/env bash
# ===========================================================================
# run_search_group.sh -- one search-stage run, then the configuration
# selection.
#
#     bash run_search_group.sh <tag> <packed_prefix> <selected_out>
#
#     bash run_search_group.sh p25 benchmark/cell_lists/packed_search_p25 \
#         benchmark/selected_configs.json
#
# <packed_prefix>_{heavy,light,cpu,amortized,alone}.txt are packed search
# lists: heavy, light, cpu and amortized as written by pack_cells.py, alone =
# an optional hand-made list with one replicate per line (each runs alone on
# a GPU).  A missing list is skipped.  Run it from a shell that stays alive
# for the whole run.
#
# What it does:
#   1. submits the arrays concurrently and waits (run_array_pool.sh)
#   2. reruns once the replicates lost to infrastructure, same 12 h cap
#   3. reruns once the memory-limit kills with more memory
#   4. select_configs.py -> <selected_out>.  Nothing reads the selection
#      until the final cell lists are made from it.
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

if [ $# -ne 3 ]; then
    echo "error: usage: run_search_group.sh <tag> <packed_prefix> <selected_out>" >&2
    exit 1
fi
TAG="$1"
PREFIX="$2"
SELECTED_OUT="$3"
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
        if [ -f "$INDEX_DIR/search_${TAG}_$_class.json" ]; then
            echo "$INDEX_DIR/search_${TAG}_$_class.json"
        fi
    done
}

# ---------------------------------------------------------------------------
# 1. First run: all classes concurrently
# ---------------------------------------------------------------------------
PIDS=()
if [ -s "${PREFIX}_heavy.txt" ]; then
    bash "$RUN_ARRAY" "${PREFIX}_heavy.txt" gpu "$CAP" \
        "$INDEX_DIR/search_${TAG}_heavy.json" "${H100[@]}" &
    PIDS+=($!)
fi
if [ -s "${PREFIX}_light.txt" ]; then
    bash "$RUN_ARRAY" "${PREFIX}_light.txt" gpu "$CAP" \
        "$INDEX_DIR/search_${TAG}_light.json" "${L40S[@]}" &
    PIDS+=($!)
fi
if [ -s "${PREFIX}_cpu.txt" ]; then
    CHUNK=100 bash "$RUN_ARRAY" "${PREFIX}_cpu.txt" cpu "$CAP" \
        "$INDEX_DIR/search_${TAG}_cpu.json" "${CPU_ARGS[@]}" --mem 64G &
    PIDS+=($!)
fi
if [ -s "${PREFIX}_amortized.txt" ]; then
    bash "$RUN_ARRAY" "${PREFIX}_amortized.txt" gpu "$CAP" \
        "$INDEX_DIR/search_${TAG}_amortized.json" "${L40S[@]}" &
    PIDS+=($!)
fi
if [ -s "${PREFIX}_alone.txt" ]; then
    bash "$RUN_ARRAY" "${PREFIX}_alone.txt" gpu "$CAP" \
        "$INDEX_DIR/search_${TAG}_alone.json" "${L40S[@]}" &
    PIDS+=($!)
fi
STATUS=0
for pid in ${PIDS[@]+"${PIDS[@]}"}; do
    wait "$pid" || STATUS=$?
done

# ---------------------------------------------------------------------------
# 2. Lost replicates: one rerun, same cap and hardware
# ---------------------------------------------------------------------------
# shellcheck disable=SC2046  # index_files prints one path per line
{
    "$OMEN_PY" "$SCRIPTS/missing_cells.py" $(index_files heavy) > "${PREFIX}_retry_heavy.txt"
    "$OMEN_PY" "$SCRIPTS/missing_cells.py" $(index_files light amortized alone) \
        > "${PREFIX}_retry.txt"
    "$OMEN_PY" "$SCRIPTS/missing_cells.py" $(index_files cpu) > "${PREFIX}_retry_cpu.txt"
}
if [ -s "${PREFIX}_retry_heavy.txt" ]; then
    bash "$RUN_ARRAY" "${PREFIX}_retry_heavy.txt" gpu "$CAP" \
        "$INDEX_DIR/search_${TAG}_retry_heavy.json" "${H100[@]}" || STATUS=$?
fi
if [ -s "${PREFIX}_retry.txt" ]; then
    bash "$RUN_ARRAY" "${PREFIX}_retry.txt" gpu "$CAP" \
        "$INDEX_DIR/search_${TAG}_retry.json" "${L40S_LONG[@]}" || STATUS=$?
fi
if [ -s "${PREFIX}_retry_cpu.txt" ]; then
    bash "$RUN_ARRAY" "${PREFIX}_retry_cpu.txt" cpu "$CAP" \
        "$INDEX_DIR/search_${TAG}_retry_cpu.json" "${CPU_ARGS[@]}" --mem 64G || STATUS=$?
fi

# ---------------------------------------------------------------------------
# 3. Memory-limit kills: one rerun
# ---------------------------------------------------------------------------
# shellcheck disable=SC2046
{
    "$OMEN_PY" "$SCRIPTS/oom_cells.py" $(index_files heavy retry_heavy) \
        > "${PREFIX}_oom_heavy.txt"
    "$OMEN_PY" "$SCRIPTS/oom_cells.py" $(index_files light amortized alone retry) \
        > "${PREFIX}_oom.txt"
    "$OMEN_PY" "$SCRIPTS/oom_cells.py" $(index_files cpu retry_cpu) > "${PREFIX}_oom_cpu.txt"
}
if [ -s "${PREFIX}_oom_heavy.txt" ]; then
    bash "$RUN_ARRAY" "${PREFIX}_oom_heavy.txt" gpu "$CAP" \
        "$INDEX_DIR/search_${TAG}_oom_heavy.json" "${H100[@]}" --mem=192G || STATUS=$?
fi
if [ -s "${PREFIX}_oom.txt" ]; then
    bash "$RUN_ARRAY" "${PREFIX}_oom.txt" gpu "$CAP" \
        "$INDEX_DIR/search_${TAG}_oom.json" "${L40S_LONG[@]}" --mem=192G || STATUS=$?
fi
if [ -s "${PREFIX}_oom_cpu.txt" ]; then
    bash "$RUN_ARRAY" "${PREFIX}_oom_cpu.txt" cpu "$CAP" \
        "$INDEX_DIR/search_${TAG}_oom_cpu.json" "${CPU_ARGS[@]}" --mem 160G || STATUS=$?
fi

# ---------------------------------------------------------------------------
# 4. Select
# ---------------------------------------------------------------------------
"$OMEN_PY" -I "$SCRIPTS/select_configs.py" --out "$SELECTED_OUT" || STATUS=$?
exit "$STATUS"
