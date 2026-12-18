#!/usr/bin/env bash
#SBATCH --job-name=omen-fair-array
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --requeue
# ===========================================================================
# fair_array.sbatch -- run benchmark cells, one line of a packed cell list
# per array task.
#
#     sbatch --array=0-<K-1> <site options> fair_array.sbatch \
#         <cell_list> <cpu|gpu> <cap_seconds>
#
# A line of the cell list holds one or more cells separated by ";":
#     <method slug> <stage> <condition> <n or -> <config index> <replicates>
# with the replicates separated by commas and "-" for the sample size of
# Sachs.  All replicates of all cells of the line run concurrently on the
# allocation, each under the same wall-time cap <cap_seconds>.
#
# Output per replicate, in
# $OMEN_WORK/results/bench/<stage>/<slug>/<condition>/n<n>/cfg<k>/:
#     rep<r>.json (the result), rep<r>.log, rep<r>.exit
# A replicate whose rep<r>.json exists is skipped, so a requeued task
# continues where it stopped.
#
# Site options (partition, GPU type, time limit) go on the sbatch command
# line; the drivers in scripts/ pass their OMEN_SBATCH_* settings.
# ===========================================================================
set -uo pipefail
# shellcheck disable=SC1090,SC1091
: "${OMEN_REPO:?source paper_results_reproduce/env.sh before submitting}"
. "$OMEN_REPO/paper_results_reproduce/env.sh"

LIST="$1"
DEVICE="$2"
CAP="$3"
LINE="$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$LIST")"
echo "task $SLURM_ARRAY_TASK_ID: $LINE"
export JAX_COMPILATION_CACHE_DIR="$OMEN_SCRATCH/jax_cache"
if [ "$DEVICE" = "cpu" ]; then
    export JAX_PLATFORMS=cpu
else
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
    omen_cuda_env
    export XLA_PYTHON_CLIENT_PREALLOCATE=false
fi
cd "$OMEN_REPO/paper_results_reproduce" || exit 1

# Threads per replicate: the CPUs of the task divided by the number of
# replicates of the line
IFS=';' read -ra CELLS <<< "$LINE"
NUM_PROCS=0
for cell in "${CELLS[@]}"; do
    read -r method stage condition n config reps <<< "$cell"
    NUM_PROCS=$((NUM_PROCS + $(echo "$reps" | tr ',' '\n' | wc -l)))
done
THREADS=$((SLURM_CPUS_PER_TASK / NUM_PROCS))
[ "$THREADS" -lt 1 ] && THREADS=1

for cell in "${CELLS[@]}"; do
    read -r method stage condition n config reps <<< "$cell"
    N_ARGS=()
    [ "$n" != "-" ] && N_ARGS=(--n "$n")
    OUT_DIR="$OMEN_WORK/results/bench/$stage/$method/$condition/n${n/-/split}/cfg$config"
    mkdir -p "$OUT_DIR"
    for rep in ${reps//,/ }; do
        (
            export OMP_NUM_THREADS="$THREADS"
            [ -f "$OUT_DIR/rep$rep.json" ] && exit 0
            timeout --signal=TERM "$CAP" "$OMEN_PY" -u -m fair.run_cell \
                --method "$method" --stage "$stage" --condition "$condition" \
                ${N_ARGS[@]+"${N_ARGS[@]}"} --reps "$rep" --config-index "$config" \
                > "$OUT_DIR/rep$rep.log" 2>&1
            echo $? > "$OUT_DIR/rep$rep.exit"
        ) &
    done
done
wait
echo "task done"
exit 0
