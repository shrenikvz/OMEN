#!/usr/bin/env bash
#SBATCH --job-name=omen-timing
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --requeue
# ===========================================================================
# timing_array.sbatch -- timing replicates of the cost table: one replicate
# of one method alone on one GPU, so the recorded wall time has no contention
# from other replicates.
#
#     sbatch --array=0-<K-1> <site options> timing_array.sbatch \
#         <cell_list> <cap_seconds>
#
# Line of the cell list:
#     <method slug> <stage> <condition> <n> <config index> <replicate>
#
# Output: $OMEN_WORK/results/bench/timing/<slug>/<condition>/n<n>/cfg<k>/
# rep<r>.{json,log,exit}.  The persistent compilation cache is off, so the
# time includes compilation.
# Site options (partition, GPU type, time limit) go on the sbatch command
# line; scripts/run_timing.sh passes $OMEN_SBATCH_TIMING.
# ===========================================================================
set -uo pipefail
# shellcheck disable=SC1090,SC1091
: "${OMEN_REPO:?source paper_results_reproduce/env.sh before submitting}"
. "$OMEN_REPO/paper_results_reproduce/env.sh"

LIST="$1"
CAP="$2"
LINE="$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$LIST")"
read -r METHOD STAGE CONDITION N CONFIG REP <<< "$LINE"
echo "task $SLURM_ARRAY_TASK_ID: $LINE"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
unset JAX_COMPILATION_CACHE_DIR
omen_cuda_env
export XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
cd "$OMEN_REPO/paper_results_reproduce" || exit 1

OUT_DIR="$OMEN_WORK/results/bench/timing/$METHOD/$CONDITION/n$N/cfg$CONFIG"
mkdir -p "$OUT_DIR"
[ -f "$OUT_DIR/rep$REP.json" ] && exit 0
timeout --signal=TERM "$CAP" "$OMEN_PY" -u -m fair.run_cell --method "$METHOD" \
    --stage "$STAGE" --condition "$CONDITION" --n "$N" --reps "$REP" \
    --config-index "$CONFIG" --out "$OUT_DIR" > "$OUT_DIR/rep$REP.log" 2>&1
echo $? > "$OUT_DIR/rep$REP.exit"
