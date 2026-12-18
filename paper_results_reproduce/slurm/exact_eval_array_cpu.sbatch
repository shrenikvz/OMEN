#!/usr/bin/env bash
#SBATCH --job-name=omen-exact-eval
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=12:00:00
# ===========================================================================
# exact_eval_array_cpu.sbatch -- the enumerable benchmark (five variables) on
# CPU, one array task per (model, sample size).
#
#     sbatch --array=0-<T-1> exact_eval_array_cpu.sbatch \
#         <search|final> <num_datasets> <bcnp_run_dir|none>
#     bash exact_eval_array_cpu.sbatch <same arguments>     # prints T
#
# Tasks, for N = 20 and then N = 100: the six OMEN runs (omen_full, abl_pl,
# abl_oi, abl_k1, abl_marginal, abl_bcnp_like), the Monte Carlo floor, and
# BCNP when a run directory is given: T = 14 without BCNP, 16 with it.
# scripts/run_exact_array.sh submits the array and waits.  No timing of this
# benchmark is reported, so running on CPU changes no reported number.
#
# Output: $OMEN_WORK/results/exact/<stage>/<task>.json; a task whose file
# exists does nothing.
# Site options (partition, account) go on the sbatch command line.
# ===========================================================================
set -uo pipefail
# shellcheck disable=SC1090,SC1091
: "${OMEN_REPO:?source paper_results_reproduce/env.sh before submitting}"
. "$OMEN_REPO/paper_results_reproduce/env.sh"

STAGE="$1"
NUM_DATASETS="$2"
BCNP_RUN="$3"
OUT_DIR="$OMEN_WORK/results/exact/$STAGE"
META_TRAIN="$OMEN_WORK/results/meta_train/exact"

# One entry per task: "<output name>|<exact_benchmark arguments>"
TASKS=()
for n in 20 100; do
    for model in omen_full abl_pl abl_oi abl_k1 abl_marginal abl_bcnp_like; do
        TASKS+=("${model}_n$n|--method omen --ckpt $META_TRAIN/$model --n $n")
    done
    TASKS+=("floor_n$n|--method floor --n $n")
    if [ "$BCNP_RUN" != "none" ]; then
        TASKS+=("bcnp_n$n|--method bcnp --bcnp-run $BCNP_RUN --n $n")
    fi
done
if [ -z "${SLURM_ARRAY_TASK_ID:-}" ]; then
    echo "${#TASKS[@]}"
    exit 0
fi

TASK="${TASKS[$SLURM_ARRAY_TASK_ID]}"
NAME="${TASK%%|*}"
read -ra TASK_ARGS <<< "${TASK#*|}"
mkdir -p "$OUT_DIR"
cd "$OMEN_REPO" || exit 1
export JAX_PLATFORMS=cpu
lscpu | grep "Model name"
echo "task $SLURM_ARRAY_TASK_ID: $NAME"
if [ -f "$OUT_DIR/$NAME.json" ]; then
    echo "exists"
    exit 0
fi
"$OMEN_PY" -m omen.exact_benchmark "${TASK_ARGS[@]}" --num-datasets "$NUM_DATASETS" \
    --split "$STAGE" --out "$OUT_DIR/$NAME.json"
