#!/usr/bin/env bash
#SBATCH --job-name=omen-fair-cell
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
# ===========================================================================
# fair_cell.sbatch -- run replicates of one benchmark cell on one GPU.
#
#     sbatch fair_cell.sbatch <method> <stage> <condition> <n or -> <reps> \
#         <config index> [fair.run_cell arguments]
#
#     sbatch fair_cell.sbatch dds search lin_er_p25 100 100 0
#     sbatch fair_cell.sbatch bcd final sachs - 0,1,2 0      # "-": no n
#
# Results go where fair.run_cell puts them (the cell's directory under
# $OMEN_WORK/results/bench/<stage>/) unless --out is passed.
# Site options (partition, GPU type) go on the sbatch command line.
# ===========================================================================
set -uo pipefail
# shellcheck disable=SC1090,SC1091
: "${OMEN_REPO:?source paper_results_reproduce/env.sh before submitting}"
. "$OMEN_REPO/paper_results_reproduce/env.sh"

METHOD="$1"
STAGE="$2"
CONDITION="$3"
N="$4"
REPS="$5"
CONFIG="$6"
shift 6

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
omen_cuda_env
# Without preallocation the reported peak GPU memory is the allocator's real
# peak, and BCNP's PyTorch child process can still get memory.
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR="$OMEN_SCRATCH/jax_cache"
cd "$OMEN_REPO/paper_results_reproduce" || exit 1

TIME_CMD=()
[ -x /usr/bin/time ] && TIME_CMD=(/usr/bin/time -v)
N_ARGS=()
[ "$N" != "-" ] && N_ARGS=(--n "$N")
${TIME_CMD[@]+"${TIME_CMD[@]}"} "$OMEN_PY" -u -m fair.run_cell --method "$METHOD" \
    --stage "$STAGE" --condition "$CONDITION" ${N_ARGS[@]+"${N_ARGS[@]}"} \
    --reps "$REPS" --config-index "$CONFIG" "$@"
