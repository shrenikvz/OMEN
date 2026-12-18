#!/usr/bin/env bash
#SBATCH --job-name=omen-train
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --requeue
# ===========================================================================
# omen_train_long.sbatch -- meta-train one OMEN model.
#
#     sbatch <site options> omen_train_long.sbatch <corpus name> <run dir> \
#         <steps> <max minutes> [omen.train arguments]
#
# The corpus is $OMEN_SCRATCH/corpora/<corpus name>.  Checkpoints are written
# every 20 minutes, atomically, so a requeued job resumes from the last one.
# Site options (partition, GPU type) go on the sbatch command line.
# ===========================================================================
set -euo pipefail
# shellcheck disable=SC1090,SC1091
: "${OMEN_REPO:?source paper_results_reproduce/env.sh before submitting}"
. "$OMEN_REPO/paper_results_reproduce/env.sh"

CORPUS="$OMEN_SCRATCH/corpora/$1"
RUN_DIR="$2"
STEPS="$3"
MAX_MINUTES="$4"
shift 4

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd "$OMEN_REPO"
omen_cuda_env
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.92
export JAX_COMPILATION_CACHE_DIR="$OMEN_SCRATCH/jax_cache"
"$OMEN_PY" -m omen.train --corpus "$CORPUS" --out "$RUN_DIR" --steps "$STEPS" \
    --max-minutes "$MAX_MINUTES" "$@"
