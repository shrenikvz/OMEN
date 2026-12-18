#!/usr/bin/env bash
#SBATCH --job-name=omen-bcnp-train
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --no-requeue
# ===========================================================================
# bcnp_train_full.sbatch -- train one BCNP model.
#
#     sbatch bcnp_train_full.sbatch --run-name <name> [train_bcnp.py arguments]
#
# With no further arguments this is the training of the BCNP reproduction:
# 2 epochs of 15,625 steps (500,000 datasets / batch 32) = 31,250 steps,
# about 1.05 s per step on an L40S GPU (9.1 h, plus 5 min of validation
# metrics at the end).  The BCNP trainer cannot resume: a preempted job loses
# the current epoch (model_0.pt is written after the first), hence
# --no-requeue.
#
# Site options (partition, GPU type) go on the sbatch command line;
# bcnp_train_all.sh passes $OMEN_SBATCH_BCNP.
# ===========================================================================
set -euo pipefail
# shellcheck disable=SC1090,SC1091
: "${OMEN_REPO:?source paper_results_reproduce/env.sh before submitting}"
. "$OMEN_REPO/paper_results_reproduce/env.sh"

nvidia-smi --query-gpu=name,memory.total --format=csv
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Only the BCNP checkout: paths of the JAX side must not reach the PyTorch
# interpreter.
export PYTHONPATH="$BCNP_REPO"
cd "$OMEN_REPO/paper_results_reproduce/bcnp"
"$BCNP_PYTHON" train_bcnp.py --num-workers 12 "$@"
