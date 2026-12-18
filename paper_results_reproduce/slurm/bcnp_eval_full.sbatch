#!/usr/bin/env bash
#SBATCH --job-name=omen-bcnp-eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
# ===========================================================================
# bcnp_eval_full.sbatch -- evaluate the BCNP reproduction model as in the
# BCNP paper: 25 test datasets, 500 posterior samples each, BCNP's metrics,
# latest checkpoint (model_1.pt after 2 epochs).
#
#     sbatch bcnp_eval_full.sbatch [eval_bcnp.py arguments]
#
# Site options (partition, GPU type) go on the sbatch command line.
# ===========================================================================
set -euo pipefail
# shellcheck disable=SC1090,SC1091
: "${OMEN_REPO:?source paper_results_reproduce/env.sh before submitting}"
. "$OMEN_REPO/paper_results_reproduce/env.sh"

# Only the BCNP checkout: paths of the JAX side must not reach the PyTorch
# interpreter.
export PYTHONPATH="$BCNP_REPO"
cd "$OMEN_REPO/paper_results_reproduce/bcnp"
"$BCNP_PYTHON" eval_bcnp.py test --num-samples 500 "$@"
