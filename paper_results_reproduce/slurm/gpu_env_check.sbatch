#!/usr/bin/env bash
#SBATCH --job-name=omen-env-check
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
# ===========================================================================
# gpu_env_check.sbatch -- check on a GPU node that both environments work:
# JAX sees the GPU, scripts/check_env.py passes, PyTorch sees the GPU and the
# BCNP code imports.
#
#     sbatch gpu_env_check.sbatch
#
# Site options (partition, GPU type) go on the sbatch command line.
# ===========================================================================
set -euo pipefail
# shellcheck disable=SC1090,SC1091
: "${OMEN_REPO:?source paper_results_reproduce/env.sh before submitting}"
. "$OMEN_REPO/paper_results_reproduce/env.sh"

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
cd "$OMEN_REPO"
"$OMEN_PY" -c "import jax; print('jax', jax.__version__, jax.devices())"
"$OMEN_PY" scripts/check_env.py || echo "check_env.py returned non-zero"
"$BCNP_PYTHON" -c "import torch
print('torch', torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
cd "$BCNP_REPO"
WANDB_MODE=disabled "$BCNP_PYTHON" -c "
import ml2_meta_causal_discovery.models.causaltransformernp
import ml2_meta_causal_discovery.datasets.functions_generator
print('bcnp imports ok')"
