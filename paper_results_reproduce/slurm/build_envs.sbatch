#!/usr/bin/env bash
#SBATCH --job-name=omen-build-envs
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
# ===========================================================================
# build_envs.sbatch -- build the two Python environments of the paper under
# $OMEN_WORK/envs.
#
#     sbatch build_envs.sbatch [jax|bcnp|all]      # default: all
#     bash build_envs.sbatch jax                   # or without Slurm
#
#   omen-jax   JAX: OMEN, SVI-DAG and the other baselines (Python 3.11)
#   bcnp-torch   BCNP (Python 3.9, PyTorch 2.4.0)
#
# Needs conda on PATH (on a cluster with environment modules, set
# OMEN_CONDA_MODULE to the module that provides it) and internet access.
# The exact package sets of the paper's environments are in
# paper_results_reproduce/envs/*.freeze.txt; each build writes its own
# freeze file next to the environment.
#
# Site options (partition, account) go on the sbatch command line.
# ===========================================================================
set -euo pipefail
# shellcheck disable=SC1090,SC1091
: "${OMEN_REPO:?source paper_results_reproduce/env.sh before submitting}"
. "$OMEN_REPO/paper_results_reproduce/env.sh"

WHAT="${1:-all}"
ENVS="$OMEN_WORK/envs"
JAX_PY="$ENVS/omen-jax/bin/python"
BCNP_PY="$ENVS/bcnp-torch/bin/python"

if [ -n "${OMEN_CONDA_MODULE:-}" ]; then
    module load "$OMEN_CONDA_MODULE" > /dev/null 2>&1 || true
fi
mkdir -p "$ENVS"
export PIP_NO_CACHE_DIR=1 CONDA_PKGS_DIRS="$ENVS/.conda_pkgs_$WHAT"
echo "start $(date -Is) what=$WHAT"
curl -sS -o /dev/null -w "internet check %{http_code}\n" https://pypi.org/simple/ || true

# ---------------------------------------------------------------------------
# JAX environment
# ---------------------------------------------------------------------------
if [[ "$WHAT" == jax || "$WHAT" == all ]]; then
    if [[ ! -x "$JAX_PY" ]]; then
        conda create -y -p "$ENVS/omen-jax" -c conda-forge --override-channels \
            python=3.11 pip
    fi
    "$JAX_PY" -m pip install -r "$OMEN_REPO/requirements.txt" \
        -r "$OMEN_REPO/requirements-cuda12.txt"
    "$JAX_PY" -m pip install -r "$OMEN_REPO/requirements-omen.txt"
    "$JAX_PY" -m pip install -e "$OMEN_REPO" --no-deps
    "$JAX_PY" -m pip freeze > "$ENVS/omen-jax.freeze.txt"
fi

# ---------------------------------------------------------------------------
# BCNP environment
# ---------------------------------------------------------------------------
if [[ "$WHAT" == bcnp || "$WHAT" == all ]]; then
    # The last step installs the BCNP checkout, so it must exist before the build
    if [[ ! -d "$BCNP_REPO" ]]; then
        echo "error: BCNP checkout not found at $BCNP_REPO (clone it first, see README B1)" >&2
        exit 1
    fi
    if [[ ! -x "$BCNP_PY" ]]; then
        conda create -y -p "$ENVS/bcnp-torch" -c conda-forge --override-channels \
            python=3.9 pip
    fi
    # BCNP's requirements.txt pins scikit_learn twice (1.3.0 and 1.1.2); 1.1.2
    # is the one compatible with numpy 1.23 and scipy 1.8.
    "$BCNP_PY" -m pip install --extra-index-url https://download.pytorch.org/whl/cu121 \
        torch==2.4.0
    "$BCNP_PY" -m pip install attrdict==2.0.1 dill==0.3.6 gpflow==2.5.2 h5py==3.7.0 \
        matplotlib==3.7.1 numpy==1.23.4 pandas==2.0.0 python_igraph==0.11.6 \
        scikit_learn==1.1.2 scipy==1.8.1 seaborn==0.13.2 tensorflow==2.8.4 \
        tensorflow-cpu==2.8.4 tensorflow_probability==0.16.0 tqdm==4.65.0 "protobuf<3.20" \
        wandb==0.15.12 pytest==8.4.2
    "$BCNP_PY" -m pip install -e "$BCNP_REPO" --no-deps
    "$BCNP_PY" -m pip freeze > "$ENVS/bcnp-torch.freeze.txt"
fi

echo "done $(date -Is)"
