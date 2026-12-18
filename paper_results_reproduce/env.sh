# shellcheck shell=bash
# ===========================================================================
# env.sh -- shell environment of the OMEN paper pipeline
#
#   source paper_results_reproduce/env.sh
#
# Source it once per shell, before running any script in
# paper_results_reproduce/scripts or submitting any job in
# paper_results_reproduce/slurm.  Jobs inherit these variables from the
# submitting shell (sbatch exports the environment), which is how a job finds
# the repository: a submitted script runs from a copy in Slurm's spool
# directory.
#
# Every value can be set beforehand in the environment or in
# paper_results_reproduce/local.env (KEY=VALUE lines with absolute paths, not
# tracked by git); otherwise the defaults below apply.  The same rules are
# implemented for Python in paper_results_reproduce/paths.py.
#
# Variables exported:
#   OMEN_REPO      this repository
#   OMEN_WORK      everything the pipeline writes (default: $OMEN_REPO/work)
#   OMEN_SCRATCH   large regenerable files (default: $OMEN_WORK/scratch)
#   OMEN_PY        Python of the JAX environment
#   OMEN_LOGS      Slurm job output (default: $OMEN_WORK/logs)
#   BCNP_PYTHON    Python of the BCNP (PyTorch) environment
#   BCNP_REPO      checkout of the BCNP code
#   BCNP_WORK      BCNP data and models (default: $OMEN_SCRATCH/bcnp_work)
#   PYTHONPATH     $OMEN_REPO/src, $OMEN_REPO/other_algorithms/codes_jax/svidag
#                  and $OMEN_REPO/paper_results_reproduce
#
# Settings read by the driver scripts, not exported here.  Each has a default
# at the top of the driver that uses it; export it or put it in local.env:
#   OMEN_SBATCH_*      sbatch options per kind of job (partition, GPU type,
#                      time limit): OMEN_SBATCH_H100, _L40S, _L40S_LONG, _CPU,
#                      _TIMING, _TIMING_RETRY, _EXACT, _DIBS_RERUN, _BCNP,
#                      _BCNP_P5
#   OMEN_CONDA_MODULE  environment module that provides conda, if any
#                      (slurm/build_envs.sbatch)
#   LEAN_PROJECT       Lean project directory (slurm/lean_check.sbatch;
#                      default: paper_results_reproduce/lean/OmenProofs)
#
# Function defined:
#   omen_cuda_env  put the pip-installed CUDA libraries on LD_LIBRARY_PATH
# ===========================================================================

OMEN_REPO="${OMEN_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export OMEN_REPO

# ---------------------------------------------------------------------------
# Machine-specific settings (optional file, never overrides the environment)
# ---------------------------------------------------------------------------
_OMEN_LOCAL_ENV="$OMEN_REPO/paper_results_reproduce/local.env"
if [ -f "$_OMEN_LOCAL_ENV" ]; then
  while IFS='=' read -r _OMEN_KEY _OMEN_VALUE; do
    _OMEN_KEY="${_OMEN_KEY#export }"
    _OMEN_KEY="${_OMEN_KEY// /}"
    # Skip blank lines and comments.
    case "$_OMEN_KEY" in '' | \#*) continue ;; esac
    # Strip one pair of surrounding quotes and expand a leading "~".
    _OMEN_VALUE="${_OMEN_VALUE%\"}"
    _OMEN_VALUE="${_OMEN_VALUE#\"}"
    _OMEN_VALUE="${_OMEN_VALUE%\'}"
    _OMEN_VALUE="${_OMEN_VALUE#\'}"
    _OMEN_VALUE="${_OMEN_VALUE/#\~/$HOME}"
    if [ -z "${!_OMEN_KEY:-}" ]; then
      export "$_OMEN_KEY=$_OMEN_VALUE"
    fi
  done < "$_OMEN_LOCAL_ENV"
  unset _OMEN_KEY _OMEN_VALUE
fi
unset _OMEN_LOCAL_ENV

# ---------------------------------------------------------------------------
# Workspace
# ---------------------------------------------------------------------------
# Everything the pipeline writes: results/, benchmark/ (cell lists and the
# configuration selection), logs/, paper/ (tables and figures).
export OMEN_WORK="${OMEN_WORK:-$OMEN_REPO/work}"
# Large regenerable files: corpora/, bcnp_work/ (BCNP data and models),
# jax_cache/.
export OMEN_SCRATCH="${OMEN_SCRATCH:-$OMEN_WORK/scratch}"

# ---------------------------------------------------------------------------
# Interpreters
# ---------------------------------------------------------------------------
# JAX environment: the one built by slurm/build_envs.sbatch when it exists,
# else the python3 on PATH.
if [ -z "${OMEN_PY:-}" ]; then
  if [ -x "$OMEN_WORK/envs/omen-jax/bin/python" ]; then
    OMEN_PY="$OMEN_WORK/envs/omen-jax/bin/python"
  else
    OMEN_PY=python3
  fi
fi
export OMEN_PY

# BCNP runs in its own PyTorch environment, from a checkout of
# https://github.com/Anish144/CausalStructureNeuralProcess at commit
# 4dd32a905b0192d58a056a92ce5784882a868ff7.
export BCNP_PYTHON="${BCNP_PYTHON:-$OMEN_WORK/envs/bcnp-torch/bin/python}"
export BCNP_REPO="${BCNP_REPO:-$OMEN_REPO/external/CausalStructureNeuralProcess}"
export BCNP_WORK="${BCNP_WORK:-$OMEN_SCRATCH/bcnp_work}"

# ---------------------------------------------------------------------------
# Job logs
# ---------------------------------------------------------------------------
export OMEN_LOGS="${OMEN_LOGS:-$OMEN_WORK/logs}"
mkdir -p "$OMEN_LOGS"
# sbatch reads this when a job script sets no --output of its own.
export SBATCH_OUTPUT="${SBATCH_OUTPUT:-$OMEN_LOGS/%x_%j.out}"

# ---------------------------------------------------------------------------
# Python import path
# ---------------------------------------------------------------------------
# src/ holds the omen package, other_algorithms/codes_jax/svidag the SVI-DAG
# baseline (a package its runners import by name), and
# paper_results_reproduce/ the pipeline modules (fair, paths, floatsum, case_N).
export PYTHONPATH="$OMEN_REPO/src:$OMEN_REPO/other_algorithms/codes_jax/svidag:$OMEN_REPO/paper_results_reproduce${PYTHONPATH:+:$PYTHONPATH}"

# ---------------------------------------------------------------------------
# CUDA libraries
# ---------------------------------------------------------------------------
# JAX on a GPU node needs cuDNN and NVRTC, which the JAX environment ships as
# pip wheels.  A job calls this once; it does nothing when the wheels are
# absent (CPU-only environment).
omen_cuda_env() {
  local _nvidia_dir
  _nvidia_dir="$("$OMEN_PY" -c 'import nvidia, os; print(list(nvidia.__path__)[0])' 2>/dev/null)" \
    || return 0
  export LD_LIBRARY_PATH="$_nvidia_dir/cuda_nvrtc/lib:$_nvidia_dir/cudnn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
}
