#!/usr/bin/env bash
#SBATCH --job-name=omen-bcnp-data
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --array=0-24%5
# ===========================================================================
# bcnp_data_array.sbatch -- generate the corpus of the BCNP reproduction
# (linear data, 20 variables, ER-20), one array task per shard.
#
#     sbatch bcnp_data_array.sbatch train            # 25 shards of 20,000
#     sbatch --array=0 bcnp_data_array.sbatch val    # 1 shard of 1,000
#     sbatch --array=0 bcnp_data_array.sbatch test   # 1 shard of 25
#
# Shards that exist are skipped, so the job can be submitted again.
# Site options (partition, account) go on the sbatch command line.
# ===========================================================================
set -euo pipefail
SPLIT="${1:?usage: bcnp_data_array.sbatch <train|val|test>}"
# shellcheck disable=SC1090,SC1091
: "${OMEN_REPO:?source paper_results_reproduce/env.sh before submitting}"
. "$OMEN_REPO/paper_results_reproduce/env.sh"

export PYTHONPATH="$BCNP_REPO" WANDB_MODE=disabled TF_CPP_MIN_LOG_LEVEL=2
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
cd "$OMEN_REPO/paper_results_reproduce/bcnp"
"$BCNP_PYTHON" make_bcnp_repro_data.py --work-dir "$BCNP_WORK" \
    --data-file linear_20var_ER20_repro --split "$SPLIT" \
    --start "$SLURM_ARRAY_TASK_ID" --shards 1
