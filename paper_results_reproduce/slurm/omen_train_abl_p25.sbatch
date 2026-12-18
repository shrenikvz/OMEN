#!/usr/bin/env bash
#SBATCH --job-name=omen-train-abl
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --requeue
#SBATCH --array=0-3
# ===========================================================================
# omen_train_abl_p25.sbatch -- meta-train the four single-change ablations of
# OMEN on the corpus linear_p25, with the settings of the full model
# ($OMEN_WORK/results/meta_train/omen_linear_p25/config.json).
#
#     sbatch <site options> omen_train_abl_p25.sbatch
#
# Array task -> run under $OMEN_WORK/results/meta_train/abl_p25/:
#     0 abl_pl        Plackett-Luce order head (order_conditional = false)
#     1 abl_oi        order-independent parents (parent_conditional = false)
#     2 abl_k1        one mixture component
#     3 abl_marginal  marginal-likelihood loss with 8 permutation samples
#
# A requeued task resumes from its last checkpoint.  The paper's runs used
# H100 GPUs.  Site options (partition, GPU type) go on the sbatch command
# line.
# ===========================================================================
set -euo pipefail
# shellcheck disable=SC1090,SC1091
: "${OMEN_REPO:?source paper_results_reproduce/env.sh before submitting}"
. "$OMEN_REPO/paper_results_reproduce/env.sh"

CORPUS="$OMEN_SCRATCH/corpora/linear_p25"
OUT_DIR="$OMEN_WORK/results/meta_train/abl_p25"
NAMES=(abl_pl abl_oi abl_k1 abl_marginal)
CONFIGS=('{"attn_impl": "cudnn", "order_conditional": false}'
         '{"attn_impl": "cudnn", "parent_conditional": false}'
         '{"attn_impl": "cudnn", "mix_components": 1}'
         '{"attn_impl": "cudnn"}')
EXTRA=("" "" "" "--loss marginal --perm-samples 8")

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd "$OMEN_REPO"
omen_cuda_env
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.92
export JAX_COMPILATION_CACHE_DIR="$OMEN_SCRATCH/jax_cache"
INDEX="$SLURM_ARRAY_TASK_ID"
read -ra EXTRA_ARGS <<< "${EXTRA[$INDEX]}"
mkdir -p "$OUT_DIR"
"$OMEN_PY" -m omen.train --corpus "$CORPUS" --out "$OUT_DIR/${NAMES[$INDEX]}" \
    --steps 31250 --val-every 2000 --val-datasets 512 --config "${CONFIGS[$INDEX]}" \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
