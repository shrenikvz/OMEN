#!/usr/bin/env bash
#SBATCH --job-name=omen-train-exact
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=06:00:00
# ===========================================================================
# omen_train_exact_pack.sbatch -- meta-train the six five-variable models of
# the enumerable benchmark, all on one GPU.
#
#     sbatch <site options> omen_train_exact_pack.sbatch
#
# Runs under $OMEN_WORK/results/meta_train/exact/: omen_full, abl_pl, abl_oi,
# abl_k1, abl_marginal, abl_bcnp_like (each with a <run>.log).  Every run
# stops after 330 minutes and resumes from its checkpoint when the job is
# submitted again.
# Site options (partition, GPU type) go on the sbatch command line.
# ===========================================================================
set -uo pipefail
# shellcheck disable=SC1090,SC1091
: "${OMEN_REPO:?source paper_results_reproduce/env.sh before submitting}"
. "$OMEN_REPO/paper_results_reproduce/env.sh"

CORPUS="$OMEN_SCRATCH/corpora/nig_p5_exact"
OUT_DIR="$OMEN_WORK/results/meta_train/exact"
COMMON=(--corpus "$CORPUS" --steps 31250 --n-min 10 --n-max 101 --no-standardize
        --val-every 5000 --val-datasets 256 --max-minutes 330)

# train <run name> [omen.train arguments]
train() {
    local name="$1"
    shift
    "$OMEN_PY" -m omen.train "${COMMON[@]}" --out "$OUT_DIR/$name" "$@" \
        > "$OUT_DIR/$name.log" 2>&1
}

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd "$OMEN_REPO" || exit 1
omen_cuda_env
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.15
mkdir -p "$OUT_DIR"
train omen_full &
train abl_pl --config '{"order_conditional": false}' &
train abl_oi --config '{"parent_conditional": false}' &
train abl_k1 --config '{"mix_components": 1}' &
train abl_marginal --loss marginal --perm-samples 8 &
train abl_bcnp_like --loss marginal --perm-samples 8 --config \
    '{"order_conditional": false, "parent_conditional": false, "mix_components": 1}' &
wait
ls "$OUT_DIR"/*/DONE
