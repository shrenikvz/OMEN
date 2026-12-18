#!/usr/bin/env bash
#SBATCH --job-name=omen-corpus-exact
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --requeue
# ===========================================================================
# omen_corpus_exact.sbatch -- generate the meta-training corpus of the
# enumerable benchmark (nig_p5_exact: five variables, normal-inverse-gamma
# linear model, 200,000 training datasets of N = 100) on CPU.
#
#     sbatch omen_corpus_exact.sbatch
#
# Output: $OMEN_SCRATCH/corpora/nig_p5_exact/ and a copy of its manifest in
# $OMEN_WORK/results/corpora/nig_p5_exact.manifest.json.
# Site options (partition, account) go on the sbatch command line.
# ===========================================================================
set -euo pipefail
# shellcheck disable=SC1090,SC1091
: "${OMEN_REPO:?source paper_results_reproduce/env.sh before submitting}"
. "$OMEN_REPO/paper_results_reproduce/env.sh"

OUT_DIR="$OMEN_SCRATCH/corpora"
mkdir -p "$OUT_DIR" "$OMEN_WORK/results/corpora"
cd "$OMEN_REPO"
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$OMEN_PY" -m omen.corpus --out "$OUT_DIR" --name nig_p5_exact --mechanism nig \
    --graph er_bern --rho 0.3 --p 5 --m-min 0 --m-max 0 --n 100 --no-standardize \
    --train-datasets 200000 --val-datasets 2000 --shard-size 20000 --workers 30
cp "$OUT_DIR/nig_p5_exact/manifest.json" "$OMEN_WORK/results/corpora/nig_p5_exact.manifest.json"
