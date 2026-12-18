#!/usr/bin/env bash
#SBATCH --job-name=omen-corpus
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --requeue
# ===========================================================================
# omen_corpus.sbatch -- generate one meta-training corpus on CPU.
#
#     sbatch omen_corpus.sbatch <name> <mechanism> <p> <m_min> <m_max> \
#         <train datasets> <val datasets> <shard size>
#
# Output: $OMEN_SCRATCH/corpora/<name>/ and a copy of its manifest in
# $OMEN_WORK/results/corpora/<name>.manifest.json.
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
"$OMEN_PY" -m omen.corpus --out "$OUT_DIR" --name "$1" --mechanism "$2" --p "$3" \
    --m-min "$4" --m-max "$5" --train-datasets "$6" --val-datasets "$7" \
    --shard-size "$8" --workers 30
cp "$OUT_DIR/$1/manifest.json" "$OMEN_WORK/results/corpora/$1.manifest.json"
