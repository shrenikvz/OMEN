#!/usr/bin/env bash
#SBATCH --job-name=avici-exact
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
# ===========================================================================
# avici_exact_eval.sbatch -- AVICI on the enumerable benchmark (d = 5), CPU.
#
#     sbatch <site options> avici_exact_eval.sbatch <run dir> <stage> [name]
#
# Writes $OMEN_WORK/results/exact/<stage>/<name>_n20.json and <name>_n100.json
# (50 datasets each, 20,000 samples), the sample sizes of the paper.  <name>
# defaults to "avici"; the raw-input variant uses "avici_raw".
# ===========================================================================
# shellcheck disable=SC1090,SC1091
set -euo pipefail
: "${OMEN_REPO:?source paper_results_reproduce/env.sh before submitting}"
. "$OMEN_REPO/paper_results_reproduce/env.sh"
RUN_DIR="$1"
STAGE="${2:-final}"
NAME="${3:-avici}"
export JAX_PLATFORMS=cpu
cd "$OMEN_REPO"
for N in 20 100; do
    "$OMEN_PY" "$OMEN_REPO/paper_results_reproduce/avici_bench/exact_avici.py" \
        --run "$RUN_DIR" --n "$N" --split "$STAGE" \
        --out "$OMEN_WORK/results/exact/$STAGE/${NAME}_n$N.json"
done
