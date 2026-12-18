#!/usr/bin/env bash
#SBATCH --job-name=omen-reference-rows
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=03:00:00
# ===========================================================================
# reference_rows_array.sbatch -- empty-graph and prior-sample reference rows
# of the result tables (scripts/reference_rows.py), one array task per
# condition (12 tasks: ten synthetic conditions, Sachs, SynTReN).
#
#     sbatch --array=0-11 reference_rows_array.sbatch <out dir>
#
# then merge on any node:
#
#     $OMEN_PY scripts/reference_rows.py --merge <out dir> \
#         --out $OMEN_WORK/results/analysis/reference_rows.json
#
# Site options (partition, account, excluded nodes) go on the sbatch command
# line.
# ===========================================================================
set -uo pipefail
# shellcheck disable=SC1090,SC1091
: "${OMEN_REPO:?source paper_results_reproduce/env.sh before submitting}"
. "$OMEN_REPO/paper_results_reproduce/env.sh"

OUT_DIR="$1"
CONDITIONS=(lin_er_p25 nl_er_p25 lin_sf_p25 nl_sf_p25 lin_dense_p25 nl_dense_p25
            gp_er_p25 nl_on_lin_p25 lin_gumbel_p25 lin_er_p50_from25 sachs syntren)
COND="${CONDITIONS[$SLURM_ARRAY_TASK_ID]}"

export JAX_PLATFORMS=cpu
mkdir -p "$OUT_DIR"
cd "$OMEN_REPO" || exit 1
echo "task $SLURM_ARRAY_TASK_ID: $COND on $(hostname)"
if [ -f "$OUT_DIR/$COND.json" ]; then
    echo "exists"
    exit 0
fi
"$OMEN_PY" "$OMEN_REPO/paper_results_reproduce/scripts/reference_rows.py" \
    --condition "$COND" --out "$OUT_DIR/$COND.json"
