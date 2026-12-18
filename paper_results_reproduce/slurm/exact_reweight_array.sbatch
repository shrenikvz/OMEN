#!/bin/bash
#SBATCH --job-name=exact_reweight
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --no-requeue
#
# Importance reweighting and exact divergences on the enumerable benchmark
# (scripts/exact_reweight.py).  Twelve CPU tasks: OMEN at N in {20, 100} in
# five chunks of ten datasets each, and AVICI (the raw-data model) at both N.
#
#   . paper_results_reproduce/env.sh
#   OUT=<dir>
#   bash slurm/exact_reweight_array.sbatch "$OUT"      # builds the checkpoint link, prints 12
#   sbatch --array=0-11 -o "$OUT/logs/%A_%a.out" slurm/exact_reweight_array.sbatch "$OUT"
#   "$OMEN_PY" scripts/exact_reweight.py --summarize "$OUT" --out <summary.json>
#
# Site options (partition, account, excluded nodes) go on the sbatch command
# line.
#
# The m = 5 OMEN model was trained before the package was renamed: its
# config.json has the key "acorn".  The setup call writes <OUT>/ckpt_omen_full
# with the same configuration under the key "omen" and a link to the original
# final.msgpack, so omen.infer.load reads it unchanged.
#
# Author: Shrenik Zinage

set -uo pipefail
: "${OMEN_REPO:?source paper_results_reproduce/env.sh before submitting}"
. "$OMEN_REPO/paper_results_reproduce/env.sh"

OUT_DIR="${1:?usage: exact_reweight_array.sbatch OUT_DIR}"
ACORN_CKPT="$OMEN_WORK/results/meta_train/exact/acorn_full"
OMEN_CKPT="$OUT_DIR/ckpt_omen_full"
AVICI_RUN="$OMEN_WORK/results/meta_train/avici/avici_exact_p5_raw"

TASKS=()
for n in 20 100; do
    for start in 0 10 20 30 40; do
        stop=$((start + 10))
        TASKS+=("omen_n${n}_${start}_${stop}|--method omen --ckpt $OMEN_CKPT --n $n --start $start --stop $stop")
    done
done
for n in 20 100; do
    TASKS+=("avici_n${n}_0_50|--method avici --run $AVICI_RUN --n $n --start 0 --stop 50")
done

if [ -z "${SLURM_ARRAY_TASK_ID:-}" ]; then
    # Setup: the checkpoint link (idempotent), then the number of tasks
    mkdir -p "$OMEN_CKPT" "$OUT_DIR/logs"
    "$OMEN_PY" - "$ACORN_CKPT/config.json" "$OMEN_CKPT/config.json" <<'EOF'
import json, sys
cfg = json.load(open(sys.argv[1]))
if "omen" not in cfg:
    cfg["omen"] = cfg.pop("acorn")
json.dump(cfg, open(sys.argv[2], "w"), indent=2)
EOF
    ln -sfn "$ACORN_CKPT/final.msgpack" "$OMEN_CKPT/final.msgpack"
    echo "${#TASKS[@]}"
    exit 0
fi

TASK="${TASKS[$SLURM_ARRAY_TASK_ID]}"
NAME="${TASK%%|*}"
read -ra TASK_ARGS <<< "${TASK#*|}"
cd "$OMEN_REPO" || exit 1
export JAX_PLATFORMS=cpu
lscpu | grep "Model name"
echo "task $SLURM_ARRAY_TASK_ID: $NAME"
if [ -f "$OUT_DIR/$NAME.json" ]; then
    echo "exists"
    exit 0
fi
"$OMEN_PY" "$OMEN_REPO/paper_results_reproduce/scripts/exact_reweight.py" "${TASK_ARGS[@]}" \
    --out "$OUT_DIR/$NAME.json"
