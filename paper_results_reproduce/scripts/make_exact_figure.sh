#!/usr/bin/env bash
# ===========================================================================
# make_exact_figure.sh -- the enumerable-benchmark figure of the paper.
#
#     bash make_exact_figure.sh [stage]        # stage: final (default) | search
#
# Reads the per-run results $OMEN_WORK/results/exact/<stage>/<run>_n<N>.json
# (written by run_exact_array.sh, or extracted from the results bundle).
#
# What it does:
#   1. exact_summarize.py          per-run results -> summary.json
#   2. exact_figure_data.py        per-run results -> exact_benchmark.data.json
#   3. make_exact_plot_script.py   data file -> exact_benchmark.plot.py
#   4. runs the plot script with $OMEN_PY (numpy and matplotlib only)
#   5. avici_exact_table.py        both AVICI models -> avici_exact.tex (not a
#                                  table of the paper)
#
# Output: $OMEN_WORK/results/exact/<stage>/summary.json,
#         $OMEN_WORK/paper/figures/exact_benchmark.{data.json,plot.py,png,pdf}
#         and $OMEN_WORK/paper/tables/avici_exact.tex
# ===========================================================================
set -euo pipefail
# shellcheck disable=SC1091
. "$(dirname "${BASH_SOURCE[0]}")/../env.sh"

STAGE="${1:-final}"

SCRIPTS="$OMEN_REPO/paper_results_reproduce/scripts"
EXACT_DIR="$OMEN_WORK/results/exact/$STAGE"
FIG_DIR="$OMEN_WORK/paper/figures"
STEM="$FIG_DIR/exact_benchmark"
mkdir -p "$FIG_DIR"
cd "$OMEN_WORK"

"$OMEN_PY" "$SCRIPTS/exact_summarize.py" --dir "$EXACT_DIR" --out "$EXACT_DIR/summary.json" \
    > /dev/null
"$OMEN_PY" "$SCRIPTS/exact_figure_data.py" --stage "$STAGE" --out "$STEM.data.json"
"$OMEN_PY" "$SCRIPTS/make_exact_plot_script.py" --data "$STEM.data.json" \
    --out "$STEM.plot.py" --png "$STEM.png"
"$OMEN_PY" "$STEM.plot.py"
echo "wrote $STEM.png and $STEM.pdf"
if [ -f "$EXACT_DIR/avici_n20.json" ] && [ -f "$EXACT_DIR/avici_raw_n20.json" ]; then
    mkdir -p "$OMEN_WORK/paper/tables"
    "$OMEN_PY" "$SCRIPTS/avici_exact_table.py" --stage "$STAGE" \
        --out "$OMEN_WORK/paper/tables/avici_exact.tex"
fi
