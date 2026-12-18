#!/usr/bin/env bash
# ===========================================================================
# make_results_figure.sh -- one results figure from an aggregated summary.
#
#     bash make_results_figure.sh <summary.json> <figure>
#
#     bash make_results_figure.sh results/analysis/final_p25_with_bcnp_avici.json p25_linear
#     bash make_results_figure.sh results/analysis/final_p25_with_bcnp_avici.json p25_nonlinear
#
# <figure> is a figure defined in figure_data.py: p25_linear and
# p25_nonlinear are the two in-distribution figures of the paper; p25 draws
# both rows in one figure.  A relative <summary.json> is resolved against
# $OMEN_WORK.
#
# What it does:
#   1. figure_data.py       summary -> results_<figure>.data.json
#   2. make_plot_script.py  data file -> results_<figure>.plot.py
#   3. runs the plot script with $OMEN_PY (numpy and matplotlib only)
#
# Output: $OMEN_WORK/paper/figures/results_<figure>.{data.json,plot.py,png,pdf}
# ===========================================================================
set -euo pipefail
# shellcheck disable=SC1091
. "$(dirname "${BASH_SOURCE[0]}")/../env.sh"

if [ $# -ne 2 ]; then
    echo "error: usage: make_results_figure.sh <summary.json> <figure>" >&2
    exit 1
fi
SUMMARY="$1"
FIGURE="$2"

SCRIPTS="$OMEN_REPO/paper_results_reproduce/scripts"
FIG_DIR="$OMEN_WORK/paper/figures"
STEM="$FIG_DIR/results_$FIGURE"
mkdir -p "$FIG_DIR"
cd "$OMEN_WORK"

"$OMEN_PY" "$SCRIPTS/figure_data.py" --summary "$SUMMARY" --figure "$FIGURE" \
    --out "$STEM.data.json"
"$OMEN_PY" "$SCRIPTS/make_plot_script.py" --data "$STEM.data.json" \
    --out "$STEM.plot.py" --png "$STEM.png"
"$OMEN_PY" "$STEM.plot.py"
echo "wrote $STEM.png and $STEM.pdf"
