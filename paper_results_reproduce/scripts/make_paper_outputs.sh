#!/usr/bin/env bash
# ===========================================================================
# make_paper_outputs.sh -- every table and figure of the paper that is
# computed from results, in one command.
#
#     bash paper_results_reproduce/scripts/make_paper_outputs.sh
#
# Works from stored results under $OMEN_WORK (your own runs, or the results
# bundle extracted there).  Needs no GPU and takes 20 to 45 seconds.
#
# What it does:
#   1. make_paper_outputs_p25.sh   the 25-variable benchmark: tables shift,
#                                  sachs, cost, ablations and the ten
#                                  full_<condition> tables; figures
#                                  results_p25_linear and results_p25_nonlinear
#   2. make_exact_figure.sh final  the enumerable benchmark: its summary and
#                                  the figure exact_benchmark
#
# Output: $OMEN_WORK/paper/tables/*.tex and $OMEN_WORK/paper/figures/*.pdf
# ===========================================================================
set -euo pipefail

SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "$SCRIPTS/make_paper_outputs_p25.sh"
bash "$SCRIPTS/make_exact_figure.sh" final
