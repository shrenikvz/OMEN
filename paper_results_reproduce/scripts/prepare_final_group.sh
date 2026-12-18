#!/usr/bin/env bash
# ===========================================================================
# prepare_final_group.sh -- cell lists of one final run.
#
#     [METHODS="omen svidag ..."] bash prepare_final_group.sh <tag> <condition>...
#
#     bash prepare_final_group.sh p25 lin_er_p25 nl_er_p25 lin_sf_p25 ... sachs
#     METHODS=bcnp bash prepare_final_group.sh p25bcnp lin_er_p25 ... sachs
#
# Reads search results only.  METHODS (optional) restricts the packed cells
# to those method slugs.
#
# What it does:
#   1. select_configs.py    one configuration per method and group, by the
#                           rule fixed before the search results were seen
#                           -> benchmark/selected_configs.json
#   2. make_cell_lists.py   -> benchmark/cell_lists/final_<slug>.txt
#   3. pack_cells.py        the cells of the given conditions, packed by
#                           hardware class
#                           -> benchmark/cell_lists/packed_final_<tag>_*.txt
#
# The four ablations have their own list: make_cell_lists.py ablation.
# ===========================================================================
set -euo pipefail
# shellcheck disable=SC1091
. "$(dirname "${BASH_SOURCE[0]}")/../env.sh"

if [ $# -lt 2 ]; then
    echo "error: usage: prepare_final_group.sh <tag> <condition>..." >&2
    exit 1
fi
TAG="$1"
shift

SCRIPTS="$OMEN_REPO/paper_results_reproduce/scripts"
METHOD_ARGS=()
if [ -n "${METHODS:-}" ]; then
    # shellcheck disable=SC2206  # METHODS is a space-separated list of slugs
    METHOD_ARGS=(--methods $METHODS)
fi

cd "$OMEN_WORK"
mkdir -p benchmark/cell_lists
"$OMEN_PY" -I "$SCRIPTS/select_configs.py" --out benchmark/selected_configs.json
"$OMEN_PY" -I "$SCRIPTS/make_cell_lists.py" final --selected benchmark/selected_configs.json
"$OMEN_PY" "$SCRIPTS/pack_cells.py" --lists "benchmark/cell_lists/final_*.txt" \
    --conditions "$@" ${METHOD_ARGS[@]+"${METHOD_ARGS[@]}"} \
    --out-prefix "benchmark/cell_lists/packed_final_$TAG"
