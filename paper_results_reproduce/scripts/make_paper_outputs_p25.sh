#!/usr/bin/env bash
# ===========================================================================
# make_paper_outputs_p25.sh -- every table and both in-distribution figures
# of the 25-variable benchmark, from stored results.
#
#     bash make_paper_outputs_p25.sh
#
# No model is run and no number is typed by hand: everything is recomputed
# from the per-replicate result files under $OMEN_WORK/results/bench (your
# own runs, or the results bundle extracted into $OMEN_WORK).  Needs no GPU
# and takes 20 to 45 seconds.
#
# What it does:
#   1. aggregate.py           index files -> final_p25_summary.json (OMEN and
#                             the five per-dataset baselines),
#                             final_p25bcnp_summary.json (BCNP),
#                             final_p25avici_summary.json (AVICI) and
#                             final_abl_p25_summary.json (the ablations);
#                             checks the SHA-256 of every replicate file
#   2. merge_summaries.py     -> final_p25_with_bcnp_avici.json
#   3. analysis_paired_p25.py -> paired_p25.json
#   4. cost_summary.py        timing replicates -> cost_summary.json
#   5. empty_graph_reference.py -> sachs_empty_graph.json
#      avici_raw_metrics.py   -> avici_raw_metrics.json (AVICI's marginals
#                             before the acyclicity conditioning)
#   6. make_tables.py         -> the tables listed below
#      syntren_table.py       -> syntren.tex and syntren_text_numbers.json,
#                             when the SynTReN replicates are present
#   7. make_results_figure.sh -> the two figures listed below
#
# Output, under $OMEN_WORK:
#   results/analysis/*.json   the summaries named above
#   paper/tables/             shift.tex, sachs.tex, syntren.tex, cost.tex,
#                             ablations.tex,
#                             full_<condition>.tex (ten conditions), and
#                             bcnp_paired.tex and avici_marginals.tex (not
#                             tables of the paper)
#   paper/figures/            results_p25_linear.{png,pdf},
#                             results_p25_nonlinear.{png,pdf}
#
# The DiBS row at N = 10,000 of full_nl_er_p25.tex: in the benchmark run DiBS
# returned no acyclic graph there, so the row prints "--".  The paper's row is
# a rerun with a steeper acyclicity penalty (run_dibs_beta_rerun.sh).  When
# its replicate files are present in
# $OMEN_WORK/results/pilot/dibs_beta_scaled/nl_er_p25_n10000/, this script
# puts that row into the table and says so.
#
# The "Empty graph" row of shift.tex is read from
# $OMEN_WORK/results/analysis/reference_rows.json (reference_rows.py; in the
# results bundle).  Without that file the table is written without the row.
# ===========================================================================
set -euo pipefail
# shellcheck disable=SC1091
. "$(dirname "${BASH_SOURCE[0]}")/../env.sh"

SCRIPTS="$OMEN_REPO/paper_results_reproduce/scripts"
TABLES="$OMEN_WORK/paper/tables"
ANALYSIS="results/analysis"                     # relative to $OMEN_WORK
MERGED="$ANALYSIS/final_p25_with_bcnp_avici.json"
CONDITIONS=(lin_er_p25 nl_er_p25 lin_sf_p25 nl_sf_p25 lin_dense_p25 nl_dense_p25
            gp_er_p25 nl_on_lin_p25 lin_gumbel_p25 lin_er_p50_from25)
DIBS_RERUN_DIR="results/pilot/dibs_beta_scaled/nl_er_p25_n10000"
DIBS_RERUN_SUMMARY="$ANALYSIS/dibs_beta10_nl_er_p25_n10000.json"

mkdir -p "$TABLES" "$OMEN_WORK/$ANALYSIS"
cd "$OMEN_WORK"

# ---------------------------------------------------------------------------
# 1-5. Summaries
# ---------------------------------------------------------------------------
"$OMEN_PY" "$SCRIPTS/aggregate.py" --stage final \
    --index "results/bench/index/final_p25_*.json" --out "$ANALYSIS/final_p25_summary.json"
"$OMEN_PY" "$SCRIPTS/aggregate.py" --stage final \
    --index "results/bench/index/final_p25bcnp_*.json" \
    --out "$ANALYSIS/final_p25bcnp_summary.json"
"$OMEN_PY" "$SCRIPTS/aggregate.py" --stage final \
    --index "results/bench/index/final_p25avici_*.json" \
    --out "$ANALYSIS/final_p25avici_summary.json"
"$OMEN_PY" "$SCRIPTS/aggregate.py" --stage final \
    --index "results/bench/index/final_abl_p25_*.json" \
    --out "$ANALYSIS/final_abl_p25_summary.json"
"$OMEN_PY" "$SCRIPTS/merge_summaries.py" \
    --inputs "$ANALYSIS/final_p25_summary.json" "$ANALYSIS/final_p25bcnp_summary.json" \
    "$ANALYSIS/final_p25avici_summary.json" --out "$MERGED"
"$OMEN_PY" "$SCRIPTS/analysis_paired_p25.py" --out "$ANALYSIS/paired_p25.json" > /dev/null
# The paper timed AVICI after the other methods, with its own list
# (timing_p25avici.txt, in the results bundle).  run_timing.sh now writes all
# eight methods to timing_p25.txt, so a rerun has no second list.
TIMING_LISTS=(benchmark/cell_lists/timing_p25.txt)
[ -f benchmark/cell_lists/timing_p25avici.txt ] && TIMING_LISTS+=(benchmark/cell_lists/timing_p25avici.txt)
"$OMEN_PY" "$SCRIPTS/cost_summary.py" --list "${TIMING_LISTS[@]}" --out "$ANALYSIS/cost_summary.json"
"$OMEN_PY" -I "$SCRIPTS/empty_graph_reference.py" --splits 2 3 4 5 6 7 8 9 \
    --out "$ANALYSIS/sachs_empty_graph.json"
"$OMEN_PY" "$SCRIPTS/avici_raw_metrics.py" --root results/bench/final/avici \
    --out "$ANALYSIS/avici_raw_metrics.json" > /dev/null

# ---------------------------------------------------------------------------
# 6. Tables
# ---------------------------------------------------------------------------
REFERENCE=()
[ -f "$ANALYSIS/reference_rows.json" ] && REFERENCE=(--extra-rows "$ANALYSIS/reference_rows.json")
"$OMEN_PY" "$SCRIPTS/make_tables.py" --summary "$MERGED" --kind shift --conditions 1000 \
    ${REFERENCE[@]+"${REFERENCE[@]}"} --out "$TABLES/shift.tex"
"$OMEN_PY" "$SCRIPTS/make_tables.py" --summary "$MERGED" --kind sachs \
    --extra-rows "$ANALYSIS/sachs_empty_graph.json" --out "$TABLES/sachs.tex"
for c in "${CONDITIONS[@]}"; do
    REPLACE=()
    if [ "$c" = "nl_er_p25" ] && [ -f "$DIBS_RERUN_DIR/rep0.json" ]; then
        "$OMEN_PY" "$SCRIPTS/rerun_cell_summary.py" --dir "$DIBS_RERUN_DIR" \
            --out "$DIBS_RERUN_SUMMARY"
        REPLACE=(--replace-cells "$DIBS_RERUN_SUMMARY")
        echo "full_nl_er_p25.tex: DiBS at N=10000 taken from the rerun in $DIBS_RERUN_DIR"
    fi
    "$OMEN_PY" "$SCRIPTS/make_tables.py" --summary "$MERGED" --kind condition \
        --condition "$c" ${REPLACE[@]+"${REPLACE[@]}"} --out "$TABLES/full_$c.tex"
done
"$OMEN_PY" "$SCRIPTS/make_tables.py" --summary "$ANALYSIS/paired_p25.json" \
    --kind ablation_paired --out "$TABLES/ablations.tex"
"$OMEN_PY" "$SCRIPTS/make_tables.py" --summary "$ANALYSIS/paired_p25.json" \
    --kind paired --method bcnp --out "$TABLES/bcnp_paired.tex"
"$OMEN_PY" "$SCRIPTS/make_tables.py" --summary "$ANALYSIS/cost_summary.json" --kind cost \
    --conditions lin_er_p25:1000 nl_er_p25:1000 --out "$TABLES/cost.tex"
"$OMEN_PY" "$SCRIPTS/avici_marginals_table.py" --metrics "$ANALYSIS/avici_raw_metrics.json" \
    --out "$TABLES/avici_marginals.tex"
# SynTReN (level B, step B5.6, or the results bundle): the table and the
# numbers the paper's text quotes with it.
if [ -f results/bench/final/omen/syntren/nsplit/cfg0/rep1.json ]; then
    "$OMEN_PY" -I "$SCRIPTS/syntren_table.py" --out "$TABLES/syntren.tex" \
        --facts "$ANALYSIS/syntren_text_numbers.json"
fi

# ---------------------------------------------------------------------------
# 7. Figures
# ---------------------------------------------------------------------------
bash "$SCRIPTS/make_results_figure.sh" "$MERGED" p25_linear
bash "$SCRIPTS/make_results_figure.sh" "$MERGED" p25_nonlinear
