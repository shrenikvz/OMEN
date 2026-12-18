#!/usr/bin/env bash
# ===========================================================================
# run_dibs_beta_rerun.sh -- the DiBS rerun behind one row of the paper: DiBS
# on nonlinear ER data (m = 25) at N = 10,000.
#
#     bash run_dibs_beta_rerun.sh
#
# In the benchmark run, DiBS with its default settings returned no acyclic
# particle on any of the five datasets of this cell, so the benchmark records
# the five replicates as failed and they stay failed in every summary.  DiBS
# weights its acyclicity penalty by beta(t) = beta_linear * t, while the
# nonlinear log-likelihood is a sum over the N samples; at N = 10,000 the
# default slope beta_linear = 1 is too weak.  The paper's row is a rerun of
# the same five datasets and seeds with beta_linear = 10
# (config/dibs_beta10_nl_er_p25.json; every other setting is that of the
# benchmark configuration, index 0).
#
# What it does:
#   1. submits one slurm/fair_cell.sbatch job per replicate (0-4), writing to
#      $OMEN_WORK/results/pilot/dibs_beta_scaled/nl_er_p25_n10000/ (outside
#      results/bench, so the benchmark's files are not touched)
#   2. waits, then rerun_cell_summary.py
#      -> $OMEN_WORK/results/analysis/dibs_beta10_nl_er_p25_n10000.json
#
# make_paper_outputs_p25.sh then puts the row into full_nl_er_p25.tex.
# In the paper's rerun, replicate 0 ran on an L40S GPU and replicates 1-4 on
# H100 GPUs (about 2 h and 40 min per replicate).
# ===========================================================================
set -uo pipefail
# shellcheck disable=SC1091
. "$(dirname "${BASH_SOURCE[0]}")/../env.sh"

# ---------------------------------------------------------------------------
# SITE SETTINGS: sbatch arguments of the five jobs.  Export
# OMEN_SBATCH_DIBS_RERUN to change them.
# ---------------------------------------------------------------------------
: "${OMEN_SBATCH_DIBS_RERUN:=-p mit_normal_gpu --gres=gpu:l40s:1 -t 06:00:00}"

PRR="$OMEN_REPO/paper_results_reproduce"
CONFIG="$PRR/config/dibs_beta10_nl_er_p25.json"
OUT_REL="results/pilot/dibs_beta_scaled/nl_er_p25_n10000"
OUT_DIR="$OMEN_WORK/$OUT_REL"
read -ra SBATCH_ARGS <<< "$OMEN_SBATCH_DIBS_RERUN"

mkdir -p "$OUT_DIR"
JOB_IDS=()
for rep in 0 1 2 3 4; do
    if [ -f "$OUT_DIR/rep$rep.json" ]; then
        echo "rep$rep.json exists; skipping"
        continue
    fi
    job_id="$(sbatch --parsable "${SBATCH_ARGS[@]}" "$PRR/slurm/fair_cell.sbatch" \
        dibs final nl_er_p25 10000 "$rep" 0 --config-json "$CONFIG" --out "$OUT_DIR")" \
        || exit 1
    job_id="${job_id%%;*}"
    JOB_IDS+=("$job_id")
    echo "submitted replicate $rep as job $job_id"
done
for job_id in ${JOB_IDS[@]+"${JOB_IDS[@]}"}; do
    bash "$PRR/slurm/wait_job.sh" "$job_id"
done

"$OMEN_PY" "$PRR/scripts/rerun_cell_summary.py" --dir "$OUT_REL" \
    --out results/analysis/dibs_beta10_nl_er_p25_n10000.json
