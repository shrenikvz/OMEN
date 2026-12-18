#!/usr/bin/env bash
# ===========================================================================
# bcnp_train_all.sh -- train the four BCNP models of the paper.
#
#     bash bcnp_train_all.sh
#
# All four use BCNP's released setting of 200 permutation samples per dataset
# (n_perm_samples = 200):
#   * the reproduction model (linear, 20 variables, ER-20)
#   * the two benchmark models, on the corpora linear_p25 and nonlinear_p25
#   * the model of the enumerable benchmark, on the corpus nig_p5_exact
#
# Needs the reproduction corpus (bcnp_data_array.sbatch) and the three OMEN
# corpora (omen_corpus.sbatch, omen_corpus_exact.sbatch).
#
# What it does:
#   1. links each shared training set to the OMEN corpus it reuses, so BCNP
#      trains on the same datasets as OMEN
#   2. submits bcnp_train_full.sbatch once per model and waits for each job
#      with wait_job.sh
#   3. copies each run's config, manifest and model files, with their
#      SHA-256, to $OMEN_WORK/results/meta_train/bcnp/<run>/, where
#      fair/checkpoints.json and the enumerable benchmark read them
#
# Exit status: 0 when every run has its final model file, else 1.
# ===========================================================================
set -uo pipefail
# shellcheck disable=SC1091
. "$(dirname "${BASH_SOURCE[0]}")/../env.sh"

# ---------------------------------------------------------------------------
# SITE SETTINGS: sbatch arguments of the three large trainings and of the
# five-variable one.  Export OMEN_SBATCH_BCNP / OMEN_SBATCH_BCNP_P5 to change
# them.  A large training needs about 9 h on an L40S GPU and cannot resume.
# ---------------------------------------------------------------------------
: "${OMEN_SBATCH_BCNP:=-p mit_normal_gpu -t 06:00:00 --gres=gpu:h200:1}"
: "${OMEN_SBATCH_BCNP_P5:=-p mit_normal_gpu -t 06:00:00 --gres=gpu:l40s:1}"

MODELS="$BCNP_WORK/experiments/causal_classification/models"
SLURM_DIR="$OMEN_REPO/paper_results_reproduce/slurm"
REPRO_RUN=bcnp_probabilistic_linear_20var_ER20_repro_NH8_NE4_ND4_DM512_DF1024_BS32_NPS200
read -ra BIG <<< "$OMEN_SBATCH_BCNP"
read -ra SMALL <<< "$OMEN_SBATCH_BCNP_P5"

# ---------------------------------------------------------------------------
# 1. Shared training sets
# ---------------------------------------------------------------------------
for corpus in linear_p25 nonlinear_p25 nig_p5_exact; do
    data_dir="$BCNP_WORK/datasets/data/synth_training_data/shared_$corpus"
    mkdir -p "$data_dir"
    for split in train val; do
        ln -sfn "$OMEN_SCRATCH/corpora/$corpus/$split" "$data_dir/$split"
    done
done

# ---------------------------------------------------------------------------
# 2. Submit
# ---------------------------------------------------------------------------
declare -A JOB FINAL

# submit <run name> <final model file> <sbatch args...> -- <training args...>
submit() {
    local name="$1" final="$2"
    shift 2
    local sbatch_args=()
    while [ "$1" != "--" ]; do
        sbatch_args+=("$1")
        shift
    done
    shift
    local job_id
    job_id="$(sbatch --parsable "${sbatch_args[@]}" "$SLURM_DIR/bcnp_train_full.sbatch" \
        --run-name "$name" --n-perm-samples 200 "$@")" || {
        echo "error: submit failed: $name" >&2
        return 1
    }
    JOB[$name]="${job_id%%;*}"
    FINAL[$name]="$final"
    echo "submitted $name as ${JOB[$name]}"
}

submit "$REPRO_RUN" model_1.pt "${BIG[@]}" --
submit bcnp_shared_linear_p25_nps200 model_1.pt "${BIG[@]}" -- \
    --data-file shared_linear_p25 --num-nodes 25 --sample-size-min 10 --sample-size-max 1001
submit bcnp_shared_nonlinear_p25_nps200 model_1.pt "${BIG[@]}" -- \
    --data-file shared_nonlinear_p25 --num-nodes 25 --sample-size-min 10 --sample-size-max 1001
submit bcnp_exact_p5_nps200 model_4.pt "${SMALL[@]}" -- \
    --data-file shared_nig_p5_exact --num-nodes 5 --sample-size-min 10 --sample-size-max 101 \
    --max-epochs 5
mkdir -p "$OMEN_LOGS"
for name in "${!JOB[@]}"; do
    echo "$name ${JOB[$name]}"
done > "$OMEN_LOGS/bcnp_train_all_jobs.txt"

# ---------------------------------------------------------------------------
# 3. Wait and collect
# ---------------------------------------------------------------------------
STATUS=0
for name in "${!JOB[@]}"; do
    bash "$SLURM_DIR/wait_job.sh" "${JOB[$name]}"
    run_dir="$OMEN_WORK/results/meta_train/bcnp/$name"
    mkdir -p "$run_dir"
    cp "$MODELS/$name/config.json" "$MODELS/$name/train_bcnp_manifest.json" \
        "$MODELS/$name"/model_*.pt "$run_dir/" 2>/dev/null
    (cd "$MODELS/$name" && sha256sum model_*.pt > "$run_dir/models.sha256") 2>/dev/null
    if [ -f "$run_dir/${FINAL[$name]}" ] \
            && (cd "$run_dir" && sha256sum -c --quiet models.sha256); then
        echo "$name OK"
        touch "$run_dir/DONE"
    else
        echo "$name MISSING ${FINAL[$name]}"
        STATUS=1
    fi
done
exit "$STATUS"
