#!/usr/bin/env bash
#SBATCH --job-name=omen-pytest
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
# ===========================================================================
# pytest_cpu.sbatch -- run pytest on a CPU node.
#
#     sbatch pytest_cpu.sbatch <junit xml output> [pytest arguments]
#
# Site options (partition, account) go on the sbatch command line.
# ===========================================================================
set -uo pipefail
# shellcheck disable=SC1090,SC1091
: "${OMEN_REPO:?source paper_results_reproduce/env.sh before submitting}"
. "$OMEN_REPO/paper_results_reproduce/env.sh"

JUNIT_XML="$1"
shift
cd "$OMEN_REPO" || exit 1
export JAX_PLATFORMS=cpu
"$OMEN_PY" -m pytest -q --junitxml="$JUNIT_XML" "$@"
