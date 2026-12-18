#!/usr/bin/env bash
#SBATCH --job-name=omen-lean-check
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:00:00
# ===========================================================================
# lean_check.sbatch -- build modules of the Lean project.
#
#     sbatch lean_check.sbatch [Module.Name ...]
#     sbatch lean_check.sbatch OmenProofs
#     sbatch lean_check.sbatch OmenProofs.Acyclic OmenProofs.Objective
#
# Without arguments the root module OmenProofs is built, and with it all
# three proof files.  The job exits with a nonzero status if any build fails.
#
# Needs elan (the Lean toolchain manager) in $HOME/.elan.  The project is
# $LEAN_PROJECT, by default paper_results_reproduce/lean/OmenProofs.  The
# first build downloads and unpacks the prebuilt Mathlib, which takes most of
# the time limit; later builds need a few minutes.
# Site options (partition, account) go on the sbatch command line.
# ===========================================================================
export PATH="$HOME/.elan/bin:$PATH"
: "${OMEN_REPO:?source paper_results_reproduce/env.sh before submitting}"
cd "${LEAN_PROJECT:-$OMEN_REPO/paper_results_reproduce/lean/OmenProofs}" || exit 1
[ -d .lake/packages/mathlib ] || lake exe cache get || exit 1

[ "$#" -gt 0 ] || set -- OmenProofs
STATUS=0
for lean_module in "$@"; do
    echo "=== $lean_module"
    # Progress lines are dropped; warnings and errors are kept.
    lake build "$lean_module" 2>&1 | grep -v "^✔\|^⣿\|^info: \[" | head -150
    RC="${PIPESTATUS[0]}"
    echo "=== $lean_module: lake build exit status $RC"
    [ "$RC" -eq 0 ] || STATUS=1
done
exit "$STATUS"
