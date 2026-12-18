#!/usr/bin/env python
"""
LaTeX table of exact divergences and importance reweighting (m = 5)
===================================================================

Reads the summary written by ``exact_reweight.py --summarize`` and writes the
table of the enumerable benchmark that reports, for OMEN and the unstandardized
AVICI at N = 20 and N = 100:

  - the total variation of 20,000 samples and of the exact model distribution,
    and the exact KL divergence from the exact posterior over DAGs;
  - for OMEN, the KL divergence over orders and DAGs and the slack of the
    bound of Eq. 11 (their difference);
  - after self-normalized importance reweighting of the 20,000 samples: the
    total variation over DAGs and MECs, the edge error, the effective sample
    size and the error of the log evidence;
  - the total variation of the product of the exact edge marginals restricted
    to DAGs (a model with exact marginals and independent edges).

Usage:
    python scripts/exact_reweight_table.py \\
        --summary results/analysis/exact_reweight_summary.json --out tables/revised/exact_reweight.tex

Author: Shrenik Zinage
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SIZES = (20, 100)
METHODS = ("omen", "avici")


def cell(summary, key, digits=3, scale=1.0):
    """Mean and standard error of one field as an \\omenscore cell, or a dash."""
    if summary is None or key not in summary:
        return "--"
    m, se = summary[key]["mean"] * scale, summary[key]["se"] * scale
    return f"\\omenscore{{{m:.{digits}f}}}{{{se:.{digits}f}}}"


def main():
    """Writes the table."""
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    data = json.loads(Path(args.summary).read_text())

    def get(method, n):
        rec = data.get(f"{method}_n{n}")
        if rec is None or rec["num_datasets"] != 50:
            raise SystemExit(f"{method} n={n}: missing or incomplete")
        return rec["summary"]

    S = {(m, n): get(m, n) for m in METHODS for n in SIZES}
    # Slack of Eq. 11: KL over (order, DAG) minus KL over DAGs, per dataset
    for n in SIZES:
        if "slack" not in S[("omen", n)]:
            raise SystemExit("slack missing")

    def row(label, key, digits=3, scale=1.0, omen_only=False):
        cells = []
        for n in SIZES:
            for m in METHODS:
                cells.append("--" if (omen_only and m != "omen") else cell(S[(m, n)], key, digits, scale))
        return f"{label} & " + " & ".join(cells) + " \\\\"

    indep = " & ".join(f"\\multicolumn{{2}}{{c}}{{{cell(S[('omen', n)], 'indep.tv_dag')}}}" for n in SIZES)
    lines = [
        "\\begin{table}[h]",
        "\\centering",
        "\\small",
        "\\color{blue}",
        "\\caption{\\small Exact divergences and importance reweighting on the enumerable benchmark (\\(m=5\\), 50 datasets per \\(N\\)), as mean \\(\\pm\\) standard error. "
        "The first rows compare the distribution \\(q\\) of each model over DAGs with the exact posterior \\(p\\), from 20,000 samples and exactly, by summing the joint probabilities of \\omen{} over the orders of each DAG and by conditioning \\texttt{AVICI} on acyclicity. "
        "For \\omen{}, the KL divergence over orders and DAGs bounds the one over DAGs (Eq.~\\ref{eq:bound}), and the slack is their difference. "
        "The middle rows reweight the 20,000 samples with self-normalized importance weights toward \\(p\\), from the exact joint probability of each sample. "
        "For \\omen{}, these are a fresh draw of 20,000 samples, so the first row differs from \\cref{fig:exact} by Monte Carlo error; for \\texttt{AVICI}, they are the samples of \\cref{fig:exact}. "
        "The effective sample size (ESS) is a fraction of the 20,000 samples, and the last of these rows is the error of the resulting estimate of \\(\\log p(\\D)\\). "
        "The last row is a model with the exact edge marginals and independent edges, restricted to DAGs. "
        "\\texttt{BCNP} has no tractable density and cannot be evaluated or reweighted in this way. "
        "Exact posterior samples give a total variation of 0.091 and 0.044 (\\cref{fig:exact}).}",
        "\\label{tab:exact-reweight}",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabular}{@{}l*{4}{c}@{}}",
        "\\toprule",
        " & \\multicolumn{2}{c}{\\(N=20\\)} & \\multicolumn{2}{c}{\\(N=100\\)} \\\\",
        "\\cmidrule(lr){2-3}\\cmidrule(l){4-5}",
        " & \\texttt{OMEN} & \\texttt{AVICI} & \\texttt{OMEN} & \\texttt{AVICI} \\\\",
        "\\midrule",
        row("TV over DAGs, 20,000 samples", "sampled.tv_dag"),
        row("TV over DAGs, exact \\(q\\)", "exact.tv_dag"),
        row("KL\\((p\\,\\|\\,q)\\) over DAGs", "exact.kl_p_q"),
        row("KL\\((p\\,\\|\\,q)\\) over orders and DAGs", "kl_joint", omen_only=True),
        row("Slack of Eq.~\\ref{eq:bound}", "slack", omen_only=True),
        "\\midrule",
        "\\multicolumn{5}{@{}l}{\\textit{After importance reweighting of the 20,000 samples}} \\\\",
        row("TV over DAGs", "reweighted.tv_dag"),
        row("TV over MECs", "reweighted.tv_mec"),
        row("Edge error", "reweighted.edge_mae", digits=4),
        row("ESS fraction", "reweighted.ess_frac"),
        row("Error of \\(\\log p(\\D)\\)", "reweighted.log_evidence_error"),
        "\\midrule",
        f"Exact marginals, independent edges & {indep} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out}")
    for n in SIZES:
        for m in METHODS:
            s = S[(m, n)]
            print(m, n, {k: round(s[k]["mean"], 4) for k in sorted(s) if not k.startswith("sampler")})


if __name__ == "__main__":
    main()
