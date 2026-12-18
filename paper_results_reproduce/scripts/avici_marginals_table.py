#!/usr/bin/env python
"""
Appendix table of AVICI's acyclic rate and unconditioned marginals at m = 25
============================================================================

For the in-distribution conditions (linear and nonlinear ER graphs with
m = 25), this script writes the LaTeX table that reports, at each sample
size, the fraction of AVICI's draws from q(G) that are acyclic and the Brier
score (DAG level) of two edge-probability estimates: AVICI's marginals theta
before the cyclic draws are discarded, and the edge frequencies of the 1000
acyclic samples that the benchmark scores.  The values come from
``avici_raw_metrics.py``.

Usage
-----
    python avici_marginals_table.py --metrics results/analysis/avici_raw_metrics.json \\
        --out paper/tables/avici_marginals.tex

Every value is mean and standard error over the five evaluation datasets.

Author: Shrenik Zinage
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CONDITIONS = [("lin_er_p25", "Linear"), ("nl_er_p25", "Nonlinear")]
SAMPLE_SIZES = ["10", "32", "100", "316", "1000", "3162", "10000"]
N_LABEL = {"10": "10", "32": "32", "100": "100", "316": "316", "1000": "1{,}000",
           "3162": "3{,}162", "10000": "10{,}000"}


def cell(v, dec: int) -> str:
    return rf"\omenscore{{{v['mean']:.{dec}f}}}{{{v['se']:.{dec}f}}}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cells = {(c["condition"], str(c["n"])): c["metrics"]
             for c in json.loads(Path(args.metrics).read_text())["cells"]}
    body = []
    for n in SAMPLE_SIZES:
        row = [f"${N_LABEL[n]}$"]
        for cond, _ in CONDITIONS:
            m = cells[(cond, n)]
            row += [cell(m["acyclic_rate"], 2), cell(m["raw_dag_Brier"], 4),
                    cell(m["repo_dag_Brier"], 4)]
        body.append(" & ".join(row) + r" \\")
    tex = "\n".join([
        r"\begin{table}[h]",
        r"\centering",
        r"\small",
        r"\caption{\small \texttt{AVICI} on ER graphs with \(m=25\): the fraction of draws from "
        r"\(q_\phi\) that are acyclic, and the Brier score (\(\downarrow\), DAG level) of its edge "
        r"marginals \(\theta\) before the cyclic draws are discarded and of the 1,000 acyclic "
        r"samples that \cref{sec:results} scores. Mean \(\pm\) standard error over five "
        r"evaluation datasets.}",
        r"\label{tab:avici-raw}",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{}r*{6}{c}@{}}",
        r"\toprule",
        r" & \multicolumn{3}{c}{" + CONDITIONS[0][1] + r"} & \multicolumn{3}{c}{"
        + CONDITIONS[1][1] + r"} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"$N$ & Acyclic & Brier, \(\theta\) & Brier, samples & Acyclic & Brier, \(\theta\) "
        r"& Brier, samples \\",
        r"\midrule",
        *body,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ])
    Path(args.out).write_text(tex)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
