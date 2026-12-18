#!/usr/bin/env python
"""
Appendix table of AVICI on the enumerable benchmark
===================================================

AVICI is meta-trained twice on the 5-variable benchmark: on standardized
data (its own default, and BCNP's) and on raw data (as OMEN).  This script
writes the LaTeX table that reports both models next to OMEN and BCNP: the
total variation of 20,000 samples to the exact posterior over DAGs and over
equivalence classes, the mean absolute error of the edge marginals over the
20 ordered pairs, and, for AVICI, the probability that the factorized q(G)
puts on cyclic graphs (OMEN and BCNP sample DAGs by construction).

Usage
-----
    python avici_exact_table.py --stage final --out paper/tables/avici_exact.tex

Every value is mean and standard error over the 50 evaluation datasets.

Author: Shrenik Zinage
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paths import WORK  # noqa: E402

# (result-file stem, row label) in table order.
ROWS = [("omen_full", r"\texttt{OMEN}"), ("bcnp", r"\texttt{BCNP}"),
        ("avici", r"\texttt{AVICI}, standardized"),
        ("avici_raw", r"\texttt{AVICI}, unstandardized")]
SAMPLE_SIZES = (20, 100)


def cell(v, dec: int = 3) -> str:
    return rf"\omenscore{{{v['mean']:.{dec}f}}}{{{v['se']:.{dec}f}}}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default="final")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    stage = WORK / "results/exact" / args.stage
    body = []
    for k, n in enumerate(SAMPLE_SIZES):
        if k:
            body.append(r"\midrule")
        body.append(rf"\multicolumn{{5}}{{@{{}}l}}{{\textbf{{({'ab'[k]}) $N={n}$}}}} \\")
        for stem, label in ROWS:
            s = json.loads((stage / f"{stem}_n{n}.json").read_text())["summary"]
            m = s["sampled"]
            if "raw" in s and "acyclic_mass" in s["raw"]:
                a = s["raw"]["acyclic_mass"]
                cyc = cell({"mean": 1.0 - a["mean"], "se": a["se"]})
            else:
                cyc = "$0$"
            body.append(f"{label} & {cell(m['tv_dag'])} & {cell(m['tv_mec'])} & "
                        f"{cell(m['edge_mae'])} & {cyc} \\\\")
    tex = "\n".join([
        r"\begin{table}[h]",
        r"\centering",
        r"\small",
        r"\caption{\small Enumerable benchmark (\(m=5\), 20,000 samples, 50 datasets per \(N\)), "
        r"with both \texttt{AVICI} models. Total variation (\(\downarrow\)) to the exact posterior "
        r"over DAGs and over MECs, absolute error (\(\downarrow\)) of the edge marginals averaged "
        r"over the 20 ordered pairs, and the probability that \(q_\phi\) assigns to cyclic graphs, "
        r"which \omen{} and \texttt{BCNP} exclude by construction. Mean \(\pm\) standard error over "
        r"the 50 datasets.}",
        r"\label{tab:avici-exact}",
        r"\begin{tabular}{@{}l*{4}{c}@{}}",
        r"\toprule",
        r"Model & TV (DAG) & TV (MEC) & Edge error & Cyclic mass \\",
        r"\midrule",
        *body,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ])
    out = Path(args.out)
    out.write_text(tex)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
