#!/usr/bin/env python
"""
SynTReN table of the paper (decision D-030)
===========================================

Reads the ten ``rep<i>.json`` of every method's SynTReN cell and writes the paper
table in the style of ``sachs.tex``: mean and standard error over the ten
datasets, DAG metrics, the best mean of each metric (as printed) in bold.
Nothing is typed by hand; the first lines of the output name every cell
directory and the SHA-256 of its replicate files.

With ``--facts`` we also write the numbers that the paper's text quotes next
to the table: the mean number of edges of the true graphs and of each
method's samples, and on how many of the ten datasets OMEN is better than
BCNP in each metric.

Usage
-----
    python syntren_table.py --out paper/tables/syntren.tex \\
        [--selected config/selected_configs_p25.json] \\
        [--facts results/analysis/syntren_text_numbers.json]

    Replicates are read from
    $OMEN_WORK/results/bench/final/<slug>/syntren/nsplit/cfg<k>/rep<i>.json
    with k the configuration selected for the nonlinear p = 25 group, and
    summarised with ``fair.run_cell.summarize`` (mean, standard error).

Outputs
-------
    <out>     -- a .tex file with one table environment
    <facts>   -- {"mean_true_edges", "mean_sample_edges": {method: value},
                 "omen_better_than_bcnp": {metric: number of datasets},
                 "num_datasets"}

Author: Shrenik Zinage
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import CONFIG, WORK  # noqa: E402

# Row order and labels of the paper tables.
ROWS = [("omen", r"\texttt{OMEN}"), ("bcnp", r"\texttt{BCNP}"), ("avici", r"\texttt{AVICI}"),
        ("svidag", r"\texttt{SVI-DAG}"), ("bayesdag", r"\texttt{BayesDAG}"),
        ("dds", r"\texttt{DDS}"), ("bcd", r"\texttt{BCD} Nets"), ("dibs", r"\texttt{DiBS}")]
# (summary key, decimals, lower is better)
METRICS = [("repo_dag_Brier", 4, True), ("repo_dag_E_SHD", 1, True),
           ("repo_dag_E_F1", 3, False), ("repo_dag_AUROC", 3, False),
           ("edge_lp", 1, False)]
GROUP = "nl_p25"
N_DATASETS = 10


def cell_value(metrics: Dict, key: str, decimals: int, bold: bool) -> str:
    """Formats one mean and standard error with the paper's macros."""
    m = metrics.get(key) or {}
    if m.get("mean") is None:
        return "--"
    macro = r"\omenbold" if bold else r"\omenscore"
    return f"{macro}{{{m['mean']:.{decimals}f}}}{{{(m.get('se') or 0.0):.{decimals}f}}}"


def main() -> int:
    """Parses the command line and writes the table."""
    parser = argparse.ArgumentParser(description="SynTReN table from stored summaries.")
    parser.add_argument("--out", required=True)
    parser.add_argument("--selected", default=str(CONFIG / "selected_configs_p25.json"))
    parser.add_argument("--facts", default=None,
                        help="JSON file for the numbers quoted in the paper's text")
    args = parser.parse_args()

    with open(args.selected) as fh:
        sel = json.load(fh)
    sel = sel.get("selected", sel)

    from fair.run_cell import summarize
    summaries: List[Optional[Dict]] = []
    sources: List[str] = []
    records: Dict[str, Dict[int, Dict]] = {}       # method -> dataset -> metrics
    for slug, _label in ROWS:
        k = sel.get(slug, {}).get(GROUP, 0)
        cell_dir = WORK / "results" / "bench" / "final" / slug / "syntren" / "nsplit" / f"cfg{k}"
        paths = [cell_dir / f"rep{i}.json" for i in range(1, N_DATASETS + 1)]
        present = [p for p in paths if p.exists()]
        if not present:
            summaries.append(None)
            sources.append(f"% {slug}: no replicate in {cell_dir.relative_to(WORK)}")
            continue
        digest = hashlib.sha256(b"".join(p.read_bytes() for p in present)).hexdigest()[:16]
        reps = [json.loads(p.read_text()) for p in present]
        records[slug] = {int(r["rep"]): r["metrics"] for r in reps}
        summaries.append(summarize(reps))
        sources.append(f"% {slug}: {cell_dir.relative_to(WORK)}/rep1-{N_DATASETS}.json, "
                       f"{len(present)}/{N_DATASETS} scored (sha256 of the files {digest})")

    # Best mean of each metric as printed
    best: Dict[str, float] = {}
    for key, dec, lower in METRICS:
        vals = [round(s[key]["mean"], dec) for s in summaries
                if s and (s.get(key) or {}).get("mean") is not None]
        if vals:
            best[key] = min(vals) if lower else max(vals)

    lines = sources + [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{\small Performance on the SynTReN data as mean and standard error over the",
        r"10 datasets of \citet{lachapelle2019gradient} with DAG metrics. Best result per metric in \textbf{bold}.",
        r"$\downarrow$: lower is better; $\uparrow$: higher is better.}",
        r"\label{tab:syntren}",
        r"\begingroup",
        r"\def\omentablescale{0.8}",
        r"\normalsize",
        r"\setlength{\tabcolsep}{1.5pt}",
        r"\renewcommand{\arraystretch}{1.12}",
        r"\makebox[\textwidth][c]{%",
        r"\scalebox{\omentablescale}{%",
        r"\begin{tabular}{@{}l*{5}{c}@{}}",
        r"\toprule",
        r"Method",
        r"& Brier $\downarrow$ & E-SHD $\downarrow$ & E-F1 $\uparrow$",
        r"& AUROC $\uparrow$ & Edge log-prob $\uparrow$ \\",
        r"\midrule",
    ]
    for (slug, label), s in zip(ROWS, summaries):
        if s is None:
            lines += [label, r"& -- & -- & -- \\", r"& -- & -- \\"]
            continue
        cells = [cell_value(s, key, dec,
                            key in best and (s.get(key) or {}).get("mean") is not None
                            and round(s[key]["mean"], dec) == best[key])
                 for key, dec, _ in METRICS]
        lines += [label, "& " + " & ".join(cells[:3]), "& " + " & ".join(cells[3:]) + r" \\"]
    lines += [r"\bottomrule", r"\end{tabular}%", r"}% end \scalebox", r"}% end \makebox",
              r"\endgroup", r"\end{table}"]
    Path(args.out).write_text("\n".join(lines) + "\n")

    # Numbers of the paper's text
    if args.facts and "omen" in records and "bcnp" in records:
        def mean(values: List[float]) -> float:
            return float(sum(values) / len(values))

        shared = sorted(set(records["omen"]) & set(records["bcnp"]))
        better = {}
        for key, _dec, lower in METRICS:
            pairs = [(records["omen"][i][key], records["bcnp"][i][key]) for i in shared]
            better[key] = sum((a < b) if lower else (a > b) for a, b in pairs)
        facts = {
            "num_datasets": len(shared),
            "mean_true_edges": mean([m["true_edges"] for m in records["omen"].values()]),
            "mean_sample_edges": {slug: mean([m["mean_edges"] for m in reps.values()])
                                  for slug, reps in records.items()},
            "omen_better_than_bcnp": better,
        }
        Path(args.facts).parent.mkdir(parents=True, exist_ok=True)
        Path(args.facts).write_text(json.dumps(facts, indent=2) + "\n")
        print(f"{args.facts}: true graphs {facts['mean_true_edges']:.1f} edges; samples "
              + ", ".join(f"{slug} {value:.1f}"
                          for slug, value in facts["mean_sample_edges"].items()))
    print(f"{args.out}: {sum(s is not None for s in summaries)}/{len(ROWS)} methods")
    return 0


if __name__ == "__main__":
    sys.exit(main())
