#!/usr/bin/env python
"""
Median inference times of the cost table
========================================

Reads the timing run of ``timing_array.sbatch`` over the cell list
``timing_p25_medians.txt`` (each method alone on one L40S GPU, four search
datasets per condition at m = 25 and N = 1000, with the configuration selected
for the group) and writes the cost table with the median wall time of each
method and condition. It also prints the four times of every cell and the
largest ratio of the slowest to the fastest of them.

Usage:
    python scripts/cost_table_medians.py --work $OMEN_WORK \\
        --list benchmark/cell_lists/timing_p25_medians.txt \\
        --json results/analysis/cost_medians.json --tex tables/revised/cost.tex

Author: Shrenik Zinage
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

ORDER = ["omen", "bcnp", "avici", "svidag", "bayesdag", "dds", "bcd", "dibs"]
NAMES = {"omen": "\\texttt{OMEN}", "bcnp": "\\texttt{BCNP}", "avici": "\\texttt{AVICI}",
         "svidag": "\\texttt{SVI-DAG}", "bayesdag": "\\texttt{BayesDAG}", "dds": "\\texttt{DDS}",
         "bcd": "\\texttt{BCD Nets}", "dibs": "\\texttt{DiBS}"}
CONDS = ["lin_er_p25", "nl_er_p25"]


def read_times(work, cell_list, stage_dir="timing"):
    """
    Collects the wall time of every line of the cell list.

    Args:
        work: Timing workspace
        cell_list: Cell list, one "method stage condition n config rep" per line
        stage_dir: Results directory of the timing run (the list's stage is the
            split the datasets come from)

    Returns:
        Dict (method, condition) -> list of (rep, wall_s, device)
    """
    times = {}
    for line in Path(cell_list).read_text().split("\n"):
        if not line.strip():
            continue
        method, stage, cond, n, cfg, rep = line.split()
        path = Path(work) / "results/bench" / stage_dir / method / cond / f"n{n}" / f"cfg{cfg}" / f"rep{rep}.json"
        if not path.exists():
            raise SystemExit(f"missing result: {path}")
        rec = json.loads(path.read_text())
        info = rec.get("info", {})
        wall = rec.get("metrics", {}).get("wall_s", info.get("wall_s"))
        times.setdefault((method, cond), []).append((int(rep), float(wall), info.get("device_kind")))
    return times


def fmt(x):
    """Rounds a time in seconds as the table shows it."""
    return f"{x:.0f}"


def main():
    """Writes the JSON summary and the LaTeX table."""
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--list", required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--tex", required=True)
    args = ap.parse_args()

    times = read_times(args.work, args.list)
    devices = {d for v in times.values() for _, _, d in v}
    if len(devices) != 1:
        raise SystemExit(f"mixed devices: {devices}")
    summary = {}
    for (method, cond), v in sorted(times.items()):
        walls = [w for _, w, _ in v]
        summary[f"{method}/{cond}"] = {"reps": [r for r, _, _ in v], "wall_s": walls,
                                       "median": statistics.median(walls),
                                       "min": min(walls), "max": max(walls)}
        print(f"{method:9s} {cond:11s} median {statistics.median(walls):8.1f}  "
              f"times {[round(w, 1) for w in walls]}  max/min {max(walls) / min(walls):.2f}")
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps({"device": devices.pop(), "cells": summary}, indent=2))

    med = {(m, c): summary[f"{m}/{c}"]["median"] for m in ORDER for c in CONDS}
    best = {c: min(ORDER, key=lambda m: round(med[(m, c)])) for c in CONDS}
    rows = []
    for m in ORDER:
        cells = []
        for c in CONDS:
            v = fmt(med[(m, c)])
            cells.append(f"\\textbf{{{v}}}" if m == best[c] else v)
        rows.append(f"{NAMES[m]} & " + " & ".join(cells) + " \\\\")
    tex = [
        "\\begin{wraptable}[10]{r}{0.25\\textwidth}",
        "\\vspace{-2.2em}",
        "\\centering",
        "{\\let\\normalsize\\scriptsize",
        "\\caption{\\scriptsize Wall time (s) per dataset at \\(m=25\\) and \\(N=1000\\), from standardized data to \\(N_e=1000\\) graph samples on one L40S GPU, "
        "\\rev{as the median over four datasets}. Fastest in \\textbf{bold}}",
        "\\label{tab:cost}}",
        "\\begingroup",
        "\\def\\omentablescale{0.7}",
        "\\normalsize",
        "\\setlength{\\tabcolsep}{1.5pt}",
        "\\renewcommand{\\arraystretch}{1.12}",
        "\\makebox[\\linewidth][c]{%",
        "\\scalebox{\\omentablescale}{%",
        "\\color{blue}",
        "\\begin{tabular}{@{}lrr@{}}",
        "\\toprule",
        " & Linear $\\downarrow$ & Nonlinear $\\downarrow$ \\\\",
        "\\midrule",
        *rows,
        "\\bottomrule",
        "\\end{tabular}",
        "}% end \\scalebox",
        "}% end \\makebox",
        "\\endgroup",
        "\\vspace{5em}",
        "\\end{wraptable}",
    ]
    Path(args.tex).parent.mkdir(parents=True, exist_ok=True)
    Path(args.tex).write_text("\n".join(tex) + "\n")
    print(f"wrote {args.tex}")


if __name__ == "__main__":
    main()
