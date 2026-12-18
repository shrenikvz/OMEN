#!/usr/bin/env python
"""
Empty-graph reference row for the Sachs table
=============================================

We score the empty graph (S identical all-zero samples) with the benchmark's
scoring code on the Sachs evaluation partitions.  The row shows what a method
that predicts no edge at all would obtain, as a reference for the Sachs table.

Usage
-----
    python empty_graph_reference.py --splits 2 3 4 5 6 7 8 9 \\
        --out results/analysis/sachs_empty_graph.json

Outputs
-------
    <out>   -- {"rows": one entry per partition with its metrics,
               "summary": {metric: {"mean", "se"}}}

Author: Shrenik Zinage
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

# ---------------------------------------------------------------------------
# Path plumbing: paper_results_reproduce/ holds paths.py and the fair package;
# other_algorithms/codes_jax/svidag holds the SVI-DAG baseline, which the fair
# package registers.
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paths import REPO  # noqa: E402

sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "other_algorithms" / "codes_jax" / "svidag"))

from fair.cells import sachs_cell  # noqa: E402
from fair.score import score  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# Metrics printed to the console after the file is written.
PRINTED = ("repo_dag_Brier", "repo_dag_E_SHD", "repo_dag_E_F1", "repo_dag_AUROC", "edge_lp")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    """Parses the command line and writes the empty-graph reference row."""
    parser = argparse.ArgumentParser(
        description="Score the empty graph on the Sachs evaluation partitions.")
    parser.add_argument("--splits", nargs="+", type=int, required=True)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    rows: List[Dict[str, Any]] = []
    for split in args.splits:
        cell = sachs_cell(split)
        num_nodes = cell.true_adj.shape[0]
        empty = np.zeros((args.samples, num_nodes, num_nodes), np.uint8)   # [S, d, d]
        metrics = score(empty, "i_to_j", cell.true_adj, cell.true_cpdag)
        rows.append({"split": split, "n": int(cell.n),
                     "metrics": {key: float(value) for key, value in metrics.items()}})

    summary: Dict[str, Dict[str, Any]] = {}
    for key in rows[0]["metrics"].keys():
        values = np.array([row["metrics"][key] for row in rows])
        se = float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else None
        summary[key] = {"mean": float(values.mean()), "se": se}

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps({"rows": rows, "summary": summary}, indent=2))
    os.replace(tmp, out)
    print(json.dumps({key: summary[key] for key in PRINTED if key in summary}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
