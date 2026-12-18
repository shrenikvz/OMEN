#!/usr/bin/env python
"""
Summarize the replicates of one rerun cell
==========================================

One row of the paper does not come from the main benchmark run: DiBS on
nonlinear data at N = 10,000.  With its default acyclicity-penalty slope
(``beta_linear = 1``) DiBS returned no acyclic particle on any of the five
datasets, so the benchmark records those replicates as failed.  The paper's
row is a rerun on the same datasets and seeds with ``beta_linear = 10``
(``config/dibs_beta10_nl_er_p25.json``), stored outside the benchmark tree in
``results/pilot/dibs_beta_scaled/nl_er_p25_n10000/``.

This script reduces the ``rep<r>.json`` files of such a directory to a
one-cell summary in the format of ``aggregate.py`` (same means and standard
errors), which ``make_tables.py --replace-cells`` substitutes for the failed
cell.  The main summary is not changed.

Usage
-----
    python rerun_cell_summary.py \\
        --dir results/pilot/dibs_beta_scaled/nl_er_p25_n10000 \\
        --out results/analysis/dibs_beta10_nl_er_p25_n10000.json

    Paths are relative to the workspace ($OMEN_WORK).

Outputs
-------
    <out>   -- {"stage", "source", "replicate_sha256", "totals", "cells"}

Author: Shrenik Zinage
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

# ---------------------------------------------------------------------------
# Path plumbing: paper_results_reproduce/ holds paths.py; this directory holds
# aggregate.py, whose metric list and mean are reused.
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from aggregate import INFO, METRICS, mean_se, sha256_of  # noqa: E402
from paths import WORK  # noqa: E402


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    """Parses the command line and writes the one-cell summary."""
    parser = argparse.ArgumentParser(
        description="Summarize the replicates of one rerun cell.")
    parser.add_argument("--dir", required=True, help="directory with rep<r>.json files")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    cell_dir = Path(args.dir) if os.path.isabs(args.dir) else WORK / args.dir
    rep_files = sorted((f for f in cell_dir.glob("rep*.json")
                        if re.fullmatch(r"rep\d+\.json", f.name)),
                       key=lambda f: int(f.name[3:-5]))
    if not rep_files:
        raise SystemExit(f"no rep<r>.json in {cell_dir}")

    rows: List[Dict[str, Any]] = []
    identity = set()
    gpus = set()
    for rep_file in rep_files:
        with open(rep_file) as fh:
            record = json.load(fh)
        info = record.get("info", {})
        n = "-" if record["n_requested"] is None else str(record["n_requested"])
        identity.add((record["slug"], record["stage"], record["condition"], n,
                      record["config_index"]))
        row = {key: record["metrics"].get(key) for key in METRICS}
        row.update({key: info.get(key) for key in INFO})
        row["rep"] = str(record["rep"])
        rows.append(row)
        device = info.get("device_kind") or info.get("device")
        if device:
            gpus.add(str(device))
    if len(identity) != 1:
        raise SystemExit(f"{cell_dir} holds replicates of several cells: {sorted(identity)}")
    slug, stage, condition, n, config_index = identity.pop()

    cell = {"method": slug, "condition": condition, "n": n, "config": config_index,
            "status": {"scored": len(rows)},
            "metrics": {key: mean_se([row.get(key) for row in rows]) for key in METRICS + INFO},
            "gpus": sorted(gpus), "reps": sorted(row["rep"] for row in rows)}
    totals = {"scored": len(rows), "failed": 0, "timeout": 0, "missing": 0,
              "replicates": len(rows), "scored_fraction": 1.0}
    summary = {"stage": stage,
               "source": str(cell_dir.resolve().relative_to(WORK.resolve()))
               if cell_dir.resolve().is_relative_to(WORK.resolve()) else str(cell_dir),
               "replicate_sha256": {f.name: sha256_of(f) for f in rep_files},
               "totals": totals, "cells": [cell]}

    out = Path(args.out) if os.path.isabs(args.out) else WORK / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(summary, indent=2))
    os.replace(tmp, out)
    brier = cell["metrics"]["repo_dag_Brier"]
    print(f"wrote {out}: {slug} {condition} n={n}, {len(rows)} replicates, "
          f"repo_dag_Brier {brier['mean']:.4f} +- {brier['se']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
