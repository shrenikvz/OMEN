#!/usr/bin/env python
"""
Merge aggregated summaries into one
===================================

The five per-dataset baselines and OMEN ran as one experiment and BCNP as a
second one on the same datasets, so each has its own summary from
``aggregate.py``.  We join their cells into one summary for the tables and
figures.  A (method, condition, N, configuration) cell may appear in only one
input.  The SHA-256 of every input is recorded under ``merged_from``.

Usage
-----
    python merge_summaries.py \\
        --inputs results/analysis/final_p25_summary.json \\
                 results/analysis/final_p25bcnp_summary.json \\
                 results/analysis/final_p25avici_summary.json \\
        --out results/analysis/final_p25_with_bcnp_avici.json

    Paths are relative to the workspace ($OMEN_WORK).

Outputs
-------
    <out>   -- {"stage", "merged_from", "totals", "cells"}

Author: Shrenik Zinage
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

# ---------------------------------------------------------------------------
# Path plumbing: paper_results_reproduce/ holds paths.py.
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paths import WORK  # noqa: E402


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    """Parses the command line and writes the merged summary."""
    parser = argparse.ArgumentParser(description="Merge aggregated summaries into one.")
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    cells: List[Dict] = []
    seen: Set[Tuple] = set()
    totals: Dict[str, Any] = {}
    for name in args.inputs:
        with open(WORK / name) as fh:
            summary = json.load(fh)
        for cell in summary["cells"]:
            key = (cell["method"], cell["condition"], cell["n"], cell["config"])
            if key in seen:
                raise SystemExit(f"cell {key} appears in more than one input")
            seen.add(key)
            cells.append(cell)
        # Counts add up; the scored fraction is recomputed below
        for status, count in summary["totals"].items():
            if status != "scored_fraction":
                totals[status] = totals.get(status, 0) + count
    totals["scored_fraction"] = totals["scored"] / totals["replicates"]

    merged_from = {name: hashlib.sha256((WORK / name).read_bytes()).hexdigest()
                   for name in args.inputs}
    merged = {"stage": "final", "merged_from": merged_from, "totals": totals, "cells": cells}

    out = WORK / args.out
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(merged, indent=2))
    os.replace(tmp, out)
    print(json.dumps(totals))
    return 0


if __name__ == "__main__":
    sys.exit(main())
