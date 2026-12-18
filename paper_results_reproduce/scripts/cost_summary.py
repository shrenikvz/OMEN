#!/usr/bin/env python
"""
Summarize the timing run of the cost table
==========================================

The timing run (``run_timing.sh``) runs one replicate per method and condition
alone on one GPU.  For each line of its cell list we record the wall time of
that replicate together with its status and GPU type.

Usage
-----
    python cost_summary.py --list benchmark/cell_lists/timing_p25.txt \\
        benchmark/cell_lists/timing_p25avici.txt --out results/analysis/cost_summary.json

    Several lists are read in the order given (AVICI was timed after the
    other methods, with its own list).

    Run from the workspace ($OMEN_WORK), or give absolute paths.

Outputs
-------
    <out>   -- {"totals", "rows"}; one row per line of the lists with "method",
               "condition", "n", "config", "rep", "exit", "status" and, for a
               scored replicate, "wall_s", "fit_s", "device_kind".

Author: Shrenik Zinage
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

# ---------------------------------------------------------------------------
# Path plumbing: paper_results_reproduce/ holds paths.py.
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paths import WORK  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
TIMEOUT_EXIT = 124          # Exit code of `timeout` when the cap is reached.


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    """Parses the command line and writes the cost summary."""
    parser = argparse.ArgumentParser(description="Summarize the timing run of the cost table.")
    parser.add_argument("--list", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    rows: List[Dict[str, Any]] = []
    totals: Dict[str, Any] = {"scored": 0, "failed": 0, "timeout": 0, "missing": 0}
    lines: List[str] = []
    for cell_list in args.list:
        with open(cell_list) as fh:
            lines += [line for line in fh if line.strip()]

    for line in lines:
        slug, _stage, condition, n, config, rep = line.split()
        cell_dir = WORK / "results/bench/timing" / slug / condition / f"n{n}" / f"cfg{config}"
        rep_file, exit_file = cell_dir / f"rep{rep}.json", cell_dir / f"rep{rep}.exit"
        exit_code = int(exit_file.read_text().strip()) if exit_file.exists() else None
        row: Dict[str, Any] = {"method": slug, "condition": condition, "n": int(n),
                               "config": int(config), "rep": rep, "exit": exit_code}
        if rep_file.exists():
            with open(rep_file) as fh:
                record = json.load(fh)
            info = record.get("info", {})
            row.update(status="scored",
                       wall_s=record["metrics"].get("wall_s", info.get("wall_s")),
                       fit_s=record["metrics"].get("fit_s", info.get("fit_s")),
                       device_kind=info.get("device_kind"))
        elif exit_code == TIMEOUT_EXIT:
            row["status"] = "timeout"
        else:
            row["status"] = "missing" if exit_code is None else "failed"
        totals[row["status"]] += 1
        rows.append(row)

    totals["replicates"] = len(rows)
    totals["scored_fraction"] = totals["scored"] / len(rows) if rows else 0.0

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps({"totals": totals, "rows": rows}, indent=2))
    os.replace(tmp, out)
    print(json.dumps(totals))
    return 0


if __name__ == "__main__":
    sys.exit(main())
