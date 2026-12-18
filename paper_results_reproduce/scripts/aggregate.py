#!/usr/bin/env python
"""
Aggregate benchmark replicates into per-cell summaries
======================================================

We read the index files that ``index_cells.py`` writes after each array run
and reduce the replicates of every cell (method, condition, N, configuration)
to a mean and a standard error per metric, with the count of replicates per
status.  Only indexed replicates are summarized, and a replicate file whose
SHA-256 no longer equals the one in the index stops the script.

A replicate can be listed in several index files: the first run, the rerun of
replicates lost to infrastructure (``*_retry*``, or ``*_infra*`` for a rerun
made by hand) and the rerun of replicates killed by a memory limit
(``*_oom*``).  It takes its status from the latest
run.  The index files are therefore read in the order the runs happened:

    * patterns are taken in the order given on the command line;
    * the files matched by one pattern are ordered first run, then retry, then
      out-of-memory rerun (decided by the file name), then by name.

This order does not depend on file modification times, so a workspace
extracted from an archive or copied to another machine aggregates to the same
numbers.

Sums go through ``floatsum.psum`` so that the means are bit-identical under
Python 3.11 and 3.12.

Usage
-----
    python aggregate.py --stage final \\
        --index "results/bench/index/final_p25_*.json" \\
        --out results/analysis/final_p25_summary.json

    A relative --index pattern is resolved against the workspace ($OMEN_WORK);
    a relative --out is resolved against the current directory.

Outputs
-------
    <out>   -- {"stage", "index_files", "index_sha256", "totals", "cells"};
               each cell holds "method", "condition", "n", "config",
               "status", "metrics" ({mean, se, n} per metric), "gpus", "reps".

Author: Shrenik Zinage
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Path plumbing: paper_results_reproduce/ holds paths.py and floatsum.py.
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from floatsum import psum  # noqa: E402  (Python 3.12's sum(), on any Python 3)
from paths import WORK  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# Metrics read from rep<r>.json["metrics"].
METRICS = ["repo_dag_E_SHD", "repo_dag_E_F1", "repo_dag_Brier", "repo_dag_AUROC",
           "repo_cpdag_E_SHD", "repo_cpdag_E_F1", "repo_cpdag_Brier", "repo_cpdag_AUROC",
           "cpdag_entry_E_SHD", "cpdag_entry_E_F1", "cpdag_entry_Brier", "cpdag_entry_AUROC",
           "dag_rev1_E_SHD", "edge_lp", "mean_edges", "true_edges"]
# Run-time fields read from rep<r>.json["info"].
INFO = ["wall_s", "fit_s"]
# Replicate statuses, in the order of the totals.
STATUSES = ("scored", "failed", "timeout", "missing")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def workspace_relative(path: Path) -> str:
    """
    Returns a path relative to the workspace when it lies inside it.

    Args:
        path: Any path

    Returns:
        The path relative to ``$OMEN_WORK``, or the resolved absolute path
    """
    path = Path(path).resolve()
    try:
        return str(path.relative_to(WORK.resolve()))
    except ValueError:
        return str(path)


def mean_se(values: Iterable[Optional[float]]) -> Optional[Dict[str, Any]]:
    """
    Returns the mean and the standard error of the finite values.

    Args:
        values: Numbers; ``None`` and non-finite entries are dropped

    Returns:
        ``{"mean", "se", "n"}`` (``se`` is None for a single value), or None
        when no finite value is left
    """
    finite = [x for x in values if x is not None and math.isfinite(x)]
    if not finite:
        return None
    mean = psum(finite) / len(finite)
    if len(finite) > 1:
        se = math.sqrt(psum((x - mean) ** 2 for x in finite) / (len(finite) - 1) / len(finite))
    else:
        se = None
    return {"mean": mean, "se": se, "n": len(finite)}


def sha256_of(path: Path) -> str:
    """Returns the SHA-256 of a file as a hexadecimal string."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_phase(index_file: str) -> int:
    """
    Returns the phase of the run that wrote an index file.

    ``run_final_group.sh`` names its index files ``<stage>_<tag>_<class>``
    for the first run, ``..._retry[_<class>]`` for the rerun of lost
    replicates and ``..._oom[_<class>]`` for the rerun of memory-limit kills,
    and runs them in that order.  ``..._infra`` is a rerun of replicates lost
    to infrastructure made by hand after the first run (AVICI's
    ``final_p25avici_infra``); it is a retry.

    Args:
        index_file: Path of an index file

    Returns:
        0 (first run), 1 (retry) or 2 (out-of-memory rerun)
    """
    stem = Path(index_file).stem
    if "_oom" in stem:
        return 2
    if "_retry" in stem or "_infra" in stem:
        return 1
    return 0


def ordered_index_files(patterns: List[str]) -> List[str]:
    """
    Expands the index patterns into a list in run order, without duplicates.

    Args:
        patterns: File names or glob patterns, absolute or relative to the
            workspace

    Returns:
        Index files; patterns in the given order, the matches of one pattern
        ordered by ``run_phase`` and then by name
    """
    files: List[str] = []
    for pattern in patterns:
        full = pattern if os.path.isabs(pattern) else str(WORK / pattern)
        for match in sorted(glob.glob(full), key=lambda f: (run_phase(f), f)):
            if match not in files:
                files.append(match)
    return files


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    """Parses the command line and writes the per-cell summary."""
    parser = argparse.ArgumentParser(
        description="Aggregate benchmark replicates into per-cell summaries.")
    parser.add_argument("--stage", required=True, help="search or final")
    parser.add_argument("--index", nargs="+", required=True,
                        help="index files or glob patterns, in run order")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    files = ordered_index_files(args.index)

    # ── latest status of every replicate ─────────────────────────────────
    # Keyed by (method, condition, n, config, rep).  A later file overwrites
    # the value but keeps the key's first position, so the replicates of a
    # cell stay in the order of its first run.
    latest: Dict[Tuple, Dict] = {}
    for index_file in files:
        with open(index_file) as fh:
            index = json.load(fh)
        for cell in index["cells"]:
            if cell["stage"] != args.stage:
                continue
            for rep in cell["reps"]:
                key = (cell["method"], cell["condition"], cell["n"], cell["config"], rep["rep"])
                latest[key] = rep

    # ── collect the scored replicates of every cell ──────────────────────
    cells: Dict[Tuple, Dict] = defaultdict(
        lambda: {"status": defaultdict(int), "rows": [], "gpus": set(), "config": None})
    for (method, condition, n, config, rep_id), rep in latest.items():
        cell = cells[(method, condition, n, config)]
        cell["config"] = config
        cell["status"][rep["status"]] += 1
        if rep["status"] != "scored":
            continue
        rep_file = WORK / rep["path"]
        if rep.get("sha256") and sha256_of(rep_file) != rep["sha256"]:
            raise SystemExit(f"artifact changed since indexing: {rep_file}")
        with open(rep_file) as fh:
            record = json.load(fh)
        info = record.get("info", {})
        row = {key: record["metrics"].get(key) for key in METRICS}
        row.update({key: info.get(key) for key in INFO})
        row["rep"] = rep_id
        cell["rows"].append(row)
        device = info.get("device_kind") or info.get("device")
        if device:
            cell["gpus"].add(str(device))

    # ── per-cell means, sorted by (method, condition, n, config) as text ──
    out_cells: List[Dict] = []
    for (method, condition, n, _), cell in sorted(cells.items(),
                                                   key=lambda kv: tuple(map(str, kv[0]))):
        metrics = {key: mean_se([row.get(key) for row in cell["rows"]])
                   for key in METRICS + INFO}
        out_cells.append({"method": method, "condition": condition, "n": n,
                          "config": cell["config"], "status": dict(cell["status"]),
                          "metrics": metrics, "gpus": sorted(cell["gpus"]),
                          "reps": sorted(row["rep"] for row in cell["rows"])})

    # ── totals over all cells ────────────────────────────────────────────
    status_total: Dict[str, int] = defaultdict(int)
    for cell in out_cells:
        for status, count in cell["status"].items():
            status_total[status] += count
    totals: Dict[str, Any] = {status: status_total.get(status, 0) for status in STATUSES}
    totals["replicates"] = sum(totals.values())
    totals["scored_fraction"] = (totals["scored"] / totals["replicates"]
                                 if totals["replicates"] else 0.0)

    summary = {"stage": args.stage,
               "index_files": [workspace_relative(f) for f in files],
               "index_sha256": {workspace_relative(f): sha256_of(f) for f in files},
               "totals": totals, "cells": out_cells}

    # Written to a temporary file first, so a reader never sees half a file
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(summary, indent=2))
    os.replace(tmp, out)
    print(json.dumps({"cells": len(out_cells), **totals}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
