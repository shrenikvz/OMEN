#!/usr/bin/env python
"""
Empty-graph and prior-sample reference rows for the result tables
=================================================================
We score two references with the benchmark's scoring path (``fair/score.py``)
on every final cell of the paper's result tables:

    empty   S identical empty graphs, i.e. a method that predicts no edge;
    prior   S graphs from the graph prior of the meta-training simulator at
            the cell's number of variables m: s ~ U{m, ..., 2m} edges, a
            uniform order, and a uniform skeleton with s edges oriented along
            the order.  These are the RNG calls of ``omen.simulator.simulate``
            for ``graph="er"`` with ``m_min = m`` and ``m_max = 2m``, the
            setting of the m = 25 meta-training corpora (their manifests
            store m_min = 25, m_max = 50).

Cells: final replicates 0-4 of every synthetic condition at the sample sizes
of its table (``fair.cells.N_GRID`` in distribution, ``SHIFT_N`` under shift),
Sachs partitions 2-9 and SynTReN datasets 1-10.  The prior graphs of a cell
use the seed ``stable_seed("reference-prior", condition, n, rep)``, a
namespace of their own.

Usage
-----
    python reference_rows.py --condition nl_er_p25 --out DIR/nl_er_p25.json
    python reference_rows.py --merge DIR --out results/analysis/reference_rows.json

    ``--condition`` scores one condition (``sachs`` and ``syntren`` included)
    and writes its per-cell metrics; ``--merge`` reads every per-condition
    file of DIR and writes the mean and standard error over replicates of
    each (condition, N, reference), with the formula of ``aggregate.py``.

Outputs
-------
    per-condition file -- {"condition", "rows": [{"condition", "n", "rep",
                          "m", "true_edges", "empty": metrics,
                          "prior": metrics, "prior_mean_edges"}]}
    merged file        -- {"cells": [{"condition", "n", "reference",
                          "metrics": {key: {"mean", "se", "n"}}}],
                          "rows": every per-cell row}

Author: Shrenik Zinage
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

# ---------------------------------------------------------------------------
# Path plumbing: paper_results_reproduce/ holds paths.py and the fair package;
# fair.cells adds src/ (omen) and the baselines itself.
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fair.cells import (CONDITIONS, FINAL_REPS, N_GRID, SHIFT_N,  # noqa: E402
                        SYNTREN_IDS, get_cell, sachs_cell, syntren_cell)
from fair.score import score  # noqa: E402
from omen.simulator import orient, skeleton_er, stable_seed  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SACHS_SPLITS = list(range(2, 10))      # Final Sachs partitions.
FIXED = ("sachs", "syntren")           # Conditions without a sample size.
SEED_NAMESPACE = "reference-prior"
REFERENCES = ("empty", "prior")


# ---------------------------------------------------------------------------
# Reference samples
# ---------------------------------------------------------------------------
def prior_graphs(p: int, num_samples: int, seed: int) -> np.ndarray:
    """
    Draws graphs from the graph prior of the meta-training simulator.

    For each graph: s ~ U{p, ..., 2p}, an order drawn uniformly, and a uniform
    skeleton with s edges oriented along the order, in the RNG call order of
    ``omen.simulator.simulate`` (graph="er").

    Args:
        p: Number of variables
        num_samples: Number of graphs S
        seed: Seed of the NumPy generator

    Returns:
        Graphs [S, p, p] uint8, G[i, j] = 1 meaning i -> j
    """
    rng = np.random.default_rng(seed)
    out = np.zeros((num_samples, p, p), np.uint8)
    for k in range(num_samples):
        m = min(int(rng.integers(p, 2 * p + 1)), p * (p - 1) // 2)
        order = rng.permutation(p)
        out[k] = orient(skeleton_er(p, m, rng), order)
    return out


def cells_of(condition: str):
    """
    Yields the final cells of one condition.

    Args:
        condition: A name in ``fair.cells.CONDITIONS``, or "sachs" / "syntren"

    Yields:
        (n key, replicate id, Cell); the n key is "-" for Sachs and SynTReN
    """
    if condition == "sachs":
        for split in SACHS_SPLITS:
            yield "-", split, sachs_cell(split)
    elif condition == "syntren":
        for dataset in SYNTREN_IDS:
            yield "-", dataset, syntren_cell(dataset)
    else:
        cond = CONDITIONS[condition]
        ns = N_GRID if cond.family == "in" else SHIFT_N
        for n in ns:
            for rep in FINAL_REPS:
                yield str(n), rep, get_cell(condition, n, rep)


def score_condition(condition: str, num_samples: int) -> List[Dict[str, Any]]:
    """
    Scores both references on every final cell of one condition.

    Args:
        condition: Condition name
        num_samples: Number of graph samples S of each reference

    Returns:
        One row per cell with the metrics of both references
    """
    rows = []
    for n_key, rep, cell in cells_of(condition):
        p = cell.true_adj.shape[0]
        empty = np.zeros((num_samples, p, p), np.uint8)
        prior = prior_graphs(p, num_samples, stable_seed(SEED_NAMESPACE, condition, n_key, rep))
        row = {"condition": condition, "n": n_key, "rep": int(rep), "m": int(p),
               "true_edges": int(np.asarray(cell.true_adj).astype(bool).sum())}
        for name, samples in (("empty", empty), ("prior", prior)):
            metrics = score(samples, "i_to_j", cell.true_adj, cell.true_cpdag)
            row[name] = {key: (None if value is None else float(value))
                         for key, value in metrics.items()}
        row["prior_mean_edges"] = float(prior.sum((1, 2)).mean())
        rows.append(row)
        print(json.dumps({"condition": condition, "n": n_key, "rep": rep,
                          "empty_brier_dag": row["empty"].get("repo_dag_Brier"),
                          "prior_brier_dag": row["prior"].get("repo_dag_Brier")}), flush=True)
    return rows


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------
def mean_se(values: Iterable[Optional[float]]) -> Optional[Dict[str, Any]]:
    """
    Returns the mean and the standard error of the finite values.

    Same formula as ``aggregate.mean_se``: the sample standard deviation
    (ddof = 1) over the square root of the number of values.

    Args:
        values: Numbers; ``None`` and non-finite entries are dropped

    Returns:
        ``{"mean", "se", "n"}`` (``se`` is None for a single value), or None
    """
    finite = [x for x in values if x is not None and math.isfinite(x)]
    if not finite:
        return None
    mean = math.fsum(finite) / len(finite)
    se = (math.sqrt(math.fsum((x - mean) ** 2 for x in finite) / (len(finite) - 1) / len(finite))
          if len(finite) > 1 else None)
    return {"mean": mean, "se": se, "n": len(finite)}


def merge(directory: Path) -> Dict[str, Any]:
    """
    Merges the per-condition files of a directory.

    Args:
        directory: Directory of ``<condition>.json`` files

    Returns:
        ``{"cells", "rows"}`` (see the module docstring)
    """
    rows: List[Dict[str, Any]] = []
    for path in sorted(directory.glob("*.json")):
        rows += json.loads(path.read_text())["rows"]
    groups: Dict[tuple, List[Dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((row["condition"], row["n"]), []).append(row)
    cells = []
    for (condition, n), members in sorted(groups.items()):
        for reference in REFERENCES:
            keys = sorted({k for r in members for k in r[reference]})
            cells.append({"condition": condition, "n": n, "reference": reference,
                          "replicates": len(members),
                          "metrics": {k: mean_se(r[reference].get(k) for r in members)
                                      for k in keys}})
    return {"seed_namespace": SEED_NAMESPACE, "cells": cells, "rows": rows}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def atomic_write(path: Path, payload: Dict[str, Any]) -> None:
    """Writes JSON through a temporary file, so a killed job leaves no partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=1))
    os.replace(tmp, path)


def main() -> int:
    """Parses the command line and scores or merges."""
    parser = argparse.ArgumentParser(
        description="Empty-graph and prior-sample reference rows of the result tables.")
    parser.add_argument("--condition", help="condition to score (or sachs / syntren)")
    parser.add_argument("--merge", help="directory of per-condition files to merge")
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if (args.condition is None) == (args.merge is None):
        parser.error("give exactly one of --condition and --merge")
    if args.merge:
        atomic_write(Path(args.out), merge(Path(args.merge)))
        return 0
    if args.condition not in CONDITIONS and args.condition not in FIXED:
        parser.error(f"unknown condition {args.condition}")
    rows = score_condition(args.condition, args.samples)
    atomic_write(Path(args.out), {"condition": args.condition, "samples": args.samples,
                                  "rows": rows})
    return 0


if __name__ == "__main__":
    sys.exit(main())
