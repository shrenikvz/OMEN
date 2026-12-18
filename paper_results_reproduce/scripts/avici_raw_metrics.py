#!/usr/bin/env python
"""
Metrics of AVICI's unconditioned edge marginals
===============================================

The benchmark scores AVICI on samples of q(G | G acyclic) (FAIRNESS.md,
Section 8, AVICI).  This script reports, from the same stored replicates,
the metrics that AVICI's own marginals theta = q(i -> j) give before the
acyclicity conditioning, and the rate of acyclic draws:

  raw_dag_Brier   mean over off-diagonal entries of (theta_ij - G*_ij)^2
  raw_dag_AUROC   AUROC of theta against the true DAG
  raw_edge_lp     sum of log Bern(G*_ij; theta_ij), theta clipped to the
                  same Jeffreys range as fair/score.py's edge_lp
  acyclic_rate    fraction of acyclic draws from q

All are DAG-level (a CPDAG is undefined for a cyclic graph), so they are
comparable with the ``repo_dag_*`` family and ``edge_lp`` of the conditioned
samples, not with the CPDAG metrics of the linear conditions.

Usage
-----
    python avici_raw_metrics.py --root $OMEN_WORK/results/bench/final/avici \\
        --out $OMEN_WORK/results/analysis/avici_raw_metrics.json

Author: Shrenik Zinage
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fair.run_cell import build_cell  # noqa: E402
from fair.score import _auroc  # noqa: E402


def raw_metrics(theta: np.ndarray, true_adj_j_to_i: np.ndarray, S: int = 1000) -> dict:
    """Marginal metrics of theta (i -> j) against the true graph (scorer convention j -> i)."""
    t = np.asarray(theta, np.float64)
    y = np.asarray(true_adj_j_to_i, bool).T          # to i -> j
    off = ~np.eye(t.shape[0], dtype=bool)
    lo, hi = 0.5 / (S + 1.0), (S + 0.5) / (S + 1.0)
    tc = np.clip(t, lo, hi)
    return {"raw_dag_Brier": float(np.mean((t[off] - y[off]) ** 2)),
            "raw_dag_AUROC": _auroc(t[off], y[off]),
            "raw_edge_lp": float(np.sum((y * np.log(tc) + (~y) * np.log1p(-tc))[off]))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    by_cell = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(args.root, "*", "n*", "cfg0", "rep*.json"))):
        if f.endswith(".failed.json"):
            continue
        r = json.loads(Path(f).read_text())
        if r["condition"] == "syntren":
            # SynTReN has its own table (syntren_table.py); its datasets are
            # downloaded (fetch_syntren.sh), not generated from seeds, so
            # they are not needed here.
            continue
        n = None if r["condition"] == "sachs" else int(r["n_requested"])
        cell = build_cell(r["condition"], n, int(r["rep"]))
        m = raw_metrics(np.asarray(r["info"]["edge_probs"]), cell.true_adj)
        m["acyclic_rate"] = float(r["info"]["acyclic_rate"])
        m["resampled"] = float(bool(r["info"]["resampled"]))
        m["repo_dag_Brier"] = r["metrics"]["repo_dag_Brier"]
        m["repo_dag_AUROC"] = r["metrics"]["repo_dag_AUROC"]
        m["edge_lp"] = r["metrics"]["edge_lp"]
        by_cell[(r["condition"], str(r["n_requested"]))].append(m)

    cells = []
    for (cond, n), rows in sorted(by_cell.items()):
        agg = {}
        for k in rows[0]:
            v = np.array([row[k] for row in rows], float)
            agg[k] = {"mean": float(np.mean(v)),
                      "se": float(np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0,
                      "n": int(len(v))}
        cells.append({"condition": cond, "n": n, "metrics": agg})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"source": args.root, "cells": cells}, indent=2))
    print(f"{len(cells)} cells -> {out}")


if __name__ == "__main__":
    main()
