#!/usr/bin/env python
"""
Paired differences between a method and OMEN on identical datasets
==================================================================

For every (condition, N) cell that both methods ran in the final stage, we
take the difference "method minus OMEN" of each metric per replicate and
average it with a standard error over replicates.

A final-stage dataset is fixed by (stage, condition, N, replicate)
(``fair/cells.py``), so equal keys mean equal datasets; the ``seed`` field of
a replicate is the method's own sampling seed and differs between methods.  As
a check, the number of true edges must agree.  The scoring convention follows
the condition: CPDAG entries for the linear-Gaussian conditions, DAGs
otherwise.  Pooled rows average the per-replicate differences over all N of a
condition.

Usage
-----
    python paired_vs_omen.py --method bcnp --out /tmp/paired_bcnp.json

    Reads $OMEN_WORK/results/bench/final/{omen,<method>}/*/n*/cfg*/rep*.json.

Outputs
-------
    <out>   -- {"method", "reference", "difference", "scoring_prefix",
               "cells", "pooled", "pooled_method_mean", "pooled_omen_mean",
               "indist_brier", "unpaired"}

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
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Path plumbing: paper_results_reproduce/ holds paths.py and the fair package;
# src/ holds omen and other_algorithms/codes_jax/svidag holds the SVI-DAG
# baseline; the fair package imports both.
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paths import REPO, WORK  # noqa: E402

sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "other_algorithms" / "codes_jax" / "svidag"))

from fair.cells import CONDITIONS  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
REFERENCE = "omen"                              # Method the differences are taken against.
METRICS = ["Brier", "E_SHD", "E_F1", "AUROC"]   # Scored with the condition's prefix.

RepKey = Tuple[str, str, str]                   # (condition, n, replicate)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def scoring_prefix(condition: str) -> str:
    """
    Returns the metric-name prefix of a condition's scoring convention.

    Args:
        condition: ``"sachs"`` or a name in ``fair.cells.CONDITIONS``

    Returns:
        ``"cpdag_entry_"`` for conditions scored on CPDAG entries, else
        ``"repo_dag_"``
    """
    if condition == "sachs":
        return "repo_dag_"
    return "cpdag_entry_" if CONDITIONS[condition].scoring == "cpdag" else "repo_dag_"


def load_replicates(method: str) -> Dict[RepKey, Dict]:
    """
    Loads every scored final-stage replicate of a method.

    Args:
        method: Method slug

    Returns:
        Mapping (condition, n, replicate) -> replicate record; n is ``"-"``
        for Sachs
    """
    records: Dict[RepKey, Dict] = {}
    pattern = str(WORK / "results/bench/final" / method / "*/n*/cfg*/rep*.json")
    for rep_file in glob.glob(pattern):
        if rep_file.endswith(".failed.json"):
            continue
        with open(rep_file) as fh:
            record = json.load(fh)
        n = str(record["n_requested"]) if record["n_requested"] is not None else "-"
        records[(record["condition"], n, str(record["rep"]))] = record
    return records


def mean_se(values: Sequence[float]) -> Dict[str, Any]:
    """
    Returns the mean, standard error and count of a list of numbers.

    Args:
        values: Numbers [k]

    Returns:
        ``{"mean", "se", "count"}``; ``se`` is None for a single value
    """
    array = np.asarray(values, float)
    se = float(array.std(ddof=1) / np.sqrt(len(array))) if len(array) > 1 else None
    return {"mean": float(array.mean()), "se": se, "count": int(len(array))}


def _nested() -> Dict:
    """Returns a two-level mapping whose leaves are lists."""
    return defaultdict(lambda: defaultdict(list))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    """Parses the command line and writes the paired comparison."""
    parser = argparse.ArgumentParser(
        description="Paired differences between a method and OMEN on identical datasets.")
    parser.add_argument("--method", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    reference, other = load_replicates(REFERENCE), load_replicates(args.method)

    # Differences and raw values, per (condition, n) cell and pooled per condition
    cell_diff, pooled_diff = _nested(), _nested()
    cell_own, cell_ref = _nested(), _nested()
    pooled_own, pooled_ref = _nested(), _nested()
    indist: Dict[str, List[float]] = defaultdict(list)
    unpaired: List[List[str]] = []

    for key, record in sorted(other.items()):
        condition, n, _rep = key
        if condition == "syntren":
            # SynTReN is reported in its own table (syntren_table.py), which
            # also counts the datasets on which OMEN is better than BCNP.
            continue
        ref_record = reference.get(key)
        if ref_record is None:
            unpaired.append(list(key))
            continue
        true_edges = record["metrics"].get("true_edges")
        ref_true_edges = ref_record["metrics"].get("true_edges")
        if ref_true_edges != true_edges:
            raise SystemExit(f"dataset mismatch at {key}: true edges {ref_true_edges} "
                             f"vs {true_edges}")
        prefix = scoring_prefix(condition)
        for metric in METRICS + ["edge_lp"]:
            name = metric if metric == "edge_lp" else prefix + metric
            x, y = record["metrics"].get(name), ref_record["metrics"].get(name)
            if x is None or y is None or not np.isfinite(x) or not np.isfinite(y):
                continue
            cell_diff[(condition, n)][metric].append(x - y)
            pooled_diff[condition][metric].append(x - y)
            cell_own[(condition, n)][metric].append(x)
            cell_ref[(condition, n)][metric].append(y)
            pooled_own[condition][metric].append(x)
            pooled_ref[condition][metric].append(y)
            in_distribution = condition in CONDITIONS and CONDITIONS[condition].family == "in"
            if in_distribution and metric == "Brier":
                indist[condition].append(x - y)

    def summarize(by_metric: Dict[str, List[float]]) -> Dict[str, Dict]:
        return {metric: mean_se(values) for metric, values in by_metric.items()}

    result = {
        "method": args.method, "reference": REFERENCE,
        "difference": f"{args.method} - {REFERENCE}",
        "scoring_prefix": {c: scoring_prefix(c) for c in pooled_diff},
        "cells": [{"condition": c, "n": n, **summarize(by_metric),
                   "method_mean": summarize(cell_own[(c, n)]),
                   "omen_mean": summarize(cell_ref[(c, n)])}
                  for (c, n), by_metric in sorted(cell_diff.items())],
        "pooled": {c: summarize(m) for c, m in sorted(pooled_diff.items())},
        "pooled_method_mean": {c: summarize(m) for c, m in sorted(pooled_own.items())},
        "pooled_omen_mean": {c: summarize(m) for c, m in sorted(pooled_ref.items())},
        "indist_brier": {c: mean_se(values) for c, values in indist.items()},
        "unpaired": unpaired,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2))
    os.replace(tmp, out)
    for condition, by_metric in result["pooled"].items():
        brier = by_metric.get("Brier")
        print(f"{condition:22s} Brier diff {brier['mean']:+.4f} +- {brier['se']:.4f} "
              f"(n={brier['count']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
