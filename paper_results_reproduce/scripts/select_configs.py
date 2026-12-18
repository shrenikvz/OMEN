#!/usr/bin/env python
"""
Select one configuration per method and group from the search stage
===================================================================

The rule (``fair/FAIRNESS.md``, section 2) was fixed before any search result
of an individual configuration was inspected:

    1. A configuration is eligible when all its search replicates scored (no
       failure, timeout or missing replicate) on every search cell of the
       group.
    2. Among the eligible configurations the lowest mean primary metric wins
       (``cpdag_entry_Brier`` for the linear group, ``repo_dag_Brier`` for the
       nonlinear group and Sachs); exact ties go to the lower index, and
       index 0 is the upstream default.
    3. If no configuration is eligible, the one with the most scored
       replicates wins, ties broken by the mean primary metric over its
       scored replicates.

Methods with a single configuration get index 0.

The selection used for the paper is stored in
``paper_results_reproduce/config/selected_configs_p25.json``.

Usage
-----
    python select_configs.py --out benchmark/selected_configs.json

Outputs
-------
    <out>   -- {"selected": {slug: {group: index}},
               "details": {slug: {group: {"rows", "selected", "rule", "metric"}}}}

Author: Shrenik Zinage
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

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

from fair.cells import SEARCH_N, SEARCH_REPS  # noqa: E402
from fair.methods import METHODS  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# Search condition of each configuration group.
GROUP_COND = {"lin_p25": "lin_er_p25", "nl_p25": "nl_er_p25", "sachs": "sachs"}
SACHS_SEARCH_REPS = [0, 1]          # Sachs tuning partitions.


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def primary_metric(group: str) -> str:
    """Returns the selection metric of a group."""
    return "cpdag_entry_Brier" if group.startswith("lin") else "repo_dag_Brier"


def search_cells(group: str) -> List[Tuple[str, List[int]]]:
    """
    Returns the search cells of a group.

    Args:
        group: Configuration group

    Returns:
        Pairs (sample-size directory name, replicate ids)
    """
    if group == "sachs":
        return [("nsplit", list(SACHS_SEARCH_REPS))]
    return [(f"n{n}", list(SEARCH_REPS)) for n in SEARCH_N]


def evaluate(slug: str, group: str, config_index: int) -> Dict[str, Any]:
    """
    Summarizes the search replicates of one configuration.

    Args:
        slug: Method slug
        group: Configuration group
        config_index: Index in the method's grid for this group

    Returns:
        ``{"config", "scored", "expected", "mean", "se"}`` of the primary
        metric over the scored replicates
    """
    condition, metric = GROUP_COND[group], primary_metric(group)
    values: List[float] = []
    expected = 0
    for n_dir, reps in search_cells(group):
        directory = (WORK / "results/bench/search" / slug / condition / n_dir
                     / f"cfg{config_index}")
        for rep in reps:
            expected += 1
            rep_file = directory / f"rep{rep}.json"
            if rep_file.exists():
                with open(rep_file) as fh:
                    value = json.load(fh)["metrics"].get(metric)
                if value is not None and np.isfinite(value):
                    values.append(float(value))
    se = float(np.std(values, ddof=1) / np.sqrt(len(values))) if len(values) > 1 else None
    return {"config": config_index, "scored": len(values), "expected": expected,
            "mean": float(np.mean(values)) if values else None, "se": se}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    """Parses the command line and writes the selected configurations."""
    parser = argparse.ArgumentParser(
        description="Select one configuration per method and group from the search stage.")
    parser.add_argument("--out", default=str(WORK / "benchmark/selected_configs.json"))
    args = parser.parse_args()

    selected: Dict[str, Dict[str, int]] = {}
    details: Dict[str, Dict[str, Any]] = {}
    for spec in METHODS.values():
        for group in GROUP_COND:
            num_configs = len(spec.grid(group))
            if num_configs == 1:
                selected.setdefault(spec.slug, {})[group] = 0
                continue
            rows = [evaluate(spec.slug, group, k) for k in range(num_configs)]
            fully_scored = [row for row in rows
                            if row["scored"] == row["expected"] and row["mean"] is not None]
            if fully_scored:
                best = min(fully_scored, key=lambda row: (row["mean"], row["config"]))
                rule = "lowest mean primary metric among fully scored configurations"
            else:
                partly_scored = [row for row in rows if row["scored"] > 0]
                if not partly_scored:
                    best, rule = {"config": 0}, "no configuration scored; upstream default"
                else:
                    best = min(partly_scored,
                               key=lambda row: (-row["scored"], row["mean"], row["config"]))
                    rule = ("no fully scored configuration; most scored replicates, "
                            "then lowest mean")
            selected.setdefault(spec.slug, {})[group] = best["config"]
            details.setdefault(spec.slug, {})[group] = {
                "rows": rows, "selected": best["config"], "rule": rule,
                "metric": primary_metric(group)}

    out = Path(args.out)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps({"selected": selected, "details": details}, indent=2))
    os.replace(tmp, out)
    print(json.dumps(selected))
    return 0


if __name__ == "__main__":
    sys.exit(main())
