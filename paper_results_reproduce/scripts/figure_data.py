#!/usr/bin/env python
"""
Data file of a results figure
=============================

We extract, from an aggregated summary (``aggregate.py`` or
``merge_summaries.py``), the series of one results figure: for each row
(condition) and each metric, the mean and standard error of every method
against the sample size N.  Every number comes from the summary, and the file
records the summary's path and SHA-256.

Figures (``--figure``):

    * ``p25_linear``     -- linear-Gaussian data, m = 25, CPDAG metrics
                            (the paper's results_p25_linear figure)
    * ``p25_nonlinear``  -- nonlinear data, m = 25, DAG metrics
                            (the paper's results_p25_nonlinear figure)
    * ``p25``            -- both rows in one figure

Usage
-----
    python figure_data.py --summary results/analysis/final_p25_with_bcnp_avici.json \\
        --figure p25_linear --out paper/figures/results_p25_linear.data.json

    A relative --summary is resolved against the workspace ($OMEN_WORK).

Outputs
-------
    <out>   -- {"figure", "provenance", "panels"}; read by make_plot_script.py.

Author: Shrenik Zinage
"""

from __future__ import annotations

import argparse
import hashlib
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
# Methods in drawing order (the first is drawn on top) and their legend labels.
ORDER = ["omen", "bcnp", "avici", "svidag", "bayesdag", "dds", "bcd", "dibs"]
NAMES = {"omen": "OMEN", "bcnp": "BCNP", "avici": "AVICI", "svidag": "SVI-DAG", "bayesdag": "BayesDAG",
         "dds": "DDS", "bcd": "BCD Nets", "dibs": "DiBS"}

# Figure definitions.  A row is (condition, metric family): linear-Gaussian
# rows are scored on CPDAG entries, nonlinear rows on DAGs.
PANEL_METRICS = ["Brier", "E_SHD", "E_F1", "AUROC"]
LINEAR_ROW = ("lin_er_p25", "cpdag_entry")
NONLINEAR_ROW = ("nl_er_p25", "repo_dag")
FIGS = {
    "p25_linear": {"rows": [LINEAR_ROW], "metrics": PANEL_METRICS},
    "p25_nonlinear": {"rows": [NONLINEAR_ROW], "metrics": PANEL_METRICS},
    "p25": {"rows": [LINEAR_ROW, NONLINEAR_ROW], "metrics": PANEL_METRICS},
}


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


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    """Parses the command line and writes the data file of the figure."""
    parser = argparse.ArgumentParser(description="Write the data file of a results figure.")
    parser.add_argument("--summary", required=True)
    parser.add_argument("--figure", required=True, choices=sorted(FIGS))
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    spec = FIGS[args.figure]
    summary_path = Path(args.summary) if os.path.isabs(args.summary) else WORK / args.summary
    with open(summary_path) as fh:
        summary = json.load(fh)
    digest = hashlib.sha256(summary_path.read_bytes()).hexdigest()

    # Cells with a sample size (Sachs has none), keyed by (method, condition, n)
    by_key = {(cell["method"], cell["condition"], cell["n"]): cell
              for cell in summary["cells"] if cell["n"] not in (None, "-")}
    ordered = sorted(by_key.items(), key=lambda kv: (kv[0][0], kv[0][1], float(kv[0][2])))

    panels: List[Dict[str, Any]] = []
    for condition, family in spec["rows"]:
        for metric in spec["metrics"]:
            key = f"{family}_{metric}"
            series = []
            for method in ORDER:
                points = []
                for (cell_method, cell_condition, n), cell in ordered:
                    if cell_method != method or cell_condition != condition:
                        continue
                    value = cell["metrics"].get(key)
                    not_scored = sum(count for status, count in cell["status"].items()
                                     if status != "scored")
                    points.append({"n": int(n),
                                   "mean": None if value is None else value["mean"],
                                   "se": None if value is None else value["se"],
                                   "scored": cell["status"].get("scored", 0),
                                   "not_scored": not_scored})
                if points:
                    series.append({"method": method, "label": NAMES[method], "points": points})
            panels.append({"condition": condition, "metric": key, "series": series})

    data = {"figure": args.figure,
            "provenance": {"summary": workspace_relative(summary_path), "sha256": digest,
                           "stage": summary["stage"]},
            "panels": panels}

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, out)
    print(f"wrote {out} ({len(panels)} panels)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
