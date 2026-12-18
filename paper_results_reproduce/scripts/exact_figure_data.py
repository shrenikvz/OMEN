#!/usr/bin/env python
"""
Data file of the enumerable-benchmark figure
============================================

We collect, from ``results/exact/<stage>/*.json``, the total variation
distance between each model's sampled posterior and the exact posterior over
all DAGs with five variables, at N = 20 and N = 100, together with the
Monte Carlo floor (the distance of 20,000 exact samples from the exact
posterior).  Every value records the result file it came from and that file's
SHA-256.

Usage
-----
    python exact_figure_data.py --stage final \\
        --out paper/figures/exact_benchmark.data.json

Outputs
-------
    <out>   -- {"stage", "models", "floors"}; read by
               make_exact_plot_script.py.

Author: Shrenik Zinage
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# Path plumbing: paper_results_reproduce/ holds paths.py.
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paths import WORK  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# (result-file stem, description) of every model in the figure.
MODELS = [("omen_full", "OMEN"), ("abl_pl", "Plackett-Luce order"),
          ("abl_oi", "order-independent edges"), ("abl_k1", "one parent-set component"),
          ("abl_marginal", "BCNP training loss"), ("abl_bcnp_like", "all four changes"),
          ("bcnp", "BCNP"), ("avici", "AVICI")]
# Result-file stem of a model when it differs from its name.  AVICI was
# meta-trained twice on this benchmark (avici_exact_table.py reports both);
# the figure shows the model that, like OMEN, receives unstandardized data.
FILE_STEM = {"avici": "avici_raw"}
SAMPLE_SIZES = (20, 100)        # N of the evaluation datasets.
FLOOR_SAMPLES = 20000           # Graph samples per method, and of the floor.


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_summary(stage_dir: Path, name: str) -> Optional[Dict[str, Any]]:
    """
    Loads the summary block of one exact-benchmark result file.

    Args:
        stage_dir: ``$OMEN_WORK/results/exact/<stage>``
        name: File stem, e.g. ``"omen_full_n20"``

    Returns:
        The file's ``summary`` dict with ``_file`` (path relative to the
        workspace) and ``_sha256`` added, or None when the file is absent
    """
    result_file = stage_dir / f"{name}.json"
    if not result_file.exists():
        return None
    with open(result_file) as fh:
        summary = json.load(fh)["summary"]
    summary["_file"] = str(result_file.relative_to(WORK))
    summary["_sha256"] = hashlib.sha256(result_file.read_bytes()).hexdigest()
    return summary


def pick(summary: Optional[Dict[str, Any]], block: str, key: str) -> Optional[Dict[str, Any]]:
    """
    Extracts one metric with its provenance.

    Args:
        summary: Output of ``load_summary`` (or None)
        block: ``"sampled"`` or ``"exact"``
        key: Metric name, e.g. ``"tv_dag"``

    Returns:
        ``{"mean", "se", "file", "sha256"}``, or None when the metric is absent
    """
    if summary is None or summary.get(block) is None or summary[block].get(key) is None:
        return None
    value = summary[block][key]
    return {"mean": value["mean"], "se": value.get("se"),
            "file": summary["_file"], "sha256": summary["_sha256"]}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    """Parses the command line and writes the data file of the figure."""
    parser = argparse.ArgumentParser(
        description="Write the data file of the enumerable-benchmark figure.")
    parser.add_argument("--stage", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    stage_dir = WORK / "results/exact" / args.stage
    models: List[Dict[str, Any]] = []
    floors: List[Dict[str, Any]] = []
    for n in SAMPLE_SIZES:
        for name, label in MODELS:
            summary = load_summary(stage_dir, f"{FILE_STEM.get(name, name)}_n{n}")
            if summary is None:
                continue
            models.append({"name": name, "label": label, "n": n,
                           "num_datasets": summary["num_datasets"],
                           "tv_dag_sampled": pick(summary, "sampled", "tv_dag"),
                           "tv_mec_sampled": pick(summary, "sampled", "tv_mec"),
                           "tv_dag_exact": pick(summary, "exact", "tv_dag"),
                           "tv_mec_exact": pick(summary, "exact", "tv_mec")})
        summary = load_summary(stage_dir, f"floor_n{n}")
        if summary is not None:
            floors.append({"samples": FLOOR_SAMPLES, "n": n,
                           "tv_dag": pick(summary, "sampled", "tv_dag"),
                           "tv_mec": pick(summary, "sampled", "tv_mec")})

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps({"stage": args.stage, "models": models, "floors": floors},
                              indent=2))
    os.replace(tmp, out)
    print(f"wrote {out}: {len(models)} model rows, {len(floors)} floors")
    return 0


if __name__ == "__main__":
    sys.exit(main())
