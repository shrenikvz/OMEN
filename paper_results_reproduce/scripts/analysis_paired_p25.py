#!/usr/bin/env python
"""
Paired comparisons with OMEN on the final 25-variable datasets
==============================================================

We compare BCNP and each of the four single-change ablations of OMEN with
OMEN itself, replicate by replicate on identical datasets.  For every method
``paired_vs_omen.py`` computes, per (condition, N) and pooled per condition,
the paired difference "method minus OMEN" of every metric and each method's
own mean.  Only stored final-stage replicate files are read; nothing is rerun.

The ablation table of the paper is built from this file
(``make_tables.py --kind ablation_paired``).

Usage
-----
    python analysis_paired_p25.py --out results/analysis/paired_p25.json

    The output path is relative to the workspace ($OMEN_WORK).

Outputs
-------
    <out>   -- {"reference": "omen", "methods": {<slug>: <paired_vs_omen.py
               output>}, "unpaired_total"}

Author: Shrenik Zinage
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict

# ---------------------------------------------------------------------------
# Path plumbing: paper_results_reproduce/ holds paths.py.
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paths import SCRIPTS, WORK  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# Methods compared with OMEN, in the order of the output file.
METHODS = ["bcnp", "omen_abl_pl", "omen_abl_oi", "omen_abl_k1", "omen_abl_marginal"]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    """Parses the command line and writes the paired differences."""
    parser = argparse.ArgumentParser(
        description="Paired comparisons with OMEN on the final 25-variable datasets.")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    result: Dict[str, Any] = {"reference": "omen", "methods": {}, "unpaired_total": 0}
    with tempfile.TemporaryDirectory() as tmp_dir:
        for method in METHODS:
            method_out = Path(tmp_dir) / f"{method}.json"
            subprocess.run([sys.executable, str(SCRIPTS / "paired_vs_omen.py"),
                            "--method", method, "--out", str(method_out)],
                           check=True, stdout=subprocess.DEVNULL)
            with open(method_out) as fh:
                paired = json.load(fh)
            result["methods"][method] = paired
            result["unpaired_total"] += len(paired["unpaired"])

    out = WORK / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2))
    os.replace(tmp, out)

    for method, paired in result["methods"].items():
        for condition, by_metric in paired["pooled"].items():
            brier = by_metric["Brier"]
            print(f"{method:20s} {condition:20s} Brier diff {brier['mean']:+.4f} "
                  f"+- {brier['se']:.4f} (n={brier['count']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
