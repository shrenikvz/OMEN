#!/usr/bin/env python
"""
Summarize the enumerable benchmark
==================================

For every result file ``<run>_n<N>.json`` of one stage we copy the per-run
means (total variation and KL to the exact posterior, with standard errors)
into one summary, and add the paired differences "run minus OMEN" over the
same datasets.

Usage
-----
    python exact_summarize.py --dir $OMEN_WORK/results/exact/final \\
        --out $OMEN_WORK/results/exact/final/summary.json

Outputs
-------
    <out>   -- {"methods": {<run>_n<N>: {"exact", "sampled", "n",
               "num_datasets", "samples"}},
               "paired_vs_omen_full": {<run>_n<N>: {"tv_dag", "tv_mec",
               "edge_mae"}}}

Author: Shrenik Zinage
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from typing import Any, Dict

import numpy as np

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
REFERENCE = "omen_full"                                # Run the differences are against.
SUMMARY_KEYS = ("exact", "sampled", "n", "num_datasets", "samples")
PAIRED_METRICS = ("tv_dag", "tv_mec", "edge_mae")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    """Parses the command line and writes the summary of the benchmark."""
    parser = argparse.ArgumentParser(description="Summarize the enumerable benchmark.")
    parser.add_argument("--dir", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    results: Dict[str, Dict[str, Any]] = {}
    for result_file in sorted(glob.glob(os.path.join(args.dir, "*_n*.json"))):
        name = os.path.basename(result_file)[:-5]
        if name == "summary":
            continue
        with open(result_file) as fh:
            results[name] = json.load(fh)

    out: Dict[str, Dict[str, Any]] = {"methods": {}, "paired_vs_omen_full": {}}
    for name, result in results.items():
        out["methods"][name] = {key: result["summary"].get(key) for key in SUMMARY_KEYS}

    # Paired differences on the datasets both runs evaluated
    for name, result in results.items():
        n = result["summary"]["n"]
        reference = results.get(f"{REFERENCE}_n{n}")
        if reference is None or name.startswith(REFERENCE):
            continue
        reference_rows = {row["dataset"]: row for row in reference["rows"]}
        diffs = {}
        for key in PAIRED_METRICS:
            values = [row["sampled"][key] - reference_rows[row["dataset"]]["sampled"][key]
                      for row in result["rows"] if row["dataset"] in reference_rows]
            if values:
                diffs[key] = {"mean": float(np.mean(values)),
                              "se": float(np.std(values, ddof=1) / np.sqrt(len(values))),
                              "count": len(values)}
        out["paired_vs_omen_full"][name] = diffs

    tmp = args.out + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(out, fh, indent=2)
    os.replace(tmp, args.out)
    print(json.dumps(out["paired_vs_omen_full"], indent=2)[:3000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
