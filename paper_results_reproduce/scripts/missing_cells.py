#!/usr/bin/env python
"""
List the replicates that were lost to infrastructure
====================================================

We print the cells of index files that have replicates with status
``missing``: no result and no exit code, which means the job was killed by
its Slurm time limit, preempted without requeue, or lost with its node.  The
output is a cell list with only those replicates, one cell per line, for one
rerun.  Failed and timed-out replicates are final and are not rerun.

Usage
-----
    python missing_cells.py results/bench/index/final_p25_*.json > retry.txt

Author: Shrenik Zinage
"""

from __future__ import annotations

import json
import sys
from typing import List


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(index_files: List[str]) -> int:
    """Prints one cell-list line per replicate lost to infrastructure."""
    for index_file in index_files:
        with open(index_file) as fh:
            cells = json.load(fh)["cells"]
        for cell in cells:
            reps = [rep["rep"] for rep in cell["reps"] if rep["status"] == "missing"]
            if reps:
                print(f'{cell["method"]} {cell["stage"]} {cell["condition"]} {cell["n"]} '
                      f'{cell["config"]} {",".join(reps)}')
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
