#!/usr/bin/env python
"""
Pack benchmark cells into array-task lines
==========================================

One Slurm array task runs one line of a packed list; the cells of a line are
separated by ";" and run concurrently on one allocation, each replicate under
the same wall-time cap.  The packing rules come from the memory use and run
times seen in the pilot runs:

    * heavy     = bcd                  -> one cell per line
    * light     = svidag, dibs (GPU)   -> at most one cell of each method per
                                          line (SVI-DAG needs up to 16 GiB of
                                          host memory per replicate)
    * cpu       = bayesdag, dds (CPU)  -> at most one cell of each method per
                                          line (on CPU they give the same
                                          metrics as on GPU at a comparable
                                          or shorter wall time)
    * amortized = omen, bcnp, avici,   -> up to --amortized-per-line cells
                  omen_abl_*              per line

Usage
-----
    python pack_cells.py --lists "benchmark/cell_lists/final_*.txt" \\
        --conditions lin_er_p25 nl_er_p25 ... \\
        --out-prefix benchmark/cell_lists/packed_final_p25

    Run from the workspace ($OMEN_WORK), or give absolute paths.

Outputs
-------
    <prefix>_{heavy,light,cpu,amortized}.txt   -- empty classes are not written

Author: Shrenik Zinage
"""

from __future__ import annotations

import argparse
import glob
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
HEAVY = {"bcd"}                     # One cell per GPU.
LIGHT = ["svidag", "dibs"]          # One cell of each per GPU.
CPU = ["bayesdag", "dds"]           # One cell of each per CPU task.


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def interleave(queues: Dict[str, List[str]]) -> List[str]:
    """
    Packs one cell of each method per line until every queue is empty.

    Args:
        queues: Mapping method -> its cells, in order (consumed)

    Returns:
        Packed lines
    """
    lines = []
    while any(queues.values()):
        lines.append(";".join(queue.pop(0) for queue in queues.values() if queue))
    return lines


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    """Parses the command line and writes the packed cell lists."""
    parser = argparse.ArgumentParser(description="Pack benchmark cells into array-task lines.")
    parser.add_argument("--lists", nargs="+", required=True)
    parser.add_argument("--conditions", nargs="+", required=True)
    parser.add_argument("--methods", nargs="*", default=None)
    parser.add_argument("--amortized-per-line", type=int, default=4)
    parser.add_argument("--out-prefix", required=True)
    args = parser.parse_args()

    # Cells of the requested conditions (and methods), per method
    cells: Dict[str, List[str]] = defaultdict(list)
    for pattern in args.lists:
        for list_file in sorted(glob.glob(pattern)):
            with open(list_file) as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    slug, _stage, condition, _n, _config, _reps = line.split()
                    if condition in args.conditions and (args.methods is None
                                                         or slug in args.methods):
                        cells[slug].append(line)

    heavy = [line for slug in sorted(cells) if slug in HEAVY for line in cells[slug]]
    light = interleave({slug: list(cells.get(slug, [])) for slug in LIGHT})
    cpu = interleave({slug: list(cells.get(slug, [])) for slug in CPU})
    amortized_cells = [line for slug in sorted(cells)
                       if slug not in HEAVY and slug not in LIGHT and slug not in CPU
                       for line in cells[slug]]
    per_line = args.amortized_per_line
    amortized = [";".join(amortized_cells[i:i + per_line])
                 for i in range(0, len(amortized_cells), per_line)]

    for name, lines in (("heavy", heavy), ("light", light), ("cpu", cpu),
                        ("amortized", amortized)):
        if lines:
            out = Path(f"{args.out_prefix}_{name}.txt")
            out.write_text("\n".join(lines) + "\n")
            num_cells = sum(line.count(";") + 1 for line in lines)
            print(f"{out}: {len(lines)} tasks, {num_cells} cells")
    return 0


if __name__ == "__main__":
    sys.exit(main())
