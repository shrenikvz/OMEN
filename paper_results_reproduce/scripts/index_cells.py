#!/usr/bin/env python
"""
Index a cell list after an array run
====================================

For every replicate of every cell in a cell list we record its status, the
exit code of its process and the SHA-256 of its result file.  The index is
what ``aggregate.py`` reads, so a summary only ever contains replicates whose
result file was hashed here.

Statuses:

    * ``scored``   -- ``rep<r>.json`` exists
    * ``timeout``  -- exit code 124 (the per-replicate wall-time cap)
    * ``failed``   -- ``rep<r>.failed.json`` exists or the exit code is not 0
    * ``missing``  -- no result and no exit code (the job was lost)

Usage
-----
    python index_cells.py <cell_list> <index_out> [--sbatch-exit CODE]

    A cell-list line holds one or more cells separated by ";", each
    "<slug> <stage> <condition> <n or -> <config_index> <reps>".

Outputs
-------
    <index_out>   -- {"list", "sbatch_exit", "counts", "cells"}; written
                     atomically.  The exit status is 0 once it is written.

Author: Shrenik Zinage
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

# ---------------------------------------------------------------------------
# Path plumbing: paper_results_reproduce/ holds paths.py.
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paths import WORK  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
TIMEOUT_EXIT = 124          # Exit code of `timeout` when the cap is reached.


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def sha256_of(path: Path) -> str:
    """Returns the SHA-256 of a file as a hexadecimal string."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    """Parses the command line and writes the index of a cell list."""
    parser = argparse.ArgumentParser(description="Index a cell list after an array run.")
    parser.add_argument("list")
    parser.add_argument("out")
    parser.add_argument("--sbatch-exit", type=int, default=0)
    args = parser.parse_args()

    cells: List[Dict] = []
    counts = {"scored": 0, "failed": 0, "timeout": 0, "missing": 0}
    with open(args.list) as fh:
        entries = [cell.strip() for line in fh for cell in line.split(";") if cell.strip()]

    for entry in entries:
        slug, stage, condition, n, config, reps = entry.split()
        cell_dir = (WORK / "results/bench" / stage / slug / condition
                    / f"n{n.replace('-', 'split')}" / f"cfg{config}")
        rows = []
        for rep in reps.split(","):
            rep_file = cell_dir / f"rep{rep}.json"
            failed_file = cell_dir / f"rep{rep}.failed.json"
            exit_file = cell_dir / f"rep{rep}.exit"
            exit_code: Optional[int] = None
            if exit_file.exists() and exit_file.read_text().strip():
                exit_code = int(exit_file.read_text().strip())

            digest: Optional[str] = None
            if rep_file.exists():
                status = "scored"
                digest = sha256_of(rep_file)
            elif exit_code == TIMEOUT_EXIT:
                status = "timeout"
            elif failed_file.exists() or (exit_code not in (None, 0)):
                status = "failed"
                digest = sha256_of(failed_file) if failed_file.exists() else None
            else:
                status = "missing"
            counts[status] += 1
            rows.append({"rep": rep, "status": status, "exit": exit_code, "sha256": digest,
                         "path": str(rep_file.relative_to(WORK)) if rep_file.exists() else None})
        cells.append({"method": slug, "stage": stage, "condition": condition, "n": n,
                      "config": int(config), "reps": rows})

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps({"list": args.list, "sbatch_exit": args.sbatch_exit,
                               "counts": counts, "cells": cells}, indent=2))
    os.replace(tmp, out)
    print(json.dumps(counts))
    return 0


if __name__ == "__main__":
    sys.exit(main())
