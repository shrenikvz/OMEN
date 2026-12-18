#!/usr/bin/env python
"""
List the replicates that were killed by a memory limit
======================================================

We print the replicates of index files that were killed by a memory limit of
the allocation, and move their old ``.exit`` / ``.log`` / ``.failed.json``
files to ``results/bench/oom_superseded/`` so that the rerun starts clean.

Two kinds:

    * host -- status ``failed`` with exit code 137 (SIGKILL from the cgroup
      out-of-memory killer at the ``--mem`` limit of the task).  Printed one
      cell per line with only those replicates.
    * gpu  -- status ``failed`` whose log reports an XLA RESOURCE_EXHAUSTED or
      CUDA out-of-memory error.  Packing runs up to two cells and ten
      replicates on one GPU, so these failures come from sharing the GPU, not
      from the method.  Printed one replicate per line, so that the rerun
      runs each replicate alone on a GPU.

Like a Slurm time-limit kill, both are limits of the allocation we chose and
not of the method, so these replicates get one rerun (``run_final_group.sh``)
with the same 12 h cap per replicate.  Other failed and timed-out replicates
are final and are not rerun.

Usage
-----
    python oom_cells.py results/bench/index/final_p25_cpu.json > retry_oom_cpu.txt

Author: Shrenik Zinage
"""

from __future__ import annotations

import json
import shutil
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
HOST_OOM_EXIT = 137         # 128 + SIGKILL.
GPU_OOM_MARKERS = ("RESOURCE_EXHAUSTED: Out of memory", "CUDA out of memory",
                   "CUDA_ERROR_OUT_OF_MEMORY")
LOG_TAIL_CHARS = 20000      # Only the end of a log is searched.
SUPERSEDED_SUFFIXES = (".exit", ".log", ".failed.json")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def cell_dir(cell: Dict[str, Any]) -> Path:
    """
    Returns the result directory of an index cell.

    Args:
        cell: Cell entry of an index file

    Returns:
        ``$OMEN_WORK/results/bench/<stage>/<method>/<condition>/n<N>/cfg<k>``
    """
    n = "split" if cell["n"] in (None, "-") else cell["n"]
    return (WORK / "results/bench" / cell["stage"] / cell["method"] / cell["condition"]
            / f"n{n}" / f"cfg{cell['config']}")


def is_gpu_oom(directory: Path, rep: str) -> bool:
    """
    Returns True when the log of a replicate ends with a GPU out-of-memory
    error.

    Args:
        directory: Result directory of the cell
        rep: Replicate id

    Returns:
        Whether one of ``GPU_OOM_MARKERS`` occurs in the tail of the log
    """
    log = directory / f"rep{rep}.log"
    if not log.exists():
        return False
    text = log.read_text(errors="replace")[-LOG_TAIL_CHARS:]
    return any(marker in text for marker in GPU_OOM_MARKERS)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(index_files: List[str]) -> int:
    """Prints one cell-list line per replicate killed by a memory limit."""
    for index_file in index_files:
        with open(index_file) as fh:
            cells = json.load(fh)["cells"]
        for cell in cells:
            directory = cell_dir(cell)
            failed = [rep["rep"] for rep in cell["reps"] if rep["status"] == "failed"]
            host = [rep["rep"] for rep in cell["reps"]
                    if rep["status"] == "failed" and rep.get("exit") == HOST_OOM_EXIT]
            gpu = [rep for rep in failed if rep not in host and is_gpu_oom(directory, rep)]
            if not host and not gpu:
                continue

            # Move the files of the killed attempt aside
            superseded = (WORK / "results/bench/oom_superseded"
                          / directory.relative_to(WORK / "results/bench"))
            superseded.mkdir(parents=True, exist_ok=True)
            for rep in host + gpu:
                for suffix in SUPERSEDED_SUFFIXES:
                    old = directory / f"rep{rep}{suffix}"
                    if old.exists():
                        shutil.move(str(old), str(superseded / old.name))

            n = cell["n"] if cell["n"] is not None else "-"
            head = f'{cell["method"]} {cell["stage"]} {cell["condition"]} {n} {cell["config"]}'
            if host:
                print(f'{head} {",".join(map(str, host))}')
            for rep in gpu:
                print(f"{head} {rep}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
