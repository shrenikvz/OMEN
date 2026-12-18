#!/usr/bin/env python
"""
Run one benchmark cell
======================

A cell is (method, stage, condition, n, configuration); it is run over a list
of replicates.

Per replicate we build the dataset (``fair.cells.get_cell``, or
``sachs_cell(split)`` for Sachs), run the method on the raw data, score the
samples with ``fair.score.score`` and write ``rep<r>.json`` atomically (a
temporary file followed by ``os.replace``).

* Existing ``rep<r>.json`` files are skipped, so a rerun resumes.
* A failing method call writes ``rep<r>.failed.json`` with the traceback and
  the remaining replicates still run; the exit status is 1 if any replicate
  failed.
* When every requested replicate has a ``rep<r>.json``, ``summary.json`` (mean
  and standard error over replicates) is written.
* The per-replicate seed is a hash of (method, condition, n, replicate),
  shared by all configurations of the method.

Usage
-----
    python -m fair.run_cell --method M --stage search|final --condition C --n N \\
        --reps 100,101,102,103 --config-index K [--config-json FILE] [--out DIR]

    For Sachs, --n is not needed and --reps are split ids; for SynTReN, --n is
    not needed and --reps are dataset ids (1-10).

Outputs
-------
    <out>/rep<r>.json          -- metrics, run record and posterior summary
    <out>/rep<r>.failed.json   -- error and traceback of a failed replicate
    <out>/summary.json         -- mean and standard error over the replicates

    Default <out>:
    $OMEN_WORK/results/bench/<stage>/<method slug>/<condition>/n<N>/cfg<K>/
    (for Sachs and SynTReN the directory level n<N> is "nsplit").

Author: Shrenik Zinage
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import socket
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

import numpy as np

if __package__ in (None, ""):                      # allow `python fair/run_cell.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "fair"

from .adapters.common import PROJECT_DIR  # noqa: E402

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SCHEMA = "fair-bench-rep/1"           # Schema tag of rep<r>.json.
CELL_SCHEMA = "fair-bench-cell/1"     # Schema tag of summary.json.

# Seed keys of the paper's runs.  The paper's benchmark was run under the
# method's former name, and the replicate seed hashes the method's name, so
# these five methods keep that name INSIDE THE SEED HASH ONLY.  With
# this mapping a rerun draws the same seeds as the paper's runs; every other
# method hashes its own slug.  Changing an entry changes every replicate seed
# of that method.
SEED_KEYS: Dict[str, str] = {
    "omen": "acorn",
    "omen_abl_pl": "acorn_abl_pl",
    "omen_abl_oi": "acorn_abl_oi",
    "omen_abl_k1": "acorn_abl_k1",
    "omen_abl_marginal": "acorn_abl_marginal",
}


# ---------------------------------------------------------------------------
# Seeds and paths
# ---------------------------------------------------------------------------
def rep_seed(method_slug: str, condition: str, n: Union[int, str], rep: int) -> int:
    """
    Returns the seed of one replicate.

    The seed is the first 31 bits of SHA-256("<seed key>|<condition>|<n>|<rep>"),
    where the seed key is ``SEED_KEYS[method_slug]`` if present and the slug
    itself otherwise.

    Args:
        method_slug: Method slug, e.g. ``"omen"`` or ``"dds"``
        condition: Condition name
        n: Number of samples, or the string ``"split"`` for Sachs
        rep: Replicate id (Sachs: split id)

    Returns:
        Seed in [0, 2**31)
    """
    seed_key = SEED_KEYS.get(method_slug, method_slug)
    digest = hashlib.sha256(f"{seed_key}|{condition}|{n}|{rep}".encode()).hexdigest()
    return int(digest[:8], 16) & 0x7FFFFFFF


def default_out(stage: str, slug: str, condition: str, n: Optional[int], k: int) -> Path:
    """
    Returns the default result directory of a cell.

    Args:
        stage: ``"search"`` or ``"final"``
        slug: Method slug
        condition: Condition name
        n: Number of samples (ignored for Sachs)
        k: Configuration index

    Returns:
        ``$OMEN_WORK/results/bench/<stage>/<slug>/<condition>/n<N>/cfg<k>``
    """
    ntag = "nsplit" if condition in ("sachs", "syntren") else f"n{n}"
    return PROJECT_DIR / "results" / "bench" / stage / slug / condition / ntag / f"cfg{k}"


# ---------------------------------------------------------------------------
# Atomic JSON output
# ---------------------------------------------------------------------------
def atomic_write_json(path: Path, obj: Any) -> None:
    """
    Writes JSON so that a reader never sees a partial file.

    The data goes to a temporary file in the same directory, is flushed to
    disk, and is then moved over the target with ``os.replace``.  If writing
    fails, the target keeps its old content and the temporary file is removed.

    Args:
        path: Target file
        obj: JSON-serialisable object (NumPy scalars, arrays and paths are
            converted)
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with open(tmp, "w") as f:
            json.dump(obj, f, indent=1, default=_json_default)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _json_default(o: Any) -> Any:
    """Converts NumPy scalars, arrays and paths for ``json.dump``."""
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return repr(o)


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------
def posterior_summary(samples: np.ndarray, convention: str) -> Dict:
    """
    Summarises the posterior samples of one replicate.

    Args:
        samples: Binary graph samples [S, p, p]
        convention: ``"i_to_j"`` or ``"j_to_i"``

    Returns:
        Dict with the edge-frequency matrix in the scorer convention
        (A[i, j] = 1 means j -> i), the number of samples, the number of
        distinct graphs among them and the mean edge count
    """
    A = np.asarray(samples).astype(np.uint8)
    if convention == "i_to_j":
        A = np.transpose(A, (0, 2, 1))
    S = A.shape[0]
    freq = A.mean(0)
    uniq = len({a.tobytes() for a in A})
    return {"convention": "j_to_i (A[i, j] = 1 means j -> i)", "num_samples": int(S),
            "edge_freq": np.round(freq, 4).tolist(), "unique_graphs": int(uniq),
            "mean_edges": float(A.sum((1, 2)).mean())}


def summarize(records: List[Dict]) -> Dict:
    """
    Computes the mean and standard error of every metric over replicates.

    Args:
        records: The ``rep<r>.json`` records of one cell

    Returns:
        ``{metric: {"mean", "se", "n"}}`` for every numeric metric and for
        ``wall_s``; NaN and missing values are left out of a metric's count
    """
    keys = sorted({k for r in records for k, v in r["metrics"].items()
                   if isinstance(v, (int, float)) and not isinstance(v, bool)})
    out = {}
    for k in keys + ["wall_s"]:
        vals = [r["info"].get("wall_s") if k == "wall_s" else r["metrics"].get(k)
                for r in records]
        vals = [float(v) for v in vals
                if v is not None and not (isinstance(v, float) and math.isnan(v))]
        if not vals:
            out[k] = {"mean": None, "se": None, "n": 0}
            continue
        mean = float(np.mean(vals))
        se = float(np.std(vals, ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else 0.0
        out[k] = {"mean": mean, "se": se, "n": len(vals)}
    return out


# ---------------------------------------------------------------------------
# Cells
# ---------------------------------------------------------------------------
def build_cell(condition: str, n: Optional[int], rep: int):
    """
    Builds the dataset of one replicate.

    Args:
        condition: ``"sachs"`` or a name in ``fair.cells.CONDITIONS``
        n: Number of samples (required for synthetic conditions)
        rep: Replicate id (Sachs: split id)

    Returns:
        A ``fair.cells.Cell``
    """
    from . import cells
    if condition == "sachs":
        return cells.sachs_cell(int(rep))
    if condition == "syntren":
        return cells.syntren_cell(int(rep))
    if n is None:
        raise ValueError("--n is required for synthetic conditions.")
    return cells.get_cell(condition, int(n), int(rep))


def run_cell(method, stage: str, condition: str, n: Optional[int], reps: List[int],
             config_index: int, out_dir: Path, config: Optional[Dict] = None,
             num_samples: int = 1000, cell_fn: Callable = build_cell,
             score_fn: Optional[Callable] = None, log: Callable = print) -> int:
    """
    Runs one cell over its replicates (used by the CLI and the tests).

    Args:
        method: Method name or slug, or a ``MethodSpec``
        stage: ``"search"`` or ``"final"``
        condition: Condition name
        n: Number of samples (None for Sachs)
        reps: Replicate ids (Sachs: split ids)
        config_index: Index into the method's grid for this group
        out_dir: Result directory
        config: Explicit configuration; replaces the grid entry when given
        num_samples: Number of posterior graph samples per replicate
        cell_fn: Function (condition, n, rep) -> Cell
        score_fn: Scorer; ``fair.score.score`` when None
        log: Function that receives the progress lines

    Returns:
        Number of failed replicates
    """
    from .methods import group_of, get_method, p_of
    spec = get_method(method) if isinstance(method, str) else method
    if score_fn is None:
        from .score import score as score_fn
    group = group_of(condition)
    if config is None:
        grid = spec.grid(group)
        if not 0 <= config_index < len(grid):
            raise IndexError(f"{spec.name}/{group}: config index {config_index} outside grid "
                             f"of {len(grid)}.")
        config = grid[config_index]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_failed = 0
    for rep in reps:
        path = out_dir / f"rep{rep}.json"
        failed_path = out_dir / f"rep{rep}.failed.json"
        # Resume: a replicate that already has its result is not run again
        if path.exists():
            log(f"[run_cell] skip rep {rep}: {path} exists")
            continue
        fixed = condition in ("sachs", "syntren")       # fixed datasets: no sample size
        seed = rep_seed(spec.slug, condition, "split" if fixed else n, rep)
        base = {"schema": SCHEMA, "method": spec.name, "slug": spec.slug, "stage": stage,
                "condition": condition, "group": group, "n_requested": n, "rep": int(rep),
                "config_index": int(config_index), "config": config, "seed": seed,
                "host": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                "python": platform.python_version(),
                "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        try:
            # Dataset -> posterior samples -> metrics
            cell = cell_fn(condition, n, rep)
            p = cell.X.shape[1]
            if condition != "sachs":
                assert p == p_of(condition), f"cell has {p} variables, condition {condition}"
            A, conv, info = spec.run(cell.X, p, group, config, seed, num_samples)
            metrics = score_fn(A, conv, cell.true_adj, cell.true_cpdag)
            record = {**base, "n": int(cell.n), "p": int(p), "metrics": metrics, "info": info,
                      "posterior": posterior_summary(A, conv),
                      "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
            atomic_write_json(path, record)
            if failed_path.exists():
                failed_path.unlink()
            log(f"[run_cell] {spec.name} {condition} n={cell.n} rep={rep} cfg{config_index}: "
                f"wall {info.get('wall_s', float('nan')):.1f}s on {info.get('device_kind')} | "
                + " ".join(f"{k}={metrics[k]:.4g}" for k in
                           ("cpdag_entry_Brier", "repo_dag_Brier", "repo_dag_E_SHD", "mean_edges")
                           if isinstance(metrics.get(k), (int, float))))
        except Exception as e:  # noqa: BLE001
            # A failure is recorded and the remaining replicates still run
            n_failed += 1
            atomic_write_json(failed_path, {**base, "error": f"{type(e).__name__}: {e}",
                                            "traceback": traceback.format_exc(),
                                            "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
            log(f"[run_cell] FAILED rep {rep}: {type(e).__name__}: {e}")

    # The cell summary is written once every requested replicate has scored
    done = [out_dir / f"rep{r}.json" for r in reps]
    if all(pth.exists() for pth in done):
        records = [json.loads(pth.read_text()) for pth in done]
        atomic_write_json(out_dir / "summary.json", {
            "schema": CELL_SCHEMA, "method": spec.name, "stage": stage,
            "condition": condition, "group": group, "n_requested": n, "reps": list(reps),
            "config_index": int(config_index), "config": config,
            "metrics": summarize(records)})
    return n_failed


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    """Parses the command line and runs the cell; returns the exit status."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", required=True)
    parser.add_argument("--stage", required=True, choices=["search", "final"])
    parser.add_argument("--condition", required=True)
    parser.add_argument("--n", type=int, default=None)
    parser.add_argument("--reps", required=True,
                        help="comma-separated replicate (or Sachs split) ids")
    parser.add_argument("--config-index", type=int, required=True)
    parser.add_argument("--config-json", default=None,
                        help="explicit config (e.g. the selected one for the final stage)")
    parser.add_argument("--num-samples", type=int, default=1000)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    from .methods import get_method
    spec = get_method(args.method)
    reps = [int(r) for r in args.reps.split(",") if r.strip()]
    config = json.loads(Path(args.config_json).read_text()) if args.config_json else None
    out = (Path(args.out) if args.out
           else default_out(args.stage, spec.slug, args.condition, args.n, args.config_index))
    print(f"[run_cell] {spec.name} stage={args.stage} cond={args.condition} n={args.n} "
          f"reps={reps} cfg={args.config_index} -> {out}", flush=True)
    n_failed = run_cell(spec, args.stage, args.condition, args.n, reps, args.config_index, out,
                        config=config, num_samples=args.num_samples)
    return 1 if n_failed else 0


if __name__ == "__main__":
    sys.exit(main())
