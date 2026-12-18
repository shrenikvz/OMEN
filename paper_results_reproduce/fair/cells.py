"""
Benchmark conditions and disjoint search / final splits
=======================================================

This module defines every dataset of the benchmark: the conditions, the
sample-size grid, the replicate ids of the search and final splits, and the
functions that build one dataset (a ``Cell``) from (condition, n, replicate).

In-distribution conditions and the 50-variable shift condition use the
case generators (``case_2/common.py`` for linear p = 25,
``case_3/common.py`` for nonlinear p = 25, ``case_5/common.py`` for linear
p = 50: ER with a fixed edge count oriented by a random order, weights
+-U[0.3, 0.7], N(0, 1) noise).  Their seeds are a hash of (scenario label, n,
replicate), so the final split uses replicates 0-4 and the search split uses
replicates 100-103, which are disjoint by construction.

The other shift conditions use ``omen.simulator`` with the seed namespace
"bench-shift".  The meta-training corpora use a different namespace (see
``omen.corpus``), so no test graph or dataset is shared with meta-training.
Sachs uses disjoint row partitions.

SynTReN (decision D-030) uses the ten fixed datasets of Lachapelle et al.
(2019), 20 genes and 500 samples each, that BCNP reports; the replicate id is
the dataset id 1-10.  It is a shift condition of the nonlinear p = 25 group:
nothing is tuned on it and every dataset is a final cell.

All returned graphs use the scorer convention A[i, j] = 1 meaning j -> i,
because that is what the shared scoring path expects.

Usage
-----
    from fair.cells import get_cell, sachs_cell, syntren_cell

    cell = get_cell("lin_er_p25", n=100, rep=0)   # cell.X [100, 25]
    sachs = sachs_cell(split=2)
    syn = syntren_cell(1)                         # syn.X [500, 20]

Author: Shrenik Zinage
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np

# ---------------------------------------------------------------------------
# Path plumbing -- make omen, the baselines and the case_N modules importable.
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
_SVIDAG = _REPO / "other_algorithms" / "codes_jax" / "svidag"
for p in (str(_REPO / "src"), str(_SVIDAG), str(_HERE.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------
N_GRID = [10, 32, 100, 316, 1000, 3162, 10000]   # Final-stage sample sizes (in-distribution).
SEARCH_N = [100, 1000]                           # Search-stage sample sizes.
FINAL_REPS = [0, 1, 2, 3, 4]                     # Replicates of the final split.
SEARCH_REPS = [100, 101, 102, 103]               # Replicates of the search split.


# ---------------------------------------------------------------------------
# Conditions
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Condition:
    """One benchmark condition: a data-generating setting and how it is scored."""
    name: str
    p: int                  # number of variables
    s: int                  # number of edges
    mechanism: str          # linear | nonlinear | gp | mim
    graph: str = "er"       # er | sf
    noise: str = "gaussian"
    scoring: str = "cpdag"  # cpdag for linear-Gaussian, dag otherwise
    family: str = "in"      # in | shift | real
    train_class: str = "linear"   # meta-training class the meta-learners use here
    train_p: int = 25             # meta-training dimension the meta-learners use here


CONDITIONS: Dict[str, Condition] = {c.name: c for c in [
    # In-distribution (cases 2 and 3)
    Condition("lin_er_p25", 25, 40, "linear", scoring="cpdag",
              train_class="linear", train_p=25),
    Condition("nl_er_p25", 25, 40, "nonlinear", scoring="dag",
              train_class="nonlinear", train_p=25),
    # Shift: graph family, density, mechanism class, noise, dimension
    Condition("lin_sf_p25", 25, 40, "linear", graph="sf", scoring="cpdag", family="shift",
              train_class="linear", train_p=25),
    Condition("nl_sf_p25", 25, 40, "nonlinear", graph="sf", scoring="dag", family="shift",
              train_class="nonlinear", train_p=25),
    Condition("lin_dense_p25", 25, 75, "linear", scoring="cpdag", family="shift",
              train_class="linear", train_p=25),
    Condition("nl_dense_p25", 25, 75, "nonlinear", scoring="dag", family="shift",
              train_class="nonlinear", train_p=25),
    Condition("gp_er_p25", 25, 40, "gp", scoring="dag", family="shift",
              train_class="nonlinear", train_p=25),
    Condition("nl_on_lin_p25", 25, 40, "nonlinear", scoring="dag", family="shift",
              train_class="linear", train_p=25),
    Condition("lin_gumbel_p25", 25, 40, "linear", noise="gumbel", scoring="dag", family="shift",
              train_class="linear", train_p=25),
    Condition("lin_er_p50_from25", 50, 80, "linear", scoring="cpdag", family="shift",
              train_class="linear", train_p=25),
]}
SHIFT_N = [100, 1000]                            # Shift-condition sample sizes.


# ---------------------------------------------------------------------------
# Cells
# ---------------------------------------------------------------------------
@dataclass
class Cell:
    """One benchmark dataset with its ground truth."""
    X: np.ndarray            # [n, p] float32, raw (every method standardizes it itself)
    true_adj: np.ndarray     # [p, p] int32, scorer convention (j -> i)
    true_cpdag: np.ndarray   # [p, p] int32, scorer convention
    condition: str
    n: int
    rep: int


def _repo_cell(cond: Condition, n: int, rep: int) -> Cell:
    """
    Builds a cell with the case generators.

    The generators of the in-distribution data: case_2 (linear p = 25),
    case_3 (nonlinear p = 25) and case_5 (linear p = 50).

    Args:
        cond: The condition (ER graph, Gaussian noise, linear or nonlinear)
        n: Number of samples
        rep: Replicate id

    Returns:
        The cell, with X [n, p] and graphs in the scorer convention
    """
    import importlib
    case = {("linear", 25): "case_2", ("nonlinear", 25): "case_3",
            ("linear", 50): "case_5"}[(cond.mechanism, cond.p)]
    cm = importlib.import_module(f"{case}.common")
    label = f"ER_p{cond.p}_s{cond.s}"
    scen = cm.GraphScenario(label=label, p=cond.p, s=cond.s, sem_type=cond.mechanism)
    ds = cm.generate_dataset(scen, n, rep)
    # case_3 datasets carry no CPDAG; compute it as the other paths do
    # (dag_to_cpdag takes i -> j and the result is transposed back to j -> i).
    cp = getattr(ds, "true_cpdag", None)
    if cp is None:
        from omen.metrics import dag_to_cpdag
        cp = dag_to_cpdag(ds.true_adj.T).T
    return Cell(ds.X, ds.true_adj.astype(np.int32), np.asarray(cp).astype(np.int32),
                cond.name, n, rep)


def _shift_cell(cond: Condition, n: int, rep: int) -> Cell:
    """
    Builds a cell with the OMEN simulator (seed namespace "bench-shift").

    Args:
        cond: The condition
        n: Number of samples
        rep: Replicate id

    Returns:
        The cell, with X [n, p] and graphs in the scorer convention
    """
    from omen.metrics import dag_to_cpdag
    from omen.simulator import SimSpec, simulate, stable_seed
    spec = SimSpec(p=cond.p, m_min=cond.s, m_max=cond.s, mechanism=cond.mechanism,
                   graph=cond.graph, noise=cond.noise, n=n, standardize=False)
    X, G, _ = simulate(spec, stable_seed("bench-shift", cond.name, n, rep))
    A = G.T.astype(np.int32)                      # i -> j  to  scorer   j -> i
    return Cell(X, A, dag_to_cpdag(G).T.astype(np.int32), cond.name, n, rep)


def get_cell(condition: str, n: int, rep: int) -> Cell:
    """
    Builds the dataset of one synthetic (condition, n, replicate) cell.

    Args:
        condition: Name of a condition in ``CONDITIONS``
        n: Number of samples
        rep: Replicate id (0-4 final split, 100-103 search split)

    Returns:
        The cell, with X [n, p] and graphs in the scorer convention
    """
    cond = CONDITIONS[condition]
    # ER graphs with Gaussian noise at the in-distribution edge counts come from the
    # case generators; everything else comes from the OMEN simulator.
    repo_like = (cond.graph == "er" and cond.noise == "gaussian"
                 and cond.mechanism in ("linear", "nonlinear")
                 and cond.p in (25, 50) and cond.s == {25: 40, 50: 80}[cond.p])
    if repo_like:
        return _repo_cell(cond, n, rep)
    return _shift_cell(cond, n, rep)


def split_manifest(stage: str) -> List[dict]:
    """
    Lists every cell of a stage.

    Args:
        stage: ``"search"`` or ``"final"``

    Returns:
        One dict per cell: ``{"condition", "n", "rep"}`` for synthetic cells
        and ``{"condition": "sachs", "split"}`` for Sachs partitions
    """
    rows = []
    reps = FINAL_REPS if stage == "final" else SEARCH_REPS
    for name, cond in CONDITIONS.items():
        if stage == "search":
            ns = SEARCH_N if cond.family == "in" else []
        else:
            ns = N_GRID if cond.family == "in" else SHIFT_N
        for n in ns:
            for r in reps:
                rows.append({"condition": name, "n": n, "rep": r})
    if stage == "search":
        rows += [{"condition": "sachs", "split": k} for k in (0, 1)]
    else:
        rows += [{"condition": "sachs", "split": k} for k in range(2, 10)]
        rows += [{"condition": "syntren", "split": k} for k in SYNTREN_IDS]
    return rows


def sachs_cell(split: int) -> Cell:
    """
    Builds one Sachs cell.

    The pooled Sachs data is cut into a seeded, disjoint 10-way row partition;
    each split id selects one part.

    Args:
        split: Partition id (0-1 search split, 2-9 final split)

    Returns:
        The cell, with X [n_split, 11] and graphs in the scorer convention
    """
    from omen.metrics import dag_to_cpdag
    from case_4 import common as c4
    data = c4.load_sachs_full()
    X = np.asarray(data.X, np.float32)
    rng = np.random.default_rng(20261016)
    perm = rng.permutation(X.shape[0])
    parts = np.array_split(perm, 10)
    A = np.asarray(data.true_adj, np.int32)
    return Cell(X[parts[split]], A, dag_to_cpdag(A.T).T.astype(np.int32), "sachs",
                len(parts[split]), split)


# ---------------------------------------------------------------------------
# SynTReN (D-030)
# ---------------------------------------------------------------------------
SYNTREN_IDS = list(range(1, 11))                 # Dataset ids, all in the final split.
SYNTREN_P = 20
# Source: data/syntren_p20.zip of github.com/kurowasan/GraN-DAG at commit
# d86ab59325730d742d67b4a1c964bde5145a9b9c, sha256 ff866971...dc29fe51.
SYNTREN_SOURCE = ("github.com/kurowasan/GraN-DAG@d86ab59325730d742d67b4a1c964bde5145a9b9c"
                  ":data/syntren_p20.zip")


def syntren_dir() -> Path:
    """
    Returns the directory with ``data<i>.npy`` and ``DAG<i>.npy``.

    ``$OMEN_SYNTREN_DIR`` if set, else ``$OMEN_WORK/data/syntren/npy``.
    """
    import os
    env = os.environ.get("OMEN_SYNTREN_DIR")
    if env:
        return Path(env)
    from paths import WORK
    return Path(WORK) / "data" / "syntren" / "npy"


def syntren_cell(dataset: int) -> Cell:
    """
    Builds one SynTReN cell.

    The GraN-DAG files store the graph with A[i, j] = 1 meaning i -> j; this
    was checked on the Sachs graph shipped in the same repository (Raf -> Mek,
    Mek -> Erk, PKA -> Raf), so the graph is transposed to the scorer
    convention here.

    Args:
        dataset: Dataset id, 1-10

    Returns:
        The cell, with X [500, 20] (raw expression levels) and graphs in the
        scorer convention
    """
    from omen.metrics import dag_to_cpdag
    if dataset not in SYNTREN_IDS:
        raise ValueError(f"SynTReN dataset id {dataset} not in {SYNTREN_IDS}.")
    d = syntren_dir()
    X = np.load(d / f"data{dataset}.npy", allow_pickle=False).astype(np.float32)
    G = np.load(d / f"DAG{dataset}.npy", allow_pickle=False).astype(np.int32)   # i -> j
    if X.shape[1] != SYNTREN_P or G.shape != (SYNTREN_P, SYNTREN_P):
        raise ValueError(f"SynTReN dataset {dataset}: X {X.shape}, DAG {G.shape}.")
    A = G.T.copy()                                  # i -> j  to  scorer   j -> i
    return Cell(X, A, dag_to_cpdag(G).T.astype(np.int32), "syntren", X.shape[0], dataset)


# Conditions that are fixed datasets (no sample size; replicate = split or dataset id).
FIXED_CONDITIONS = ("sachs", "syntren")
