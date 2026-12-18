#!/usr/bin/env python
"""
Case 4: shared utilities (Sachs data and adjacency conventions)
===============================================================

This module holds what the benchmark shares across methods for the Sachs
dataset and for scoring:

    * Sachs data loader: the full pooled dataset, without any split (the
      benchmark makes its own row partitions in ``fair/cells.py``).
    * Relaxed-adjacency thresholding / diagonal cleaning.
    * Convention normalisation (every method's output is converted to
      the scorer's ``A[i,j]=1 means j -> i`` convention before metrics).

Author: Shrenik Zinage
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
import networkx as nx

# ---------------------------------------------------------------------------
# Path plumbing: make omen and the SVI-DAG baseline importable whether this file is
# executed from the repo root, from case_4/, or from a job scheduler.
# ---------------------------------------------------------------------------
_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
_SRC_ROOT = _REPO_ROOT / "src"
_SVIDAG_ROOT = _REPO_ROOT / "other_algorithms" / "codes_jax" / "svidag"
for _root in (_SRC_ROOT, _SVIDAG_ROOT):
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))

from omen.metrics import dag_to_cpdag  # noqa: E402  (path set above)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
THRESHOLD_DEFAULT = 0.5               # For relaxed outputs only; binary
                                      # samples pass through unchanged.


# ===========================================================================
# Sachs data loading (split-aware)
# ===========================================================================
@dataclass
class SachsData:
    """Container for the full Sachs dataset BEFORE any train/test split."""
    X: np.ndarray                # [N_total, d] original (unscaled) observations
    true_adj: np.ndarray         # [d, d] ground-truth DAG, scorer convention (j->i)
    true_cpdag: np.ndarray       # [d, d] ground-truth CPDAG, scorer convention
    node_names: List[str]
    num_nodes: int


def load_sachs_full(data_path: Optional[str] = None) -> SachsData:
    """
    Load the full Sachs dataset without applying any train/test split.

    No rows are held out here: the benchmark uses its own row partitions.

    ``data_path=None`` (the default) reads the 7,466-row full dataset bundled
    with cdt -- all perturbation conditions pooled -- which is the setting
    of every reported Sachs number.  Passing a path instead reads that
    tab-separated file; note that
    the 853-row observational subset in ``data/sachs/`` is a *different*
    dataset, not another route to the same one.

    Ground truth convention: the scorer uses ``A[i,j]=1 means j -> i``.
    NetworkX's ``to_numpy_array`` uses ``A[i,j]=1 means i -> j``, so we
    transpose once at load time.
    """
    # Prefer cdt.data.load_dataset when cdt imports cleanly.  If cdt's
    # top-level import fails (e.g. torch was uninstalled -- cdt.utils.io
    # does `from torch.utils.data import Dataset` unconditionally at module
    # load time), fall back to reading the Sachs resource files that ship
    # inside the cdt package directly.  This keeps the loader working in
    # torch-free environments without reinstalling the 300MB torch wheel.
    def _cdt_load_sachs_direct():
        """Return (dataframe, nx.DiGraph) exactly like cdt.data.load_dataset('sachs')."""
        import importlib.util as _ilu
        spec = _ilu.find_spec("cdt")
        if spec is None or spec.submodule_search_locations is None:
            raise ImportError("cdt package not found on sys.path")
        cdt_dir = Path(list(spec.submodule_search_locations)[0])
        data_csv = cdt_dir / "data" / "resources" / "cyto_full_data.csv"
        target_csv = cdt_dir / "data" / "resources" / "cyto_full_target.csv"
        df = pd.read_csv(data_csv)
        edges = pd.read_csv(target_csv)  # columns: Cause, Effect
        g = nx.DiGraph()
        g.add_nodes_from(df.columns.tolist())
        for _, row in edges.iterrows():
            g.add_edge(row["Cause"], row["Effect"])
        return df, g

    try:
        from cdt.data import load_dataset as _cdt_load
    except ImportError:
        _cdt_load = lambda name: _cdt_load_sachs_direct() if name == "sachs" else (  # noqa: E731
            _ for _ in ()).throw(ValueError(f"Unsupported dataset: {name}"))

    # -- observations --
    df_cdt, graph = _cdt_load("sachs")
    df_cdt.dropna(inplace=True)
    node_names = df_cdt.columns.tolist()
    if data_path is None:
        X = df_cdt.to_numpy(dtype=np.float32)
    else:
        tbl = pd.read_csv(data_path, sep="\t")
        X = tbl.to_numpy(dtype=np.float32)

    # -- ground truth DAG (scorer convention: j -> i) --
    true_adj = nx.to_numpy_array(graph, dtype=np.float32).T.astype(np.int32)

    # -- ground truth CPDAG (computed once so CPDAG metrics are cheap) --
    # dag_to_cpdag expects i->j convention, so transpose in and out.
    true_cpdag = dag_to_cpdag(true_adj.T).T.astype(np.int32)

    num_nodes = true_adj.shape[0]
    assert X.shape[1] == num_nodes, (
        f"Data/node count mismatch: {X.shape[1]} vs {num_nodes}"
    )

    return SachsData(
        X=X,
        true_adj=true_adj,
        true_cpdag=true_cpdag,
        node_names=node_names,
        num_nodes=num_nodes,
    )


# ===========================================================================
# Adjacency convention handling & thresholding
# ===========================================================================
def binarize_and_clean(
    A_relaxed: np.ndarray,
    threshold: float = THRESHOLD_DEFAULT,
) -> np.ndarray:
    """
    Threshold continuous [0,1] adjacency samples and zero the diagonal.

    Works for inputs shaped [S, d, d] or [d, d].  Returns int32.
    """
    A = np.asarray(A_relaxed)
    A_bin = (A >= threshold).astype(np.int32)
    if A_bin.ndim == 3:
        S, d, _ = A_bin.shape
        diag = np.arange(d)
        A_bin[:, diag, diag] = 0
    elif A_bin.ndim == 2:
        d = A_bin.shape[0]
        A_bin[np.arange(d), np.arange(d)] = 0
    else:
        raise ValueError(f"Unexpected adjacency shape: {A_bin.shape}")
    return A_bin


def normalise_convention(
    A_samples: np.ndarray,
    source_convention: str,
) -> np.ndarray:
    """
    Convert posterior samples to the scorer's ``A[i,j]=1 means j -> i`` convention.

    source_convention:
        "j_to_i"  -- already in the scorer convention, no transpose.
        "i_to_j"  -- transpose the last two axes.

    Works for [S, d, d] or [d, d].
    """
    A = np.asarray(A_samples)
    if source_convention == "j_to_i":
        return A
    if source_convention == "i_to_j":
        if A.ndim == 3:
            return np.transpose(A, (0, 2, 1))
        if A.ndim == 2:
            return A.T
        raise ValueError(f"Unexpected adjacency shape: {A.shape}")
    raise ValueError(f"Unknown convention: {source_convention!r}")
