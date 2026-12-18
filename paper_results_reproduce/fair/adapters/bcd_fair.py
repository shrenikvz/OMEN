"""
BCD Nets adapter
================

Calls ``case_4/baselines/bcd_runner.fit_bcd`` (a function-style version of
the training part of upstream BCD Nets ``main.py``, which is not vendored)
with the UPSTREAM configuration and converts its weight samples to binary graphs (FAIRNESS.md):

1. Binary samples: edge iff |W| > 0.3, the upstream threshold.
2. Upstream defaults at grid index 0: num_steps = 30000 and batch_size = 256
   (the upstream README command), fixed tau = 0.2, P-network L2 = 1.0, the
   n-dependent horseshoe scale, and equal-variance noise.
3. Matched prior: ``degree`` = expected edges per node implied by rho
   (rho (p - 1) / 2 = 1.5), which sets the horseshoe scale through
   2 degree / (p - 1) = rho; the upstream default is degree = 1.
4. The three convergence fixes of ``bcd_runner`` (tau schedule, no P-network
   L2, alternative horseshoe) are offered only as grid points selected on the
   search split, never as the default.

Convention: W[i, j] != 0 means i -> j ("i_to_j").

Author: Shrenik Zinage
"""

from __future__ import annotations

import time
from typing import Dict, List, Tuple

import numpy as np

from .common import PRR_DIR, edges_per_node_for, standardize

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
THRESHOLD = 0.3   # Upstream edge threshold on |W|.

# Upstream configuration (grid index 0).
_UPSTREAM = {
    "num_steps": 30_000,
    "batch_size": 256,
    "lr": 1e-3,
    "fixed_tau": 0.2,
    "p_l2_reg": 1.0,
    "use_alternative_horseshoe_tau": False,
    "do_ev_noise": True,
    "threshold": THRESHOLD,
}


# ---------------------------------------------------------------------------
# Binarization and configuration
# ---------------------------------------------------------------------------
def binarize_bcd(W: np.ndarray, threshold: float = THRESHOLD) -> np.ndarray:
    """
    Converts signed BCD weights to binary graphs: edge iff |W| > threshold.

    Args:
        W: Weight samples [S, p, p], W[i, j] != 0 means i -> j
        threshold: Strict threshold on |W|

    Returns:
        Binary graphs [S, p, p] uint8 in the same convention, zero diagonal
    """
    W = np.asarray(W)
    if W.ndim != 3 or W.shape[1] != W.shape[2]:
        raise ValueError(f"Expected [S, p, p] weights, got {W.shape}.")
    A = (np.abs(W) > threshold).astype(np.uint8)
    for a in A:
        np.fill_diagonal(a, 0)
    return A


def default_config(group: str) -> Dict:
    """Returns the upstream configuration (the same for every group)."""
    return dict(_UPSTREAM)


def grid(group: str) -> List[Dict]:
    """
    Returns the grid of four configurations.

    Args:
        group: Configuration group (the grid does not depend on it)

    Returns:
        Upstream; upstream with the alternative horseshoe; tau schedule and no
        P-network L2; all three convergence fixes
    """
    base = default_config(group)
    return [
        base,                                                # 0: upstream
        {**base, "use_alternative_horseshoe_tau": True},     # 1: upstream flag
        {**base, "fixed_tau": None, "p_l2_reg": 0.0},        # 2: tau schedule, no P L2
        {**base, "fixed_tau": None, "p_l2_reg": 0.0,
         "use_alternative_horseshoe_tau": True},             # 3: all three fixes
    ]


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------
def run(X: np.ndarray, p: int, group: str, config: Dict, seed: int,
        num_samples: int = 1000) -> Tuple[np.ndarray, str, Dict]:
    """
    Fits BCD Nets on one dataset and samples graphs.

    Args:
        X: Raw data [n, p]
        p: Number of variables
        group: Configuration group
        config: Configuration overrides on top of ``default_config(group)``
        seed: Seed of this replicate
        num_samples: Number of graph samples S

    Returns:
        samples: Binary graphs [S, p, p] uint8, A[i, j] = 1 means i -> j
        convention: ``"i_to_j"``
        info: ``fit_s``, the horseshoe ``degree`` and quantiles of |W|
    """
    import sys
    bdir = str(PRR_DIR / "case_4" / "baselines")
    if bdir not in sys.path:
        sys.path.insert(0, bdir)
    from case_4.baselines.bcd_runner import fit_bcd

    cfg = {**default_config(group), **(config or {})}
    Xs = standardize(X)
    t0 = time.time()
    W = fit_bcd(
        X_train=Xs, num_nodes=int(p), num_posterior_samples=int(num_samples),
        num_steps=int(cfg["num_steps"]), batch_size=int(cfg["batch_size"]), lr=float(cfg["lr"]),
        fixed_tau=None if cfg["fixed_tau"] is None else float(cfg["fixed_tau"]),
        degree=edges_per_node_for(p), do_ev_noise=bool(cfg["do_ev_noise"]),
        use_alternative_horseshoe_tau=bool(cfg["use_alternative_horseshoe_tau"]),
        p_l2_reg=float(cfg["p_l2_reg"]), seed=int(seed), verbose=False,
    )
    A = binarize_bcd(W, float(cfg["threshold"]))
    info = {"fit_s": time.time() - t0, "degree": edges_per_node_for(p),
            "abs_w_quantiles": [float(q) for q in np.quantile(np.abs(W), [0.5, 0.9, 0.99])]}
    return A, "i_to_j", info
