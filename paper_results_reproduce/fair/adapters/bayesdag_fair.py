"""
BayesDAG adapter
================

Runs the JAX port of BayesDAG (``other_algorithms/codes_jax/bayesdag``,
``bayesdag_jax.train_from_config_dict``) under the benchmark protocol
(FAIRNESS.md):

1. No oracle: lambda_s is a grid hyperparameter chosen on the search split.
   No setting is chosen with the true edge count.
2. Variant by group: ``bayesdag_linear`` for linear groups,
   ``bayesdag_nonlinear`` for the nonlinear group and Sachs.
3. Budget and settings come from the UPSTREAM configuration files, copied
   unchanged into ``other_algorithms/codes_jax/bayesdag/upstream_configs/``:
   linear -> ``bayesdag_linear_er_5_5.json`` (500 epochs, 20 chains),
   nonlinear p = 25 -> ``bayesdag_nonlinear_er_20_40.json``, Sachs ->
   ``bayesdag_nonlinear_train_protein.json`` (both nonlinear: 800 epochs, 10
   chains).
4. SEM network: the upstream size, one hidden layer of max(4d, 64) units with
   LeakyReLU, which the port supports through ``hidden_size`` /
   ``num_hidden_layers`` / ``activation``.  The port's LayerNorm has no affine
   parameters (a deviation of the port).
5. Sinkhorn: the port runs a fixed number of iterations where upstream stops
   early at tolerance 1e-3.  ``sinkhorn_n_iter`` defaults to the upstream cap
   from the config (3000), which is at least as converged as upstream; the
   iterations upstream would have needed on the trained chains are measured
   and recorded in ``info``.
6. All rows are used for training (no hold-out inside a cell: selection
   happens on the search split).  ``np.random`` (the minibatch order in the
   port) is seeded.

Convention: A[i, j] = 1 means i -> j ("i_to_j").

Author: Shrenik Zinage
"""

from __future__ import annotations

import copy
import json
import sys
import tempfile
import time
from typing import Dict, List, Tuple

import numpy as np

from .common import REPO_DIR, is_linear_group, standardize

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_ROOT = REPO_DIR / "other_algorithms" / "codes_jax" / "bayesdag"
# The three upstream BayesDAG configuration files, byte-identical to upstream.
_UPSTREAM_CFG_DIR = _ROOT / "upstream_configs"
_BASE_CFG = {
    "lin_p25": "bayesdag_linear_er_5_5.json",
    "nl_p25": "bayesdag_nonlinear_er_20_40.json",
    "sachs": "bayesdag_nonlinear_train_protein.json",
}
#: Upstream recommended lambda_sparse range (bayesdag_{linear,nonlinear}.json sweeps).
UPSTREAM_LAMBDA_RANGE = [1.0, 10.0, 50.0, 100.0, 500.0, 1000.0]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
def _load_upstream(group: str) -> Dict:
    """
    Reads the upstream configuration file of a group.

    Args:
        group: Configuration group

    Returns:
        ``{"model_hyperparams": ..., "training_hyperparams": ...}`` without
        the file's ``random_seed``
    """
    raw = json.loads((_UPSTREAM_CFG_DIR / _BASE_CFG[group]).read_text())
    mh = dict(raw.get("model_hyperparams", {}))
    th = dict(raw.get("training_hyperparams", {}))
    for k in ("learning_rate", "batch_size", "stardardize_data_mean",
              "stardardize_data_std", "max_epochs"):
        if k in raw:                                  # flat layout (linear_er_5_5)
            th[k] = raw[k]
    mh.pop("random_seed", None)                       # per-cell seed must propagate
    return {"model_hyperparams": mh, "training_hyperparams": th}


def default_config(group: str) -> Dict:
    """
    Returns the upstream configuration of a group (grid index 0).

    Args:
        group: Configuration group

    Returns:
        Dict with ``base_config``, ``model_type``, ``lambda_sparse``,
        ``sinkhorn_n_iter``, ``max_epochs`` and ``upstream_sem_network``
    """
    up = _load_upstream(group)
    return {
        "base_config": _BASE_CFG[group],
        "model_type": "bayesdag_linear" if is_linear_group(group) else "bayesdag_nonlinear",
        "lambda_sparse": float(up["model_hyperparams"]["lambda_sparse"]),
        "sinkhorn_n_iter": int(up["model_hyperparams"]["sinkhorn_n_iter"]),
        "max_epochs": int(up["training_hyperparams"]["max_epochs"]),
        "upstream_sem_network": True,
    }


def grid(group: str) -> List[Dict]:
    """
    Returns the lambda_s grid: the config's own value, then the upstream range.

    Args:
        group: Configuration group

    Returns:
        At most 8 configurations that differ in ``lambda_sparse`` only
    """
    base = default_config(group)
    lambdas = [base["lambda_sparse"]] + [lam for lam in UPSTREAM_LAMBDA_RANGE
                                         if lam != base["lambda_sparse"]]
    return [{**base, "lambda_sparse": float(lam)} for lam in lambdas][:8]


def sinkhorn_iters_to_tol(p: np.ndarray, o_scale: float = 10.0, tol: float = 1e-3,
                          max_iter: int = 3000) -> np.ndarray:
    """
    Counts the iterations the UPSTREAM early-stopping Sinkhorn needs.

    Args:
        p: Order potentials of the chains [K, d] (the port's X / 0.2 input)
        o_scale: Scale of the position vector
        tol: Upstream stopping tolerance on the row and column sums
        max_iter: Upstream iteration cap

    Returns:
        Iterations until both marginals are within ``tol``, per chain [K]
        (``max_iter`` where the rule never stops)
    """
    from scipy.special import logsumexp
    p = np.atleast_2d(np.asarray(p, np.float64))
    d = p.shape[1]
    O = o_scale * np.arange(1, d + 1, dtype=np.float64)[None, :]
    out = np.full(p.shape[0], max_iter, dtype=np.int64)
    for k in range(p.shape[0]):
        a = (p[k][:, None] * O) / 0.2
        for it in range(1, max_iter + 1):
            a = a - logsumexp(a, axis=-1, keepdims=True)
            a = a - logsumexp(a, axis=-2, keepdims=True)
            e = np.exp(a)
            if np.abs(1 - e.sum(-1)).max() < tol and np.abs(1 - e.sum(-2)).max() < tol:
                out[k] = it
                break
    return out


def build_config_dict(group: str, cfg: Dict, p: int) -> Dict:
    """
    Builds the config dict handed to ``train_from_config_dict``.

    Args:
        group: Configuration group
        cfg: Complete adapter configuration
        p: Number of variables

    Returns:
        The upstream config with ``lambda_sparse``, ``sinkhorn_n_iter`` and
        ``max_epochs`` from ``cfg`` and, for the nonlinear model, the
        upstream SEM network size
    """
    up = _load_upstream(group)
    mh, th = up["model_hyperparams"], up["training_hyperparams"]
    mh["lambda_sparse"] = float(cfg["lambda_sparse"])
    mh["sinkhorn_n_iter"] = int(cfg["sinkhorn_n_iter"])
    th["max_epochs"] = int(cfg["max_epochs"])
    if cfg["model_type"] == "bayesdag_nonlinear" and cfg.get("upstream_sem_network", True):
        mh["hidden_size"] = int(max(4 * p, 64))
        mh["num_hidden_layers"] = 1
        mh["activation"] = "leaky_relu"
    return {"model_hyperparams": mh, "training_hyperparams": th}


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------
def run(X: np.ndarray, p: int, group: str, config: Dict, seed: int,
        num_samples: int = 1000) -> Tuple[np.ndarray, str, Dict]:
    """
    Fits BayesDAG on one dataset and samples graphs.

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
        info: ``fit_s``, the model config, the dropped config keys and the
            upstream Sinkhorn iteration counts on the final chains
    """
    for q in (str(_ROOT), str(_ROOT / "src")):
        if q not in sys.path:
            sys.path.insert(0, q)
    import case_4.baselines  # noqa: F401  (jnp.logsumexp shim)
    from bayesdag_jax import train_from_config_dict

    import inspect
    from bayesdag_jax.model import BayesDAGBase

    cfg = {**default_config(group), **(config or {})}
    model_cfg = build_config_dict(group, cfg, p)
    # Upstream configs carry keys no model reads (``alpha_sparse``,
    # ``eval_interventions``); the port's constructor rejects them, so they
    # are dropped and recorded.
    allowed = set(inspect.signature(BayesDAGBase.__init__).parameters)
    dropped = sorted(k for k in model_cfg["model_hyperparams"] if k not in allowed)
    for k in dropped:
        model_cfg["model_hyperparams"].pop(k)
    np.random.seed(int(seed) % (2 ** 32 - 1))
    Xs = standardize(X)
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="fair_bayesdag_") as td:
        model = train_from_config_dict(Xs, model_type=cfg["model_type"],
                                       model_config_dict=copy.deepcopy(model_cfg),
                                       save_dir=td, adjacency=None, seed=int(seed))
        fit_s = time.time() - t0
        A, _ = model.get_adj_matrix(samples=int(num_samples))
        p_final = np.asarray(model.p)
    A = (np.asarray(A) != 0).astype(np.uint8)
    for a in A:
        np.fill_diagonal(a, 0)
    # Record how many iterations the upstream stopping rule would have needed
    try:
        iters = sinkhorn_iters_to_tol(p_final, max_iter=max(3000, int(cfg["sinkhorn_n_iter"])))
        sinkhorn = {"min": int(iters.min()), "median": float(np.median(iters)),
                    "max": int(iters.max())}
    except Exception as e:  # noqa: BLE001
        sinkhorn = {"error": repr(e)}
    info = {"fit_s": fit_s, "model_config": model_cfg, "dropped_config_keys": dropped,
            "upstream_sinkhorn_iters_on_final_chains": sinkhorn}
    return A, "i_to_j", info
