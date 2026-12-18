"""
DDS (VI-DP-DAG) adapter
=======================

Runs the JAX port of VI-DP-DAG (``other_algorithms/codes_jax/vi-dp-dag``): the
model class of ``case_4/baselines/dds_runner._fast_model_class`` (the port's
autoencoder with a Bernoulli-KL sparsity term and a jitted training step) and
the port's ``train_autoencoder`` loop, unchanged.  Under the benchmark
protocol (FAIRNESS.md):

1. Posterior samples are drawn from the BEST-VALIDATION checkpoint that
   ``train_autoencoder`` saves, as the upstream driver does.
2. Grid: regr {0.01, 0.1} x prior_p {rho, 0.01} x ordering {topk, sinkhorn}.
   Index 0 is the authors' notebook setting (``02-VI-DP-DAG.ipynb``: regr
   0.01, prior_p 0.01, topk).

Other settings: 80/20 train/validation split, batch 64, ma_lr 1e-3, pd_lr
1e-2, hidden (16, 16, 16), linear autoencoder (the only one the JAX port
implements), max_epochs 100, patience 20, frequency 2.

Convention: ``ProbabilisticDAG.sample`` returns P^-1 M P with upper-triangular
M, so A[i, j] = 1 means i -> j ("i_to_j").

Author: Shrenik Zinage
"""

from __future__ import annotations

import tempfile
import time
from itertools import product
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from .common import rho_for, standardize


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
def default_config(group: str) -> Dict:
    """Returns the authors' notebook configuration (the same for every group)."""
    return {
        "regr": 0.01, "prior_p": 0.01, "pd_order_type": "topk",
        "max_epochs": 100, "patience": 20, "frequency": 2, "batch_size": 64,
        "ma_lr": 1e-3, "pd_lr": 1e-2, "ma_hidden_dims": [16, 16, 16],
        "pd_temperature": 1.0, "pd_hard": True, "pd_noise_factor": 1.0,
        "val_frac": 0.2,
    }


def grid(group: str) -> List[Dict]:
    """
    Returns the grid of eight configurations.

    Args:
        group: Configuration group (the grid does not depend on it)

    Returns:
        ordering {topk, sinkhorn} x regr {0.01, 0.1} x prior_p {0.01, rho};
        ``prior_p`` is the string ``"rho"`` where the matched prior is used
    """
    base = default_config(group)
    out = []
    for order, regr, prior in product(("topk", "sinkhorn"), (0.01, 0.1), ("0.01", "rho")):
        out.append({**base, "regr": regr, "prior_p": 0.01 if prior == "0.01" else "rho",
                    "pd_order_type": order})
    # Index 0 must be the authors' notebook setting (topk, 0.01, 0.01): it is,
    # by construction of the product order above.
    assert (out[0]["regr"] == 0.01 and out[0]["prior_p"] == 0.01
            and out[0]["pd_order_type"] == "topk")
    return out


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------
def run(X: np.ndarray, p: int, group: str, config: Dict, seed: int,
        num_samples: int = 1000) -> Tuple[np.ndarray, str, Dict]:
    """
    Fits DDS on one dataset and samples graphs.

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
        info: ``fit_s``, the prior edge probability, the best epoch and the
            validation record
    """
    import jax
    import jax.random as jrand
    from case_4.baselines.dds_runner import _fast_model_class   # also sets sys.path for src.*
    from src.jax_utils import ArrayDataLoader, load_checkpoint
    from src.probabilistic_dag_model.train_probabilistic_dag_autoencoder import train_autoencoder

    cfg = {**default_config(group), **(config or {})}
    prior_p = rho_for(p) if cfg["prior_p"] == "rho" else float(cfg["prior_p"])
    Xs = standardize(X)
    N, d = Xs.shape
    assert d == p, f"X has {d} columns, expected {p}"

    # 80/20 train/validation split, shuffled with the replicate seed
    rs = np.random.RandomState(int(seed) % (2 ** 32 - 1))
    idx = np.arange(N, dtype=np.int32)
    rs.shuffle(idx)
    n_train = int(N * (1.0 - float(cfg["val_frac"])))
    train_loader = ArrayDataLoader(Xs, indices=idx[:n_train], batch_size=int(cfg["batch_size"]),
                                   shuffle=True, seed=int(seed))
    val_loader = ArrayDataLoader(Xs, indices=idx[n_train:], batch_size=1024, shuffle=False,
                                 seed=int(seed) + 1)
    model = _fast_model_class()(
        input_dim=d, output_dim=d, loss="ELBO", regr=float(cfg["regr"]), prior_p=prior_p,
        seed=int(seed), ma_hidden_dims=tuple(cfg["ma_hidden_dims"]), ma_architecture="linear",
        ma_lr=float(cfg["ma_lr"]), ma_fast=False, pd_temperature=float(cfg["pd_temperature"]),
        pd_hard=bool(cfg["pd_hard"]), pd_order_type=str(cfg["pd_order_type"]),
        pd_noise_factor=float(cfg["pd_noise_factor"]), pd_lr=float(cfg["pd_lr"]),
    )
    # Train, then reload the best-validation checkpoint
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="fair_dds_") as td:
        path = str(Path(td) / "model.ckpt")
        _, val_losses, _, _ = train_autoencoder(
            model, train_loader, val_loader, max_epochs=int(cfg["max_epochs"]),
            frequency=int(cfg["frequency"]), patience=int(cfg["patience"]),
            model_path=path, full_config_dict=None)
        loaded = Path(path).exists()
        if loaded:
            ckpt = load_checkpoint(path)
            model.load_state_dict(ckpt["model_state_dict"])
            best_epoch = int(ckpt.get("epoch", -1))
        else:   # never improved on +inf (all-NaN validation): keep the final iterate
            best_epoch = None
    keys = jrand.split(jrand.PRNGKey(int(seed) + 999), int(num_samples))
    pd_ = model.probabilistic_dag
    # One key per sample.  The vmapped sampler draws exactly what a per-key
    # loop would; the eager loop is the fallback.
    try:
        raw = np.asarray(jax.jit(jax.vmap(lambda k: pd_.sample(key=k)))(keys)).astype(np.float64)
    except Exception:  # noqa: BLE001
        raw = np.stack([np.asarray(pd_.sample(key=k)) for k in keys]).astype(np.float64)
    # Hard straight-through samples are {0, 1} up to float rounding; record
    # the deviation.
    max_dev = float(np.max(np.minimum(np.abs(raw), np.abs(raw - 1.0)))) if raw.size else 0.0
    A = (raw > 0.5).astype(np.uint8)
    for a in A:
        np.fill_diagonal(a, 0)
    info = {"fit_s": time.time() - t0, "prior_p": prior_p, "best_epoch": best_epoch,
            "loaded_best_checkpoint": loaded, "max_dev_from_binary": max_dev,
            "best_val_loss": float(np.nanmin(val_losses)) if len(val_losses) else None,
            "n_val_evals": len(val_losses)}
    return A, "i_to_j", info
