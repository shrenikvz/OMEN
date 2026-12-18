"""
AVICI (amortized; Lorch et al., 2022)
=====================================

A trained AVICI checkpoint maps a dataset to edge probabilities theta [p, p]
in one forward pass; its posterior is q(G) = prod_ij Bern(theta_ij).  The
checkpoint is meta-trained on the same corpus as OMEN and BCNP
(``paper_results_reproduce/avici_bench/train_avici.py``) and registered in
``fair/checkpoints.json`` under "avici".

Samples.  q puts mass on cyclic graphs, and the benchmark scores DAG samples
(CPDAG metrics need a DAG).  As for DiBS, cyclic draws are discarded: the
adapter draws from q until S acyclic graphs are found (at most 10^6 draws),
i.e. it samples q(G | G acyclic); with fewer than S acyclic draws it
resamples them, and with none the replicate fails
(``avici_core.sample_dags``).  The record keeps theta and the acyclic rate,
so metrics of the unconditioned marginals can be computed from the stored
results (``scripts/avici_raw_metrics.py``).

AVICI has no per-dataset hyperparameters and runs one configuration.  It
accepts any number of variables, so it runs at p = 50 with the p = 25 model.

Convention: theta[i, j] and G[i, j] = 1 mean i -> j ("i_to_j").

Author: Shrenik Zinage
"""

from __future__ import annotations

import sys
import time
from typing import Dict, Tuple

import numpy as np

from .amortized_fair import checkpoint_for
from .common import PAPER_DIR, standardize

Result = Tuple[np.ndarray, str, Dict]

_LOADED: Dict[str, tuple] = {}


def avici_default_config(group: str) -> Dict:
    """Returns AVICI's single configuration."""
    return {"variant": "amortized", "sampler": "acyclic_rejection", "max_draws": 1_000_000}


def avici_run(X: np.ndarray, p: int, group: str, config: Dict, seed: int,
              num_samples: int = 1000) -> Result:
    """
    Samples DAGs from an AVICI checkpoint.

    Args:
        X: Raw data [n, p]
        p: Number of variables
        group: Configuration group
        config: Complete configuration
        seed: Sampling seed
        num_samples: Number of graph samples S

    Returns:
        samples: Binary DAGs [S, p, p] uint8, G[i, j] = 1 means i -> j
        convention: ``"i_to_j"``
        info: ``checkpoint``, ``fit_s``, ``edge_probs`` (theta, rounded to
            1e-6) and the sampler record
    """
    cfg = {**avici_default_config(group), **(config or {})}
    if cfg["sampler"] != "acyclic_rejection":
        raise ValueError(f"Unknown sampler: {cfg['sampler']}. Options: ('acyclic_rejection',).")
    if str(PAPER_DIR) not in sys.path:
        sys.path.insert(0, str(PAPER_DIR))
    from avici_bench import avici_core as ac

    ckpt = checkpoint_for("avici", group)
    if ckpt not in _LOADED:
        _LOADED[ckpt] = ac.load(ckpt)
    params, kwargs = _LOADED[ckpt]
    Xs = standardize(X)
    t0 = time.time()
    theta = ac.edge_probs(params, kwargs, np.asarray(Xs, np.float32))
    t_fwd = time.time() - t0
    A, sinfo = ac.sample_dags(theta, int(num_samples), seed=int(seed),
                              max_draws=int(cfg["max_draws"]))
    info = {"fit_s": time.time() - t0, "forward_s": t_fwd, "checkpoint": ckpt,
            "edge_probs": np.round(theta, 6).tolist(), **sinfo}
    return A, "i_to_j", info
