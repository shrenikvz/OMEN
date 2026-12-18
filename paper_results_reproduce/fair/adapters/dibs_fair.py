"""
DiBS adapter
============

Runs DiBS (the upstream JAX package in ``other_algorithms/codes_jax/dibs``) under the
benchmark protocol (FAIRNESS.md):

1. Graph prior: Erdos-Renyi with the MATCHED expected degree, edges per node
   = rho (p - 1) / 2 = 1.5, i.e. edge probability rho (the DiBS default is 2
   edges per node).
2. Cyclic particles are discarded and S graphs are resampled from the acyclic
   particles, as DiBS's own evaluation does; if no particle is acyclic the
   call fails and is recorded as a failure.
3. Weighting is a grid option: 'empirical' (DiBS: uniform over particles) or
   'mixture' (DiBS+: particles weighted by their unnormalised posterior,
   ``get_mixture``), both restricted to acyclic particles and renormalised.
4. Paper settings (Lorch et al. 2021, Sec. 6 / App. E): M = 30 particles,
   3000 SVGD iterations, nonlinear local conditionals with DiBS's default one
   hidden layer of 5 ReLU units, observation noise variance 0.1, BGe with the
   default alpha_mu = 1, alpha_lambda = d + 2.
5. Model by group: MarginalDiBS + BGe for linear groups, JointDiBS +
   DenseNonlinearGaussian for the nonlinear group and Sachs.

Convention: particles G[i, j] = 1 means i -> j ("i_to_j").

Author: Shrenik Zinage
"""

from __future__ import annotations

import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from .common import REPO_DIR, edges_per_node_for, is_dag, is_linear_group, standardize

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_DIBS_ROOT = REPO_DIR / "other_algorithms" / "codes_jax" / "dibs"


# ---------------------------------------------------------------------------
# Resampling and configuration
# ---------------------------------------------------------------------------
def resample_acyclic(gs: np.ndarray, logw: Optional[np.ndarray], num_samples: int,
                     rng: np.random.Generator) -> Tuple[np.ndarray, Dict]:
    """
    Draws graphs from the acyclic particles.

    Cyclic particles are dropped, the weights are renormalised over the
    remaining ones, and ``num_samples`` graphs are drawn with replacement.

    Args:
        gs: Particle graphs [M, p, p]
        logw: Unnormalised log-weights [M], or None for uniform weights
        num_samples: Number of graphs to draw
        rng: NumPy generator for the draw

    Returns:
        samples: Binary graphs [num_samples, p, p] uint8
        info: ``n_particles``, ``n_acyclic`` and the weight effective sample
            size ``weight_ess``

    Raises:
        RuntimeError: If no particle is acyclic
    """
    gs = (np.asarray(gs) != 0).astype(np.uint8)
    keep = np.array([is_dag(g) for g in gs], dtype=bool)
    if not keep.any():
        raise RuntimeError(f"DiBS: none of the {len(gs)} particles is acyclic")
    if logw is None:
        w = np.ones(int(keep.sum()))
    else:
        lw = np.asarray(logw, np.float64)[keep]
        w = np.exp(lw - lw.max())
    w = w / w.sum()
    idx = rng.choice(int(keep.sum()), size=int(num_samples), replace=True, p=w)
    out = gs[keep][idx]
    ess = float(1.0 / np.sum(w ** 2))
    return out, {"n_particles": int(len(gs)), "n_acyclic": int(keep.sum()), "weight_ess": ess}


def default_config(group: str) -> Dict:
    """Returns the DiBS paper settings, with the model chosen by the group."""
    return {
        "model": "bge" if is_linear_group(group) else "nonlinear",
        "n_particles": 30,
        "steps": 3000,
        "weighting": "empirical",
        "hidden_layers": [5],
        "obs_noise": 0.1,
    }


def grid(group: str) -> List[Dict]:
    """Returns the two configurations: DiBS (empirical) and DiBS+ (mixture)."""
    base = default_config(group)
    return [base, {**base, "weighting": "mixture"}]


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------
def run(X: np.ndarray, p: int, group: str, config: Dict, seed: int,
        num_samples: int = 1000) -> Tuple[np.ndarray, str, Dict]:
    """
    Runs DiBS on one dataset and samples graphs.

    Args:
        X: Raw data [n, p]
        p: Number of variables
        group: Configuration group
        config: Configuration overrides on top of ``default_config(group)``
        seed: Seed of this replicate
        num_samples: Number of graph samples S

    Returns:
        samples: Binary graphs [S, p, p] uint8, G[i, j] = 1 means i -> j
        convention: ``"i_to_j"``
        info: ``fit_s``, the prior edges per node and the resampling record
    """
    if str(_DIBS_ROOT) not in sys.path:
        sys.path.insert(0, str(_DIBS_ROOT))
    import jax.numpy as jnp
    import jax.random as jrand
    from dibs.inference import JointDiBS, MarginalDiBS
    from dibs.models.graph import ErdosReniDAGDistribution
    from dibs.target import (make_linear_gaussian_equivalent_model,
                             make_nonlinear_gaussian_model)
    from case_4.baselines.dibs_wrapper import _grad_mc_chunk_for

    cfg = {**default_config(group), **(config or {})}
    Xs = standardize(X)
    # Likelihood model and matched graph prior
    key = jrand.PRNGKey(int(seed))
    key, subk = jrand.split(key)
    nonlinear = cfg["model"] == "nonlinear"
    if nonlinear:
        _, _, lik = make_nonlinear_gaussian_model(key=subk, n_vars=p, graph_prior_str="er",
                                                  hidden_layers=tuple(cfg["hidden_layers"]),
                                                  obs_noise=float(cfg["obs_noise"]))
    else:
        _, _, lik = make_linear_gaussian_equivalent_model(key=subk, n_vars=p, graph_prior_str="er")
    graph_model = ErdosReniDAGDistribution(n_vars=p, n_edges_per_node=edges_per_node_for(p))
    extra = {}
    # Memory only: chunk the Monte Carlo gradient when the data tensor is large
    if nonlinear:
        chunk = _grad_mc_chunk_for(Xs.shape[0], int(cfg["n_particles"]), p)
        if chunk is not None:
            extra["grad_mc_chunk_size"] = chunk
    # Optional slope of DiBS's acyclicity-penalty schedule beta(t) =
    # beta_linear * t.  No configuration of the paper's grid sets it, so the
    # paper's runs use the library default (1.0).
    if cfg.get("beta_linear") is not None:
        extra["beta_linear"] = float(cfg["beta_linear"])
    cls = JointDiBS if nonlinear else MarginalDiBS
    dibs = cls(x=jnp.asarray(Xs), interv_mask=None, graph_model=graph_model,
               likelihood_model=lik, **extra)
    # SVGD
    key, subk = jrand.split(key)
    t0 = time.time()
    out = dibs.sample(key=subk, n_particles=int(cfg["n_particles"]), steps=int(cfg["steps"]),
                      callback_every=int(cfg["steps"]) + 1)
    if nonlinear:
        gs, thetas = out
    else:
        gs, thetas = out, None
    fit_s = time.time() - t0

    # Particle weights, then S graphs from the acyclic particles
    logw = None
    if cfg["weighting"] == "mixture":
        dist = dibs.get_mixture(gs, thetas) if nonlinear else dibs.get_mixture(gs)
        logw = np.asarray(dist.logp)
    elif cfg["weighting"] != "empirical":
        raise ValueError(f"Unknown weighting: {cfg['weighting']}. "
                         "Options: ('empirical', 'mixture').")
    A, rinfo = resample_acyclic(np.asarray(gs), logw, num_samples,
                                np.random.default_rng(int(seed) + 4242))
    info = {"fit_s": fit_s, "edges_per_node": edges_per_node_for(p), **rinfo, **extra}
    return A, "i_to_j", info
