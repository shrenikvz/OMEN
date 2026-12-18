"""
Method registry of the benchmark
================================

    METHODS[name] -> MethodSpec(run, default_config, grid, requirements, notes, ...)

``spec.run(X, p, group, config, seed, num_samples=1000)`` takes the RAW data
matrix [n, p] (every adapter z-scores it on the given data, as the case
runners do), and returns

    (samples [S, p, p] uint8 in {0, 1}, convention 'i_to_j' | 'j_to_i', info dict)

where ``info`` always carries ``wall_s`` and the device fields (added by
``run`` here, around the adapter call).  ``spec.grid(group)`` lists at most 8
complete configuration dicts; index 0 is the upstream / paper default.

Groups (FAIRNESS.md, section 2): lin_p25, nl_p25, sachs.
``group_of(condition)`` maps a ``fair.cells`` condition to its group: an
in-distribution or shift condition uses the group of (train_class, train_p);
"sachs" is its own group.  The matched prior is rho = 3 / (p - 1) with the
dataset's own p (FAIRNESS.md, section 3).

Importing this module does not import JAX or PyTorch.

Usage
-----
    from fair.methods import get_method

    spec = get_method("omen")
    samples, convention, info = spec.run(X, p, "lin_p25", spec.grid("lin_p25")[0], seed=0)

Author: Shrenik Zinage
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Tuple

import numpy as np

from .adapters import amortized_fair as _am
from .adapters import avici_fair as _av
from .adapters import bayesdag_fair as _bd
from .adapters import bcd_fair as _bcd
from .adapters import dds_fair as _dds
from .adapters import dibs_fair as _dibs
from .adapters import svidag_fair as _sv
from .adapters.common import GROUPS, device_info, rho_for  # noqa: F401  (re-exported)

# (samples [S, p, p], convention, info)
Result = Tuple[np.ndarray, str, Dict]


# ---------------------------------------------------------------------------
# Conditions -> groups
# ---------------------------------------------------------------------------
def group_of(condition: str) -> str:
    """
    Returns the configuration group of a condition.

    Args:
        condition: ``"sachs"`` or a name in ``fair.cells.CONDITIONS``

    Returns:
        ``"sachs"``, or ``"lin_p<train_p>"`` / ``"nl_p<train_p>"`` from the
        condition's meta-training class and dimension
    """
    if condition == "sachs":
        return "sachs"
    if condition == "syntren":                      # D-030: shift condition of nl_p25
        return "nl_p25"
    from .cells import CONDITIONS
    cond = CONDITIONS[condition]
    return f"{'lin' if cond.train_class == 'linear' else 'nl'}_p{cond.train_p}"


def p_of(condition: str) -> int:
    """
    Returns the number of variables of a condition.

    Args:
        condition: ``"sachs"`` or a name in ``fair.cells.CONDITIONS``

    Returns:
        Number of variables (11 for Sachs)
    """
    if condition == "sachs":
        return 11
    if condition == "syntren":
        return 20
    from .cells import CONDITIONS
    return CONDITIONS[condition].p


# ---------------------------------------------------------------------------
# Method specification
# ---------------------------------------------------------------------------
@dataclass
class MethodSpec:
    """One benchmarked method: its adapter, default configuration and grid."""
    name: str                                    # Display name, e.g. "BCD Nets".
    slug: str                                    # Directory and CLI name, e.g. "bcd".
    adapter: Callable[..., Result]               # (X, p, group, config, seed, num_samples)
    default_config: Callable[[str], Dict]        # group -> configuration at grid index 0
    grid_fn: Callable[[str], List[Dict]]         # group -> list of configurations
    requirements: Dict = field(default_factory=lambda: {"gpu": True})
    notes: str = ""                              # One-line description of the adapter.
    amortized: bool = False                      # True for the meta-learners.

    def grid(self, group: str) -> List[Dict]:
        """
        Returns the configuration grid of a group.

        Args:
            group: One of ``GROUPS``

        Returns:
            Between 1 and 8 complete configuration dicts (copies)
        """
        configs = self.grid_fn(group)
        if not 1 <= len(configs) <= 8:
            raise ValueError(
                f"{self.name}: grid for {group} has {len(configs)} configs (need 1..8).")
        return [dict(c) for c in configs]

    def run(self, X: np.ndarray, p: int, group: str, config: Dict, seed: int,
            num_samples: int = 1000) -> Result:
        """
        Runs the method on one dataset and validates its output.

        Args:
            X: Raw data [n, p]
            p: Number of variables
            group: One of ``GROUPS``
            config: Configuration overrides on top of the group's default
            seed: Seed of this replicate
            num_samples: Number of posterior graph samples S

        Returns:
            samples: Binary graph samples [S, p, p], uint8
            convention: ``"i_to_j"`` or ``"j_to_i"``
            info: Adapter record plus ``wall_s``, ``config``, ``seed``,
                ``rho``, ``group`` and the device fields
        """
        if group not in GROUPS:
            raise ValueError(f"Unknown group: {group}. Options: {GROUPS}.")
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != int(p):
            raise ValueError(f"X has shape {X.shape}, expected [n, {p}].")
        cfg = {**self.default_config(group), **(config or {})}

        # The timed region is the whole adapter call: fit plus sampling,
        # including JIT compilation.
        t0 = time.time()
        A, conv, info = self.adapter(X, int(p), group, cfg, int(seed), int(num_samples))
        wall = time.time() - t0

        # Reject anything that is not S binary [p, p] graphs
        A = np.asarray(A)
        if conv not in ("i_to_j", "j_to_i"):
            raise ValueError(f"{self.name}: bad convention {conv!r}.")
        if A.shape != (int(num_samples), int(p), int(p)):
            raise ValueError(f"{self.name}: samples have shape {A.shape}, "
                             f"expected ({num_samples}, {p}, {p}).")
        if not np.all((A == 0) | (A == 1)):
            raise ValueError(f"{self.name}: adapter returned non-binary samples.")
        info = dict(info or {})
        info.update({"wall_s": wall, "config": cfg, "seed": int(seed), "rho": rho_for(p),
                     "group": group, **device_info()})
        return A.astype(np.uint8), conv, info


def _single(default_config: Callable[[str], Dict]) -> Callable[[str], List[Dict]]:
    """Returns a grid function with the default configuration as its only entry."""
    def grid_fn(group: str) -> List[Dict]:
        return [default_config(group)]
    return grid_fn


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
# The order of this list is the order of the cell lists and of the
# configuration selection.
METHODS: Dict[str, MethodSpec] = {s.name: s for s in [
    MethodSpec("SVI-DAG", "svidag", _sv.run, _sv.default_config, _sv.grid,
               notes="SVI-DAG case runner + profile per group; grid z_scale {0,1} x "
                     "particles {20,40} x tempering {none, profile}; p0 = rho, nu by the "
                     "SVI-DAG paper rule."),
    MethodSpec("BayesDAG", "bayesdag", _bd.run, _bd.default_config, _bd.grid,
               notes="Linear variant for linear groups; upstream configs, epochs and SEM "
                     "network; lambda_s grid from the upstream range; no oracle."),
    MethodSpec("DDS", "dds", _dds.run, _dds.default_config, _dds.grid,
               notes="Best-validation checkpoint; Bernoulli-KL sparsity term; grid regr x "
                     "prior_p x ordering."),
    MethodSpec("BCD Nets", "bcd", _bcd.run, _bcd.default_config, _bcd.grid,
               notes="Binary by |W| > 0.3; upstream defaults at index 0; horseshoe degree "
                     "from rho; convergence fixes only as grid points."),
    MethodSpec("DiBS", "dibs", _dibs.run, _dibs.default_config, _dibs.grid,
               notes="MarginalDiBS+BGe (linear) / JointDiBS nonlinear (nl, Sachs); ER prior "
                     "with edge probability rho; cyclic particles discarded; DiBS+ weighting "
                     "in grid."),
    MethodSpec("BCNP", "bcnp", _am.bcnp_run, _am.bcnp_default_config,
               _single(_am.bcnp_default_config), amortized=True,
               notes="Amortized; case_4/baselines/bcnp_wrapper.py; checkpoint from "
                     "fair/checkpoints.json; d > D is infeasible."),
    MethodSpec("AVICI", "avici", _av.avici_run, _av.avici_default_config,
               _single(_av.avici_default_config), amortized=True,
               notes="Amortized; upstream avici (40fb30d) trained on the shared corpus; "
                     "q(G) = prod Bern(theta) conditioned on acyclicity by rejection."),
    MethodSpec("OMEN", "omen", _am.omen_run, _am.omen_default_config,
               _single(_am.omen_default_config), amortized=True,
               notes="Amortized; checkpoint from fair/checkpoints.json."),
]}

BY_SLUG: Dict[str, MethodSpec] = {s.slug: s for s in METHODS.values()}

# Single-change ablations of OMEN.  Kept out of METHODS so that the search and
# final cell lists, the configuration selection and the main tables are
# unchanged; run_cell resolves them by slug.
ABLATIONS: Dict[str, MethodSpec] = {s.slug: s for s in [
    MethodSpec(f"OMEN ablation: {label}", key, _am.omen_ablation_runner(key),
               _am.omen_default_config, _single(_am.omen_default_config), amortized=True,
               notes=note)
    for key, label, note in [
        ("omen_abl_pl", "Plackett-Luce order", "order logits from Z(empty set) at every step"),
        ("omen_abl_oi", "order-independent edges", "symmetric pair logits from Z(empty set)"),
        ("omen_abl_k1", "one parent-set component", "C = 1"),
        ("omen_abl_marginal", "BCNP loss", "per-edge mixture over sampled orders"),
    ]]}


def get_method(name_or_slug: str) -> MethodSpec:
    """
    Looks a method up by display name or slug.

    Args:
        name_or_slug: For example ``"BCD Nets"``, ``"bcd"`` or ``"omen_abl_pl"``

    Returns:
        The method specification
    """
    if name_or_slug in METHODS:
        return METHODS[name_or_slug]
    key = name_or_slug.lower().replace("-", "_").replace(" ", "_")
    if key in BY_SLUG:
        return BY_SLUG[key]
    if key in ABLATIONS:
        return ABLATIONS[key]
    for spec in METHODS.values():
        if spec.name.lower() == name_or_slug.lower():
            return spec
    raise KeyError(f"Unknown method: {name_or_slug}. Options: {sorted(METHODS)}.")
