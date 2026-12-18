"""
SVI-DAG adapter
===============

Runs SVI-DAG through its own per-case runner and environment profile, with
the benchmark protocol (FAIRNESS.md) applied on top of the profile:

* group -> (runner, profile): lin_p25 -> ``case_2`` + ``case2.env``,
  nl_p25 -> ``case_3`` + ``case3.env``, sachs -> ``case_2`` runner +
  ``case4.env``.  (Sachs uses the generic case_2 runner, which has the
  posterior-tempering and z_scale paths.)
* matched sparsity prior: ``SVIDAG_PRIOR_P0`` = rho = 3 / (p - 1);
  ``SVIDAG_PRIOR_NU`` is unset so the concentration follows the SVI-DAG
  paper's rule (``svidag.utils.compute_nu_matrix``, nu = NU_MIN + kappa
  |p - 0.5|^gamma);
* grid: flow z_scale {0, 1} x particles {20, 40} x tempering {none, profile}.
  z_scale is applied as a constant (``SVIDAG_POSTERIOR_Z_SCALE_INTERCEPT``,
  slope 0), replacing any n-schedule in the profile.  "none" removes every
  other ``SVIDAG_POSTERIOR_*`` knob (logit bias, logit scale, particle
  temperature); "profile" keeps the profile's.  For Sachs the profile has no
  tempering, so that axis collapses (4 configurations).
* the training iteration budget is the profile's ``SVIDAG_NUM_ITERS``;
* the runner never sees the true graph: a zero matrix is passed for
  ``true_adj`` (it is only read for the informative prior scenarios, which
  are not used).

Convention: SVI-DAG native, A[i, j] = 1 means j -> i ("j_to_i").

Author: Shrenik Zinage
"""

from __future__ import annotations

import importlib
import os
import time
from itertools import product
from typing import Dict, List, Tuple

import numpy as np

from .common import REPO_DIR, rho_for, standardize

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_PROFILES = REPO_DIR / "other_algorithms" / "codes_jax" / "svidag" / "profiles"
# group -> (case module with the runner, profile name)
RUNNER = {"lin_p25": ("case_2", "case2"), "nl_p25": ("case_3", "case3"),
          "sachs": ("case_2", "case4")}


# ---------------------------------------------------------------------------
# Profiles
# ---------------------------------------------------------------------------
def read_profile(name: str) -> Dict[str, str]:
    """
    Reads the ``export KEY=VALUE`` lines of a profile.

    Args:
        name: Profile name, e.g. ``"case2"`` for ``case2.env``

    Returns:
        Mapping from variable name to value, quotes removed
    """
    env = {}
    for line in (_PROFILES / f"{name}.env").read_text().splitlines():
        stripped = line.strip()
        if stripped.startswith("export ") and "=" in stripped:
            key, value = stripped[len("export "):].split("=", 1)
            env[key.strip()] = value.strip().strip('"').strip("'")
    return env


def _profile_has_tempering(prof: Dict[str, str]) -> bool:
    """Tells whether a profile sets any posterior-tempering knob besides z_scale."""
    return any(k.startswith("SVIDAG_POSTERIOR_") and "Z_SCALE" not in k for k in prof)


def _profile_default_z(prof: Dict[str, str]) -> float:
    """
    Returns the z_scale the profile uses at the search sample sizes.

    Args:
        prof: A profile, as returned by ``read_profile``

    Returns:
        0.0 or 1.0: the profile's schedule at n = 100 and n = 1000, averaged
        and rounded
    """
    if "SVIDAG_POSTERIOR_Z_SCALE_INTERCEPT" not in prof:
        return 1.0
    z_values = []
    for n in (100, 1000):
        intercept = float(prof.get("SVIDAG_POSTERIOR_Z_SCALE_INTERCEPT", 1.0))
        slope = float(prof.get("SVIDAG_POSTERIOR_Z_SCALE_LOG10_SLOPE", 0.0))
        ref = float(prof.get("SVIDAG_POSTERIOR_Z_SCALE_REFERENCE_N", 100))
        lo = float(prof.get("SVIDAG_POSTERIOR_Z_SCALE_FLOOR", "-inf"))
        hi = float(prof.get("SVIDAG_POSTERIOR_Z_SCALE_CEILING", "inf"))
        z_values.append(float(np.clip(intercept + slope * np.log10(n / ref), lo, hi)))
    return 0.0 if np.mean(z_values) < 0.5 else 1.0


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
def default_config(group: str) -> Dict:
    """
    Returns the profile's own setting for a group.

    Args:
        group: Configuration group

    Returns:
        Dict with ``runner``, ``profile``, ``z_scale``, ``n_particles``,
        ``tempering`` and ``num_iters``
    """
    case, prof_name = RUNNER[group]
    prof = read_profile(prof_name)
    return {
        "runner": case, "profile": prof_name,
        "z_scale": _profile_default_z(prof),
        "n_particles": int(prof.get("SVIDAG_N_PARTICLES", 50)),
        "tempering": "profile" if _profile_has_tempering(prof) else "none",
        "num_iters": int(prof["SVIDAG_NUM_ITERS"]),
    }


def grid(group: str) -> List[Dict]:
    """
    Returns the grid: the profile's setting first, then the other combinations.

    Args:
        group: Configuration group

    Returns:
        At most 8 configurations over z_scale x particles x tempering
    """
    base = default_config(group)
    temps = ["profile", "none"] if base["tempering"] == "profile" else ["none"]
    combos = [(base["z_scale"], base["n_particles"], base["tempering"])]
    for z, k, t in product((0.0, 1.0), (20, 40), temps):
        if (z, k, t) not in combos:
            combos.append((z, k, t))
    return [{**base, "z_scale": z, "n_particles": k, "tempering": t} for z, k, t in combos][:8]


def build_env(group: str, cfg: Dict, p: int) -> Dict[str, str]:
    """
    Builds the ``SVIDAG_*`` environment of one run.

    Args:
        group: Configuration group
        cfg: Complete adapter configuration
        p: Number of variables

    Returns:
        The profile's variables with the matched prior, the particle count,
        the constant z_scale, the tempering choice and the iteration budget
        applied
    """
    env = read_profile(cfg["profile"])
    # Matched prior: p0 = rho, concentration by the SVI-DAG paper's rule
    env.pop("SVIDAG_PRIOR_NU", None)
    env["SVIDAG_PRIOR_P0"] = repr(rho_for(p))
    # A fixed particle count replaces any n-dependent schedule
    env["SVIDAG_N_PARTICLES"] = str(int(cfg["n_particles"]))
    env.pop("SVIDAG_N_PARTICLES_ABOVE", None)
    env.pop("SVIDAG_N_PARTICLES_THRESHOLD_N", None)
    # A constant z_scale replaces any n-schedule
    for k in [k for k in env if k.startswith("SVIDAG_POSTERIOR_Z_SCALE")]:
        env.pop(k)
    env["SVIDAG_POSTERIOR_Z_SCALE_INTERCEPT"] = repr(float(cfg["z_scale"]))
    env["SVIDAG_POSTERIOR_Z_SCALE_LOG10_SLOPE"] = "0"
    if cfg["tempering"] == "none":
        for k in [k for k in env if k.startswith("SVIDAG_POSTERIOR_") and "Z_SCALE" not in k]:
            env.pop(k)
    elif cfg["tempering"] != "profile":
        raise ValueError(f"Unknown tempering: {cfg['tempering']}. Options: ('none', 'profile').")
    env["SVIDAG_NUM_ITERS"] = str(int(cfg["num_iters"]))
    return {k: v for k, v in env.items() if k.startswith("SVIDAG_")}


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------
def run(X: np.ndarray, p: int, group: str, config: Dict, seed: int,
        num_samples: int = 1000) -> Tuple[np.ndarray, str, Dict]:
    """
    Fits SVI-DAG on one dataset and samples graphs.

    The runners read ``SVIDAG_EVAL_EVERY`` / ``SVIDAG_PATIENCE`` at import and
    mutate the global ``svidag.config``, so one process runs exactly one
    configuration.

    Args:
        X: Raw data [n, p]
        p: Number of variables
        group: Configuration group
        config: Configuration overrides on top of ``default_config(group)``
        seed: Seed of this replicate
        num_samples: Number of graph samples S

    Returns:
        samples: Binary graphs [S, p, p] uint8, A[i, j] = 1 means j -> i
        convention: ``"j_to_i"`` (as returned by the runner)
        info: ``fit_s``, the environment used and the effective particle count
    """
    cfg = {**default_config(group), **(config or {})}
    env = build_env(group, cfg, p)
    # The runners read SVIDAG_EVAL_EVERY / SVIDAG_PATIENCE at import time and
    # the rest at call time, so the environment is replaced before the import.
    for k in [k for k in os.environ if k.startswith("SVIDAG_")]:
        del os.environ[k]
    os.environ.update(env)
    runner = importlib.import_module(f"{cfg['runner']}.svidag_runner")
    Xs = standardize(X)
    t0 = time.time()
    A, conv = runner.run_svidag_synthetic(
        X_train_scaled=Xs, true_adj=np.zeros((p, p), np.float32),
        node_names=[f"x{i}" for i in range(p)], scenario="noninformative",
        cell_index=0, num_posterior_samples=int(num_samples), num_iters=int(cfg["num_iters"]),
        seed=int(seed), verbose=False)
    A = np.asarray(A)
    if not np.all((A == 0) | (A == 1)):
        raise RuntimeError("SVI-DAG runner returned non-binary samples.")
    A = A.astype(np.uint8)
    for a in A:
        np.fill_diagonal(a, 0)
    from svidag import config as svcfg
    info = {"fit_s": time.time() - t0, "env": env,
            "effective_n_particles": int(getattr(svcfg, "n_particles", -1))}
    return A, conv, info
