"""
Amortized meta-learners: OMEN, its ablations and BCNP
=====================================================

The meta-learners have no per-dataset fit: a trained checkpoint maps a dataset
to posterior graph samples in one forward pass.

Checkpoints come from ``fair/checkpoints.json``, keyed by the condition's
(train_class, train_p) as "linear_25" or "nonlinear_25"; Sachs uses the
"sachs" entry.  A path is absolute or relative to the workspace
(``$OMEN_WORK``).  A null or missing entry means that no checkpoint is
registered for that key and the call fails with a clear error, which the
harness records as a failed replicate rather than skipping it.

OMEN and its ablations call ``omen.infer.sample_posterior``.  BCNP calls
``case_4/baselines/bcnp_wrapper.run``, which runs the PyTorch model in its own
interpreter.

Convention: OMEN and BCNP both return G[i, j] = 1 meaning i -> j ("i_to_j").

Author: Shrenik Zinage
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple, Union

import numpy as np

from .common import FAIR_DIR, PROJECT_DIR, standardize

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CHECKPOINTS_JSON = FAIR_DIR / "checkpoints.json"

# (samples [S, p, p], convention, info)
Result = Tuple[np.ndarray, str, Dict]


# ---------------------------------------------------------------------------
# Checkpoint lookup
# ---------------------------------------------------------------------------
class PendingCheckpoint(RuntimeError):
    """Raised when no checkpoint is registered for a (method, group) pair."""


def checkpoint_key(group: str) -> str:
    """
    Returns the ``checkpoints.json`` key of a group.

    Args:
        group: ``"sachs"``, or ``"lin_p<P>"`` / ``"nl_p<P>"``

    Returns:
        ``"sachs"``, ``"linear_<P>"`` or ``"nonlinear_<P>"``
    """
    if group == "sachs":
        return "sachs"
    mechanism, p = group.split("_p")
    return f"{'linear' if mechanism == 'lin' else 'nonlinear'}_{int(p)}"


def checkpoint_for(method: str, group: str,
                   path: Union[str, Path] = CHECKPOINTS_JSON) -> str:
    """
    Returns the checkpoint directory of a meta-learner for a group.

    Args:
        method: Key in ``checkpoints.json``: ``"omen"``, ``"bcnp"`` or an
            ablation slug
        group: Configuration group
        path: The checkpoint table (JSON)

    Returns:
        Absolute path of the checkpoint directory
    """
    table = json.loads(open(path).read())
    entry: Optional[str] = table.get(method, {}).get(checkpoint_key(group))
    if entry in (None, "", "PENDING"):
        raise PendingCheckpoint(f"{method}: no checkpoint registered for "
                                f"{checkpoint_key(group)!r} in {path}.")
    # Relative entries are relative to the workspace
    if not entry.startswith("/"):
        entry = str(PROJECT_DIR / entry)
    return entry


# ---------------------------------------------------------------------------
# OMEN and its ablations
# ---------------------------------------------------------------------------
def omen_default_config(group: str) -> Dict:
    """
    Returns OMEN's single configuration (it has no per-dataset hyperparameters).

    The one entry names the sampler, ancestral sampling from the amortized
    posterior; it is part of every stored result record.
    """
    return {"variant": "amortized"}


def _omen_run(method_key: str, X: np.ndarray, p: int, group: str, config: Dict, seed: int,
              num_samples: int) -> Result:
    """
    Samples graphs from an OMEN checkpoint.

    Args:
        method_key: Key in ``checkpoints.json`` (``"omen"`` or an ablation slug)
        X: Raw data [n, p]
        p: Number of variables
        group: Configuration group
        config: Complete configuration
        seed: Sampling seed
        num_samples: Number of graph samples S

    Returns:
        samples: Binary graphs [S, p, p] uint8, G[i, j] = 1 means i -> j
        convention: ``"i_to_j"``
        info: Sampler record plus ``fit_s`` and ``checkpoint``
    """
    from omen.infer import sample_posterior
    ckpt = checkpoint_for(method_key, group)
    if config.get("variant", "amortized") != "amortized":
        raise ValueError(f"Unknown variant: {config['variant']}. Options: ('amortized',).")
    Xs = standardize(X)
    t0 = time.time()
    graphs, info = sample_posterior(np.asarray(Xs, np.float32), ckpt,
                                    num_samples=int(num_samples), seed=int(seed))
    # Crop to [p, p] in case the checkpoint pads to a wider dimension
    A = (np.asarray(graphs)[:, :p, :p] != 0).astype(np.uint8)
    return A, "i_to_j", {"fit_s": time.time() - t0, "checkpoint": ckpt, **info}


def omen_run(X: np.ndarray, p: int, group: str, config: Dict, seed: int,
             num_samples: int = 1000) -> Result:
    """Runs OMEN on one dataset; see ``_omen_run`` for the arguments."""
    return _omen_run("omen", X, p, group, {**omen_default_config(group), **(config or {})},
                     seed, num_samples)


def omen_ablation_runner(method_key: str) -> Callable[..., Result]:
    """
    Returns the adapter of a single-change ablation of OMEN.

    Args:
        method_key: Ablation slug; its checkpoint is ``checkpoints.json[method_key]``

    Returns:
        A function with the signature of ``omen_run``
    """
    def run(X: np.ndarray, p: int, group: str, config: Dict, seed: int,
            num_samples: int = 1000) -> Result:
        return _omen_run(method_key, X, p, group,
                         {**omen_default_config(group), **(config or {})}, seed, num_samples)
    return run


# ---------------------------------------------------------------------------
# BCNP
# ---------------------------------------------------------------------------
def bcnp_default_config(group: str) -> Dict:
    """Returns BCNP's single configuration: device chosen at run time, last epoch."""
    return {"device": "auto", "epoch": None}


def bcnp_run(X: np.ndarray, p: int, group: str, config: Dict, seed: int,
             num_samples: int = 1000) -> Result:
    """
    Samples graphs from a BCNP checkpoint.

    Args:
        X: Raw data [n, p]
        p: Number of variables
        group: Configuration group
        config: Configuration overrides (``device``, ``epoch``)
        seed: Sampling seed
        num_samples: Number of graph samples S

    Returns:
        samples: Binary graphs [S, p, p] uint8, A[i, j] = 1 means i -> j
        convention: ``"i_to_j"``
        info: ``fit_s`` and ``checkpoint``
    """
    cfg = {**bcnp_default_config(group), **(config or {})}
    ckpt = checkpoint_for("bcnp", group)
    try:
        from case_4.baselines import bcnp_wrapper
    except ImportError as e:  # pragma: no cover
        raise PendingCheckpoint(f"bcnp_wrapper not importable: {e!r}")
    Xs = standardize(X)
    t0 = time.time()
    A, conv = bcnp_wrapper.run(Xs, int(p), num_posterior_samples=int(num_samples),
                               seed=int(seed), checkpoint_dir=ckpt, epoch=cfg["epoch"],
                               device=cfg["device"])
    A = (np.asarray(A) != 0).astype(np.uint8)
    return A, conv, {"fit_s": time.time() - t0, "checkpoint": ckpt}
