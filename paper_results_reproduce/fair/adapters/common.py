"""
Shared helpers for the method adapters (NumPy only)
===================================================

Nothing in this module imports JAX or PyTorch, so ``fair.methods`` and the
unit tests can import it on a login node.

It holds the directory constants, the list of configuration groups, the
matched prior edge probability, the standardization every adapter applies,
and small checks on adapter output.

Author: Shrenik Zinage
"""

from __future__ import annotations

import os
import resource
import subprocess
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np

# ---------------------------------------------------------------------------
# Path plumbing -- make src/ (omen), the SVI-DAG baseline, paths.py and the case_N modules
# importable.
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent
FAIR_DIR = _HERE.parent                          # paper_results_reproduce/fair/
PAPER_DIR = FAIR_DIR.parent                      # paper_results_reproduce/
REPO_DIR = PAPER_DIR.parent                      # repository root
PRR_DIR = PAPER_DIR                              # case_N modules and baseline runners
SVIDAG_DIR = REPO_DIR / "other_algorithms" / "codes_jax" / "svidag"   # the SVI-DAG baseline
for _p in (str(REPO_DIR / "src"), str(SVIDAG_DIR), str(PAPER_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# results/ and the checkpoints are relative to the workspace ($OMEN_WORK).
from paths import WORK as PROJECT_DIR  # noqa: E402

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
# Configuration groups: (meta-training class, meta-training dimension), plus
# Sachs.  A method's configuration is selected once per group.
GROUPS = ("lin_p25", "nl_p25", "sachs")


# ---------------------------------------------------------------------------
# Matched prior
# ---------------------------------------------------------------------------
def rho_for(p: int) -> float:
    """
    Returns the matched prior edge probability (FAIRNESS.md, section 3).

    The meta-training prior has E[m] = 1.5 p edges over p (p - 1) / 2 pairs.

    Args:
        p: Number of variables

    Returns:
        rho = 3 / (p - 1)
    """
    return 3.0 / (int(p) - 1)


def edges_per_node_for(p: int) -> float:
    """
    Returns the expected edges per node implied by rho.

    Args:
        p: Number of variables

    Returns:
        rho (p - 1) / 2, which is 1.5 for every p
    """
    return rho_for(p) * (int(p) - 1) / 2.0


def is_linear_group(group: str) -> bool:
    """
    Tells whether a group uses the linear model variants.

    Args:
        group: One of ``GROUPS``

    Returns:
        True for the linear groups, False for the nonlinear groups and Sachs
    """
    if group not in GROUPS:
        raise ValueError(f"Unknown group: {group}. Options: {GROUPS}.")
    return group.startswith("lin_")


# ---------------------------------------------------------------------------
# Data and sample helpers
# ---------------------------------------------------------------------------
def standardize(X: np.ndarray) -> np.ndarray:
    """
    Z-scores each column on the given data.

    This is sklearn's ``StandardScaler`` rule, as every case runner applies
    it: population standard deviation (ddof = 0), and zero-variance columns
    are left centred.

    Args:
        X: Raw data [n, p]

    Returns:
        Standardized data [n, p], float32
    """
    X = np.asarray(X, dtype=np.float64)
    mu = X.mean(0, keepdims=True)
    sd = X.std(0, keepdims=True)
    sd = np.where(sd == 0.0, 1.0, sd)
    return ((X - mu) / sd).astype(np.float32)


def is_dag(A: np.ndarray) -> bool:
    """
    Tests acyclicity with Kahn's algorithm.

    Args:
        A: Binary adjacency [d, d], in either orientation convention

    Returns:
        True if the graph has no directed cycle and no self-loop
    """
    A = (np.asarray(A) != 0).astype(np.int64)
    if np.any(np.diag(A)):                     # self-loops count as cycles
        return False
    indeg = A.sum(0)
    stack = [i for i in range(A.shape[0]) if indeg[i] == 0]
    seen = 0
    while stack:
        i = stack.pop()
        seen += 1
        for j in np.nonzero(A[i])[0]:
            indeg[j] -= 1
            if indeg[j] == 0:
                stack.append(int(j))
    return seen == A.shape[0]


def as_binary(samples: np.ndarray) -> np.ndarray:
    """
    Casts {0, 1}-valued samples to uint8, refusing anything that is not binary.

    Args:
        samples: Graph samples [S, p, p]

    Returns:
        The same samples as uint8
    """
    S = np.asarray(samples)
    if not np.all((S == 0) | (S == 1)):
        raise ValueError("Adapter produced non-binary samples.")
    return S.astype(np.uint8)


# ---------------------------------------------------------------------------
# Device and memory record
# ---------------------------------------------------------------------------
def device_info() -> Dict[str, Optional[str]]:
    """
    Reports the accelerator and the peak memory of this process.

    No framework is imported here: JAX is queried only if the method already
    imported it, and otherwise ``nvidia-smi`` names the GPU.

    Returns:
        Dict with ``device``, ``device_kind``, ``peak_device_bytes``,
        ``peak_host_rss_bytes`` and ``peak_child_rss_bytes``
    """
    out: Dict[str, Optional[str]] = {"device": None, "device_kind": None,
                                     "peak_device_bytes": None}
    # JAX device, if JAX is loaded
    jax = sys.modules.get("jax")
    if jax is not None:
        try:
            dev = jax.devices()[0]
            out["device"] = str(dev.platform)
            out["device_kind"] = str(getattr(dev, "device_kind", dev))
            stats = dev.memory_stats() if hasattr(dev, "memory_stats") else None
            if stats:
                out["peak_device_bytes"] = int(stats.get("peak_bytes_in_use", 0)) or None
        except Exception:  # noqa: BLE001
            pass
    # A GPU used through a child process (BCNP runs in its own interpreter)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if out["device_kind"] is None and visible not in ("", "-1"):
        try:
            name = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                  capture_output=True, text=True, timeout=20).stdout.strip()
            out["device"], out["device_kind"] = "gpu", name.splitlines()[0] if name else None
        except Exception:  # noqa: BLE001
            pass
    if out["device"] is None:
        out["device"], out["device_kind"] = "cpu", "cpu"
    # ru_maxrss is in KiB on Linux; child processes are counted separately.
    out["peak_host_rss_bytes"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    out["peak_child_rss_bytes"] = (
        int(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss) * 1024)
    return out
