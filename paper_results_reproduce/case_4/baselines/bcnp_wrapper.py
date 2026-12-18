#!/usr/bin/env python
"""
Baseline wrapper: BCNP (Bayesian Causal Neural Process, amortised)
==================================================================

BCNP is an *amortised* posterior: a transformer meta-trained on simulated
datasets (see ``paper_results_reproduce/bcnp/``) maps a dataset ``X [n, d]``
to DAG samples in one forward pass.  There is no per-dataset fitting, so
this wrapper only (i) hands ``X`` to a trained checkpoint and (ii) returns
the samples.

Process isolation
-----------------
BCNP is PyTorch code: it needs torch 2.4 and its own pinned stack (the
``bcnp-torch`` environment, ``$BCNP_PYTHON``), and the JAX environment cannot
import torch.  ``run`` therefore writes ``X`` to a temporary ``.npy``, calls
``paper_results_reproduce/bcnp/eval_bcnp.py sample`` in the BCNP interpreter
(``PYTHONPATH`` = the BCNP checkout ``$BCNP_REPO``, ``WANDB_MODE=disabled``), and
reads the samples back from an ``.npz``.  If the caller is a JAX process
that pre-allocated most of the GPU (``XLA_PYTHON_CLIENT_PREALLOCATE``
default), the torch child may not find GPU memory: pass ``device="cpu"`` or
set ``XLA_PYTHON_CLIENT_PREALLOCATE=false`` in the parent.

Input
-----
``X_train`` is z-scored again inside the child exactly as BCNP's loader
does (per variable, numpy biased std; ``datautils.py:182-185``) -- this is
idempotent for already-standardised input.  The checkpoint has a FIXED node
width ``num_nodes`` (``config.json``; ``causaltransformernp.py:502-503``):

  * ``d == num_nodes``  -- plain forward pass;
  * ``d <  num_nodes``  -- zero-pad to ``num_nodes`` columns with the
    ``MultipleFileDatasetWithPadding`` attention mask (``datautils.py:200-235``)
    and crop the samples back to ``[S, d, d]``.  NOTE: the Table-7 model is
    meta-trained on d=20 only, so padded inputs are outside its training
    distribution (the released code supports the path; the paper's 20-node
    experiments never exercise it);
  * ``d >  num_nodes``  -- refused with ``ValueError``.

Output / adjacency convention
-----------------------------
Hard 0/1 DAG samples ``[S, d, d]`` (every BCNP sample is acyclic,
``G = sigma(Phi) * (Q M Q^T)`` with ``M`` strictly lower-triangular).  BCNP's
label convention is ``A[i, j] = 1  <=>  i -> j`` (parents of node ``i`` are
column ``i``, ``functions_generator.py:298,307``; checked empirically by
``bcnp/check_generator_convention.py``).  We return ``"i_to_j"`` so
``common.normalise_convention`` transposes into the scorer's ``j -> i``.

Author: Shrenik Zinage
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Path plumbing -- the BCNP driver scripts live in paper_results_reproduce/bcnp.
# ---------------------------------------------------------------------------
_THIS_DIR = Path(__file__).resolve().parent
_CASE4_DIR = _THIS_DIR.parent
_BCNP_DRIVER_DIR = _CASE4_DIR.parent / "bcnp"
if str(_BCNP_DRIVER_DIR) not in sys.path:
    sys.path.insert(0, str(_BCNP_DRIVER_DIR))

import bcnp_paths as _P  # noqa: E402  (no torch import; safe in the JAX env)

#: Default checkpoint directory (the Table-7 reproduction run).  Override with
#: ``checkpoint_dir=`` or ``$BCNP_CKPT_DIR``.
DEFAULT_CKPT_DIR = Path(
    os.environ.get("BCNP_CKPT_DIR", _P.model_dir(_P.BCNP_WORK, _P.REPRO_RUN_NAME))
)
_EVAL_SCRIPT = _BCNP_DRIVER_DIR / "eval_bcnp.py"


def trained_num_nodes(checkpoint_dir: Path) -> int:
    """Node width the checkpoint was trained for (from its config.json)."""
    cfg_path = Path(checkpoint_dir) / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"BCNP checkpoint config not found: {cfg_path}")
    with open(cfg_path) as f:
        return int(json.load(f)["num_nodes"])


def _call_bcnp_sampler(
    X: np.ndarray,
    checkpoint_dir: Path,
    num_samples: int,
    seed: int,
    epoch: Optional[int],
    device: str,
    timeout: Optional[float],
    verbose: bool,
) -> np.ndarray:
    """Run ``eval_bcnp.py sample`` in the BCNP interpreter; returns uint8
    samples ``[S, d, d]`` in BCNP's ``i -> j`` convention."""
    py = Path(_P.BCNP_PYTHON)
    if not py.exists():
        raise FileNotFoundError(f"BCNP python not found: {py} (set $BCNP_PYTHON)")
    with tempfile.TemporaryDirectory(prefix="bcnp_wrap_") as td:
        x_path = Path(td) / "X.npy"
        out_path = Path(td) / "samples.npz"
        np.save(x_path, np.asarray(X, dtype=np.float64))
        cmd = [str(py), str(_EVAL_SCRIPT), "sample",
               "--x", str(x_path), "--ckpt-dir", str(checkpoint_dir),
               "--out", str(out_path), "--num-samples", str(int(num_samples)),
               "--seed", str(int(seed)), "--device", str(device)]
        if epoch is not None:
            cmd += ["--epoch", str(int(epoch))]
        proc = subprocess.run(
            cmd, env=_P.bcnp_subprocess_env(), cwd=str(_BCNP_DRIVER_DIR),
            capture_output=True, text=True, timeout=timeout,
        )
        if verbose or proc.returncode != 0:
            sys.stderr.write(proc.stdout[-4000:])
            sys.stderr.write(proc.stderr[-4000:])
        if proc.returncode != 0:
            raise RuntimeError(
                f"BCNP sampler failed (exit {proc.returncode}); cmd: {' '.join(cmd)}"
            )
        with np.load(out_path) as z:
            if str(z["convention"]) != "i_to_j":
                raise RuntimeError(f"unexpected convention from sampler: {z['convention']}")
            return np.array(z["samples"])


def run(
    X_train: np.ndarray,
    num_nodes: int,
    num_posterior_samples: int = 100,
    seed: int = 0,
    checkpoint_dir: Optional[str] = None,
    epoch: Optional[int] = None,
    device: str = "auto",
    timeout: Optional[float] = 3600.0,
    verbose: bool = False,
) -> Tuple[np.ndarray, str]:
    """
    Draw ``num_posterior_samples`` DAG samples from a trained BCNP checkpoint.

    Returns
    -------
    A_samples : [S, d, d] float32, entries in {0, 1}
    convention : "i_to_j"
    """
    X = np.asarray(X_train)
    if X.ndim != 2:
        raise ValueError(f"X_train must be [n, d], got shape {X.shape}")
    n, d = X.shape
    if d != int(num_nodes):
        raise ValueError(f"X_train has {d} columns but num_nodes={num_nodes}")
    ckpt = Path(checkpoint_dir) if checkpoint_dir is not None else DEFAULT_CKPT_DIR
    width = trained_num_nodes(ckpt)
    if d > width:
        raise ValueError(
            f"BCNP checkpoint {ckpt} was meta-trained for num_nodes={width}; it cannot "
            f"score d={d} > {width} variables. Train a wider model (train_bcnp.py --num-nodes)."
        )
    A = _call_bcnp_sampler(
        X, ckpt, num_samples=int(num_posterior_samples), seed=int(seed),
        epoch=epoch, device=device, timeout=timeout, verbose=verbose,
    )
    if A.shape != (int(num_posterior_samples), d, d):
        raise RuntimeError(
            f"BCNP returned shape {A.shape}, expected ({num_posterior_samples}, {d}, {d})"
        )
    return A.astype(np.float32), "i_to_j"
