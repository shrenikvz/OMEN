#!/usr/bin/env python
"""
DiBS: memory rule for the Monte Carlo gradient
==============================================

``_grad_mc_chunk_for`` chooses the chunk size of DiBS's Monte Carlo gradient
estimate (``grad_mc_chunk_size`` of the JAX port in
``other_algorithms/codes_jax/dibs``) so that the parent-masked data tensor
stays under a fixed memory target.  Chunking changes memory use only, not the
estimator.  The DiBS adapter of the benchmark (``fair/adapters/dibs_fair.py``)
calls it for the nonlinear model.

Author: Shrenik Zinage
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

_THIS_DIR = Path(__file__).resolve().parent
_CASE4_DIR = _THIS_DIR.parent
_REPO_ROOT = _CASE4_DIR.parent.parent
_DIBS_ROOT = _REPO_ROOT / "other_algorithms" / "codes_jax" / "dibs"
for p in (str(_DIBS_ROOT),):
    if p not in sys.path:
        sys.path.insert(0, p)


#: Peak per-step footprint of the parent-masked data tensor we aim to stay
#: under, in float32 elements.  6 GiB is the n=10^3 footprint, which ran
#: comfortably on the 40 GB A100s.
_GRAD_MC_TARGET_ELEMENTS = 6 * (2 ** 30) // 4

#: Candidate chunk sizes; must divide n_grad_mc_samples (128).
_GRAD_MC_CHUNKS = (128, 64, 32, 16, 8, 4, 2, 1)


def _grad_mc_chunk_for(n_obs: int, n_particles: int, d: int) -> Optional[int]:
    """Largest chunk keeping ``n_particles * chunk * d * n_obs * d`` under the
    target, or None when the unchunked path already fits."""
    per_sample = n_particles * d * n_obs * d
    for chunk in _GRAD_MC_CHUNKS:
        if per_sample * chunk <= _GRAD_MC_TARGET_ELEMENTS:
            return None if chunk == _GRAD_MC_CHUNKS[0] else chunk
    return 1
