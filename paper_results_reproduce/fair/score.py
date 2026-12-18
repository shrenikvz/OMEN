"""
Shared scoring path for every method (the evaluator hashed by the protocol).

Input: binary posterior samples in any convention plus a Cell.  Steps:
  1. common.normalise_convention -> scorer convention (A[i, j] = 1 means j -> i),
     the same function the repository harness uses;
  2. binarize at 0.5 and zero the diagonal (the repository's binarize_and_clean);
     every method in this benchmark returns binary samples, so this is a no-op
     check rather than a threshold on magnitudes (see fair/FAIRNESS.md, item d);
  3. metrics.

Reported metric families
------------------------
repo_dag    omen.metrics.compute_expected_metrics (E-SHD with reversals = 2, E-TPR,
            E-F1, Brier and AUROC of edge frequencies), unchanged.
repo_cpdag  omen.metrics.compute_expected_metrics_cpdag, unchanged (its F1, Brier and
            AUROC are skeleton-only; kept for continuity with the repository).
cpdag_entry CPDAG adjacency entries scored directly: entry (i, j) is 1 when the CPDAG
            has i -> j or i - j.  E-SHD = mean over samples of the number of entry
            mismatches counted per unordered pair (0 or 1), E-F1 on entries, Brier and
            AUROC of entry frequencies.  Unlike repo_cpdag this scores compelled
            orientations.  Primary CPDAG-level family (fair/FAIRNESS.md, metric note).
dag_rev1    DAG E-SHD with a reversal counted once (per unordered pair).
edge_lp     sum over off-diagonal (i, j) of log Bernoulli(G*_ij; p_ij) with
            p_ij = (count_ij + 0.5) / (S + 1), the BCNP log-probability metric with a
            pre-registered Jeffreys smoothing so methods with p in {0, 1} stay finite.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
for p in (str(_REPO / "src"), str(_HERE.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

from case_4.common import binarize_and_clean, normalise_convention  # noqa: E402
from omen.metrics import (compute_expected_metrics, compute_expected_metrics_cpdag,  # noqa: E402
                          dag_to_cpdag, _compute_auroc_from_flat)


def _offdiag(d):
    return ~np.eye(d, dtype=bool)


def _auroc(p, y):
    if y.min() == y.max():
        return float("nan")
    return float(_compute_auroc_from_flat(p.astype(np.float64), y.astype(np.int32)))


def _pair_mismatch(A, B):
    """Number of unordered pairs {i<j} where the (A_ij, A_ji) pattern differs from B's."""
    iu = np.triu_indices(A.shape[0], 1)
    return int(np.sum((A[iu] != B[iu]) | (A.T[iu] != B.T[iu])))


def _f1(pred, true):
    tp = np.sum(pred & true); fp = np.sum(pred & ~true); fn = np.sum(~pred & true)
    if tp == 0:
        return 0.0
    prec, rec = tp / (tp + fp), tp / (tp + fn)
    return float(2 * prec * rec / (prec + rec))


def score(samples: np.ndarray, convention: str, true_adj: np.ndarray, true_cpdag: np.ndarray) -> Dict[str, float]:
    A = normalise_convention(np.asarray(samples), convention)
    if not np.all((A == 0) | (A == 1)):
        raise ValueError("scoring expects binary graph samples; convert weighted samples in the method adapter")
    A_bin = binarize_and_clean(A.astype(np.float32), threshold=0.5)
    S, d, _ = A_bin.shape
    off = _offdiag(d)
    freq = A_bin.mean(0).astype(np.float64)
    freq[~off] = 0.0
    out: Dict[str, float] = {"num_samples": S}

    rd = compute_expected_metrics(A_bin, true_adj, pred_probs=freq.astype(np.float32))
    out.update({f"repo_dag_{k}": (None if v is None else float(v)) for k, v in rd.items()})
    rc = compute_expected_metrics_cpdag(A_bin, true_cpdag, pred_probs=freq.astype(np.float32))
    out.update({f"repo_cpdag_{k}": (None if v is None else float(v)) for k, v in rc.items()})

    # CPDAG-entry family.  dag_to_cpdag expects i->j, so transpose in and out.
    cps = np.stack([dag_to_cpdag(a.T).T for a in A_bin]).astype(bool)
    tc = true_cpdag.astype(bool)
    cfreq = cps.mean(0).astype(np.float64)
    out["cpdag_entry_E_SHD"] = float(np.mean([_pair_mismatch(c, tc) for c in cps]))
    out["cpdag_entry_E_F1"] = float(np.mean([_f1(c[off], tc[off]) for c in cps]))
    out["cpdag_entry_Brier"] = float(np.mean((cfreq[off] - tc[off]) ** 2))
    out["cpdag_entry_AUROC"] = _auroc(cfreq[off], tc[off])

    ta = true_adj.astype(bool)
    out["dag_rev1_E_SHD"] = float(np.mean([_pair_mismatch(a.astype(bool), ta) for a in A_bin]))
    counts = A_bin.sum(0).astype(np.float64)
    p = (counts + 0.5) / (S + 1.0)
    y = ta.astype(np.float64)
    out["edge_lp"] = float(np.sum((y * np.log(p) + (1 - y) * np.log1p(-p))[off]))
    out["mean_edges"] = float(A_bin.sum((1, 2)).mean())
    out["true_edges"] = int(ta.sum())
    return out
