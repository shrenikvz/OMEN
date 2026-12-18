"""
Unit tests for the benchmark adapters with the real libraries (slow)

- Every per-dataset method runs end to end on a tiny problem with a tiny
  budget, returns valid binary samples and is scored

Run on a compute node only:

    pytest -m slow paper_results_reproduce/fair/tests/test_fair_smoke.py

Author: Test Suite for OMEN
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # paper_results_reproduce/

from fair import methods as M  # noqa: E402
from fair.score import score  # noqa: E402
from omen.metrics import dag_to_cpdag  # noqa: E402

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
P, N, S = 7, 120, 20
G = np.zeros((P, P), int)
G[0, 2] = G[1, 2] = G[2, 3] = G[4, 5] = 1    # i -> j: v-structure 0 -> 2 <- 1, then 2 -> 3

CASES = [
    ("BCD Nets", "lin_p25", {"num_steps": 30, "batch_size": 8}),
    ("DDS", "lin_p25", {"max_epochs": 2, "patience": 2}),
    ("DDS", "nl_p25", {"max_epochs": 2, "patience": 2, "pd_order_type": "sinkhorn",
                       "prior_p": "rho"}),
    ("BayesDAG", "lin_p25", {"max_epochs": 2, "sinkhorn_n_iter": 20}),
    ("BayesDAG", "nl_p25", {"max_epochs": 2, "sinkhorn_n_iter": 20}),
    ("DiBS", "lin_p25", {"n_particles": 6, "steps": 400, "weighting": "mixture"}),
    ("DiBS", "nl_p25", {"n_particles": 6, "steps": 300, "weighting": "mixture"}),
    ("SVI-DAG", "lin_p25", {"num_iters": 40}),
    ("SVI-DAG", "nl_p25", {"num_iters": 40, "tempering": "profile", "z_scale": 1.0}),
]


def _data(nonlinear: bool = False) -> np.ndarray:
    """Samples N rows from G with linear or tanh mechanisms, on a raw scale."""
    rng = np.random.default_rng(0)
    X = np.zeros((N, P))
    for j in range(P):                                  # 0..6 is a topological order of G
        pa = np.nonzero(G[:, j])[0]
        m = X[:, pa].sum(1) if len(pa) else 0.0
        X[:, j] = (np.tanh(m) * 2 if nonlinear else m) + 0.3 * rng.normal(size=N)
    return (X * 5 + 3).astype(np.float32)                # raw scale: adapters must standardize


class TestAdapterSmoke:
    """Tests for the adapters with the real libraries."""

    @pytest.mark.slow
    @pytest.mark.parametrize("name,group,cfg", CASES, ids=[f"{c[0]}-{c[1]}" for c in CASES])
    def test_adapter_smoke(self, name, group, cfg):
        """An adapter should return S scored binary graphs in its declared convention."""
        spec = M.METHODS[name]
        try:
            A, conv, info = spec.run(_data(group.startswith("nl")), P, group, cfg, seed=1,
                                     num_samples=S)
        except RuntimeError as e:
            if name == "DiBS" and "acyclic" in str(e):
                pytest.skip("tiny DiBS run produced no acyclic particle "
                            "(recorded as a failure in the benchmark)")
            raise
        assert A.shape == (S, P, P) and A.dtype == np.uint8
        assert conv == ("j_to_i" if name == "SVI-DAG" else "i_to_j")
        assert np.all(np.diagonal(A, axis1=1, axis2=2) == 0)
        out = score(A, conv, G.T.astype(np.int32), dag_to_cpdag(G).T.astype(np.int32))
        assert np.isfinite(out["repo_dag_E_SHD"]) and info["wall_s"] > 0
        print(f"{name}/{group}: wall {info['wall_s']:.1f}s E_SHD {out['repo_dag_E_SHD']:.2f} "
              f"mean_edges {out['mean_edges']:.2f} AUROC {out['repo_dag_AUROC']}")
