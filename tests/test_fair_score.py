"""
Unit tests for paper_results_reproduce/fair/score.py

- Perfect recovery and the two edge conventions
- Markov-equivalent graphs at DAG and CPDAG level
- V-structures at CPDAG level
- Smoothed edge log-probability and Brier score

Author: Test Suite for OMEN
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "paper_results_reproduce"))
from fair.score import score  # noqa: E402
from omen.metrics import dag_to_cpdag  # noqa: E402


def _j_to_i(G_itoj: np.ndarray) -> np.ndarray:
    """Converts an i -> j adjacency matrix to the scorer convention (j -> i)."""
    return G_itoj.T.astype(np.int32)


class TestScore:
    """Tests for the shared scoring function."""

    def test_perfect_chain_and_conventions(self):
        """Exact samples should score perfectly under either convention."""
        # Chain 0 -> 1 -> 2 in i -> j form.
        G = np.zeros((3, 3), int)
        G[0, 1] = G[1, 2] = 1
        true_adj = _j_to_i(G)
        true_cpdag = dag_to_cpdag(G).T
        S = np.repeat(G[None], 10, 0)
        out = score(S, "i_to_j", true_adj, true_cpdag)
        assert out["repo_dag_E_SHD"] == 0 and out["dag_rev1_E_SHD"] == 0
        assert out["repo_dag_E_F1"] == 1.0 and out["cpdag_entry_E_F1"] == 1.0
        assert out["cpdag_entry_E_SHD"] == 0 and out["repo_dag_Brier"] == 0.0
        # Same samples given in the scorer convention must score identically.
        out2 = score(np.transpose(S, (0, 2, 1)), "j_to_i", true_adj, true_cpdag)
        assert out2 == out

    def test_reversed_chain_is_markov_equivalent(self):
        """A reversed chain should cost SHD at DAG level and nothing at CPDAG level."""
        G = np.zeros((3, 3), int)
        G[0, 1] = G[1, 2] = 1
        R = G.T.copy()                      # 2 -> 1 -> 0, same MEC
        out = score(np.repeat(R[None], 4, 0), "i_to_j", _j_to_i(G), dag_to_cpdag(G).T)
        assert out["repo_dag_E_SHD"] == 4   # two reversals, each counted twice
        assert out["dag_rev1_E_SHD"] == 2   # each reversal counted once
        assert out["cpdag_entry_E_SHD"] == 0 and out["cpdag_entry_E_F1"] == 1.0

    def test_collider_vs_chain_differs_at_cpdag_level(self):
        """A chain scored against a collider should differ in the entry-wise CPDAG metrics."""
        V = np.zeros((3, 3), int)
        V[0, 1] = V[2, 1] = 1               # 0 -> 1 <- 2 (v-structure)
        C = np.zeros((3, 3), int)
        C[0, 1] = C[1, 2] = 1               # chain, same skeleton
        out = score(np.repeat(C[None], 3, 0), "i_to_j", _j_to_i(V), dag_to_cpdag(V).T)
        # The skeleton-only CPDAG F1 is perfect; the entry family sees both
        # compelled edges as undirected.
        assert out["repo_cpdag_E_F1"] == 1.0
        assert out["cpdag_entry_E_SHD"] == 2
        assert out["cpdag_entry_E_F1"] < 1.0

    def test_edge_lp_smoothing_and_brier(self):
        """Edge log-probability should use add-half smoothing of the edge frequencies."""
        G = np.zeros((2, 2), int)
        G[0, 1] = 1
        S = np.zeros((4, 2, 2), int)
        S[:2, 0, 1] = 1                     # edge in half the samples
        out = score(S, "i_to_j", _j_to_i(G), dag_to_cpdag(G).T)
        p = (2 + 0.5) / 5.0
        q = (0 + 0.5) / 5.0
        assert abs(out["edge_lp"] - (np.log(p) + np.log1p(-q))) < 1e-9
        assert abs(out["repo_dag_Brier"] - (0.25 + 0.0) / 2) < 1e-6
