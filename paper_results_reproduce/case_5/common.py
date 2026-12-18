#!/usr/bin/env python
"""
Case 5: synthetic linear ER DAGs, 50 variables (dataset generator)
==================================================================

Generates the linear-Gaussian benchmark datasets with p = 50 variables:

    * ER, p = 50, s = 80   ("ER_p50_s80")

Graph generation: ``nx.gnm_random_graph(p, s)`` gives an undirected ER graph
with **exactly** s edges; we then orient each edge ``(u, v)`` according to a
uniformly-random topological ordering.  For the linear SEM we draw weights
~ Uniform([-0.7,-0.3] U [0.3,0.7]) via
``omen.simulator.simulate_sem(weight_range=(0.3, 0.7))`` and N(0, 1) noise.

Every (scenario label, n, replicate) triple has its own seed, so each dataset
is reproducible and every method sees the same data for the same cell.

Usage
-----
    from case_5.common import GraphScenario, generate_dataset

    scenario = GraphScenario(label="ER_p50_s80", p=50, s=80, sem_type="linear")
    dataset = generate_dataset(scenario, num_samples=100, replicate=0)

Author: Shrenik Zinage
"""

from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
import networkx as nx

# ---------------------------------------------------------------------------
# Path plumbing -- make omen, the SVI-DAG baseline and case_4's wrappers importable.
# ---------------------------------------------------------------------------
_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent.parent
_SRC_ROOT = _REPO_ROOT / "src"
_CASE4_DIR = _REPO_ROOT / "paper_results_reproduce" / "case_4"
_SVIDAG_ROOT = _REPO_ROOT / "other_algorithms" / "codes_jax" / "svidag"
for _p in (str(_REPO_ROOT), str(_SRC_ROOT), str(_SVIDAG_ROOT),
           str(_CASE4_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
# Force the case-local dir to sys.path[0], so that this case's modules take
# precedence over same-named modules of the other cases.
_local = str(_THIS_DIR)
if _local in sys.path:
    sys.path.remove(_local)
sys.path.insert(0, _local)

from omen.simulator import simulate_sem  # noqa: E402
from omen.metrics import dag_to_cpdag  # noqa: E402


# ---------------------------------------------------------------------------
# Graph scenario
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GraphScenario:
    """One paper-table row's graph configuration."""
    label: str        # Pretty-printable scenario label, e.g. "ER_p50_s80".
    p: int            # Number of nodes.
    s: int            # Number of (directed) edges.
    sem_type: str = "linear"
    weight_range: Tuple[float, float] = (0.3, 0.7)
    noise_scale: float = 1.0


# ---------------------------------------------------------------------------
# Synthetic dataset container
# ---------------------------------------------------------------------------
@dataclass
class SyntheticDataset:
    """One (graph, observational data) pair, drawn iid for one replicate."""
    X: np.ndarray                # [N, p] float32 observations
    true_adj: np.ndarray         # [p, p] int32 ground-truth DAG, scorer convention (j->i)
    true_cpdag: np.ndarray       # [p, p] int32 ground-truth CPDAG
    node_names: List[str]
    num_nodes: int
    scenario_label: str
    num_samples: int
    replicate: int


# ---------------------------------------------------------------------------
# Random-DAG generator with a fixed edge count
# ---------------------------------------------------------------------------
def _random_er_dag_fixed_edges(p: int, s: int, rng_seed: int) -> np.ndarray:
    """
    Sample an Erdos-Renyi graph with **exactly s undirected edges** on p
    nodes (``nx.gnm_random_graph``), then orient each edge along a uniformly
    random topological ordering of the p nodes.

    Returns the adjacency matrix in scorer convention: ``A[i, j] = 1``
    iff ``j -> i``.

    Notes
    -----
    The maximum directed-edge count for a DAG on p nodes is ``p*(p-1)/2``;
    if ``s`` exceeds that an error is raised.  ``nx.gnm_random_graph`` itself
    silently caps at ``p*(p-1)/2`` edges, so we add an explicit check to
    avoid silently dropping edges.
    """
    if s < 0 or s > p * (p - 1) // 2:
        raise ValueError(
            f"Cannot place {s} undirected edges on {p} nodes "
            f"(max = {p * (p - 1) // 2})."
        )
    G_undirected = nx.gnm_random_graph(p, s, seed=int(rng_seed))

    rng = np.random.default_rng(int(rng_seed))
    perm = list(rng.permutation(p))
    order = {node: i for i, node in enumerate(perm)}

    G_dag = nx.DiGraph()
    G_dag.add_nodes_from(range(p))
    for u, v in G_undirected.edges():
        if order[u] < order[v]:
            G_dag.add_edge(u, v)
        else:
            G_dag.add_edge(v, u)
    if not nx.is_directed_acyclic_graph(G_dag):
        raise RuntimeError("Generated graph is not a DAG (should be impossible).")

    # NetworkX: A[i,j] = 1 means i -> j.  Scorer: A[i,j] = 1 means j -> i.
    adj_nx = nx.to_numpy_array(G_dag, dtype=np.int32)
    return adj_nx.T.astype(np.int32)


def generate_dataset(
    scenario: GraphScenario,
    num_samples: int,
    replicate: int,
) -> SyntheticDataset:
    """
    Draw one (graph, data) replicate for the given scenario and sample size.

    A unique seed is built from the (scenario_label, num_samples, replicate)
    triple so that every cell of the benchmark is reproducible while
    different cells see independent draws.
    """
    seed_str = f"case5|{scenario.label}|n={num_samples}|rep={replicate}"
    # NOTE: a *deterministic* digest, not builtin hash() -- Python salts str
    # hashes per process (PYTHONHASHSEED), which would hand every parallel
    # algorithm job a different graph/dataset for the same cell and make the
    # paired cross-algorithm comparison meaningless.
    rng_seed = int.from_bytes(
        hashlib.sha256(seed_str.encode("utf-8")).digest()[:4], "little"
    )

    adj = _random_er_dag_fixed_edges(scenario.p, scenario.s, rng_seed=rng_seed)

    # Use a *different* seed for the SEM draw so the data RNG is decorrelated
    # from the graph RNG.
    data, _W = simulate_sem(
        adj,
        num_samples=num_samples,
        sem_type=scenario.sem_type,
        noise_scale=scenario.noise_scale,
        weight_range=scenario.weight_range,
        rng_seed=rng_seed + 1,
    )

    # Pre-compute the ground-truth CPDAG so per-replicate metric calls are cheap.
    # dag_to_cpdag expects i->j convention; transpose in and out.
    true_cpdag = dag_to_cpdag(adj.T).T.astype(np.int32)

    return SyntheticDataset(
        X=data.astype(np.float32),
        true_adj=adj.astype(np.int32),
        true_cpdag=true_cpdag,
        node_names=[f"x{i}" for i in range(scenario.p)],
        num_nodes=scenario.p,
        scenario_label=scenario.label,
        num_samples=num_samples,
        replicate=replicate,
    )
