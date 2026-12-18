'''
Simulator module for OMEN: meta-training and shift-test simulators with an
explicit latent order.

Every graph is built as: draw an order pi uniformly, choose an undirected
skeleton, orient each skeleton edge along pi.  This is the generator of the
benchmark's test data (paper_results_reproduce/case_2/common.py:
gnm_random_graph oriented by a random permutation) and of BCNP (igraph ER
with m edges, then a random permutation), so p(pi | G) is uniform over the
linear extensions of G.

Mechanisms come from ``simulate_sem``, which also generates the benchmark's
test data, so meta-training and in-distribution test data share one SEM code.
``simulate`` returns G[i, j] = 1 meaning i -> j; ``simulate_sem`` takes the
transposed layout (A[i, j] = 1 meaning j -> i) of the benchmark scorer.

Author: Shrenik Zinage
'''

import hashlib
from dataclasses import dataclass
from typing import Optional, Tuple

import networkx as nx
import numpy as np


# =============================================================================
# Seeds and Specification
# =============================================================================

def stable_seed(*parts) -> int:
    """
    Derives a reproducible seed from a tuple of names and integers.

    The parts are joined with "|" and hashed with SHA-256, so the seed depends
    on neither the Python hash seed nor the platform.  The first part acts as
    a namespace that keeps corpora, benchmark data and test data disjoint.

    Args:
        *parts: Strings or integers that identify one dataset

    Returns:
        Seed in [0, 2^63)
    """
    text = "|".join(str(p) for p in parts)
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "little") % (2 ** 63)


@dataclass(frozen=True)
class SimSpec:
    """
    Specification of one simulator.

    The field names are stored in corpus manifests (``manifest.json``) and
    read back as ``SimSpec(**spec)``, so they must not be renamed.
    """
    p: int                           # Number of nodes
    m_min: int                       # Minimum number of edges
    m_max: int                       # Maximum number of edges (inclusive)
    mechanism: str = "linear"        # linear | nonlinear | mim | gp | nig
    graph: str = "er"                # er | sf | er_bern (edge prob rho per forward pair)
    rho: float = 0.3                 # Used by graph="er_bern"
    nig_tau2: float = 1.0            # Used by mechanism="nig" (model of scores.NIGPrior)
    nig_a0: float = 3.0              # Used by mechanism="nig"
    nig_b0: float = 2.0              # Used by mechanism="nig"
    noise: str = "gaussian"          # Passed to simulate_sem
    n: int = 1000                    # Number of observations per dataset
    weight_range: Tuple[float, float] = (0.3, 0.7)   # Passed to simulate_sem
    noise_scale: float = 1.0         # Passed to simulate_sem
    standardize: bool = True         # Standardize the columns of the returned data


# =============================================================================
# Graph Generators
# =============================================================================

def skeleton_er(p: int, m: int, rng) -> np.ndarray:
    """
    Draws an Erdos-Renyi skeleton with exactly m edges.

    Args:
        p: Number of nodes
        m: Number of undirected edges
        rng: NumPy random generator

    Returns:
        Symmetric boolean adjacency [p, p]
    """
    iu = np.triu_indices(p, 1)
    chosen = rng.choice(len(iu[0]), size=m, replace=False)
    S = np.zeros((p, p), dtype=bool)
    S[iu[0][chosen], iu[1][chosen]] = True
    return S | S.T


def skeleton_sf(p: int, m: int, rng) -> np.ndarray:
    """
    Draws a scale-free skeleton by Barabasi-Albert preferential attachment
    with k = max(1, round(m / p)) edges per new node.

    Args:
        p: Number of nodes
        m: Target number of undirected edges
        rng: NumPy random generator

    Returns:
        Symmetric boolean adjacency [p, p]
    """
    k = max(1, int(round(m / p)))
    S = np.zeros((p, p), dtype=bool)
    deg = np.zeros(p)
    # Start from a clique on the first k + 1 nodes
    start = min(k + 1, p)
    for i in range(start):
        for j in range(i):
            S[i, j] = S[j, i] = True
    deg[:start] = S[:start].sum(1)
    # Attach every further node to k earlier nodes, proportionally to degree
    for i in range(start, p):
        prob = deg[:i] / deg[:i].sum()
        targets = rng.choice(i, size=min(k, i), replace=False, p=prob)
        S[i, targets] = S[targets, i] = True
        deg = S.sum(1).astype(float)
    return S


def orient(skel: np.ndarray, order: np.ndarray) -> np.ndarray:
    """
    Orients every skeleton edge from the earlier to the later node of an
    order.

    Args:
        skel: Symmetric boolean adjacency [p, p]
        order: Topological order, order[t] = node at position t [p]

    Returns:
        DAG adjacency, G[i, j] = 1 means i -> j [p, p] int8
    """
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return (skel & (rank[:, None] < rank[None, :])).astype(np.int8)


# =============================================================================
# Mechanisms
# =============================================================================

def gp_mechanism_data(G: np.ndarray, topo: np.ndarray, n: int, rng, lengthscale=1.0, noise=0.5):
    """
    Samples data from additive-noise GP mechanisms (RBF kernel on standardized
    parents); a shift-test class.

    Args:
        G: DAG adjacency, G[i, j] = 1 means i -> j [p, p]
        topo: Topological order of G [p]
        n: Number of observations
        rng: NumPy random generator
        lengthscale: RBF lengthscale
        noise: Standard deviation of the additive noise

    Returns:
        Data [n, p] float32
    """
    X = np.zeros((n, G.shape[0]), dtype=np.float64)
    for j in topo:
        pa = np.where(G[:, j])[0]
        eps = rng.normal(0.0, noise, size=n)
        if len(pa) == 0:
            X[:, j] = rng.normal(0.0, 1.0, size=n)
            continue
        Z = X[:, pa]
        Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-8)
        sq = np.sum(Z ** 2, 1)
        K = np.exp(-0.5 * (sq[:, None] + sq[None, :] - 2 * Z @ Z.T) / lengthscale ** 2)
        L = np.linalg.cholesky(K + 1e-6 * np.eye(n))  # Jitter keeps K positive definite
        X[:, j] = L @ rng.normal(size=n) + eps
    return X.astype(np.float32)


def nig_mechanism_data(G, topo, n, rng, tau2, a0, b0):
    """
    Samples data from exactly the generative model behind
    ``scores.linear_local_score`` with ``NIGPrior(tau2, a0, b0)``.

    Args:
        G: DAG adjacency, G[i, j] = 1 means i -> j [p, p]
        topo: Topological order of G [p]
        n: Number of observations
        rng: NumPy random generator
        tau2, a0, b0: NIG hyperparameters

    Returns:
        Data [n, p] float32
    """
    X = np.zeros((n, G.shape[0]), dtype=np.float64)
    for j in topo:
        pa = np.where(G[:, j])[0]
        s2 = 1.0 / rng.gamma(a0, 1.0 / b0)                       # Noise variance
        w = rng.normal(0.0, np.sqrt(s2 * tau2), size=len(pa))    # Regression weights
        X[:, j] = X[:, pa] @ w + rng.normal(0.0, np.sqrt(s2), size=n)
    return X.astype(np.float32)


# =============================================================================
# Structural Equation Models
# =============================================================================

def simulate_sem(adj: np.ndarray, num_samples: int, sem_type: str = 'linear',
                 noise_scale: float = 1.0, weight_range: Tuple[float, float] = (0.5, 2.0),
                 rng_seed: int = 0,
                 noise_type: str = 'gaussian') -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Simulate observational data from a Structural Equation Model (SEM) on a DAG.

    Generates data by iterating through nodes in topological order, computing
    each node's value from its parents using the specified functional form,
    plus additive noise drawn from the distribution selected by ``noise_type``.

    Args:
        adj: [m, m] DAG adjacency matrix. A[i,j]=1 means j→i (column causes row).
        num_samples: Number of i.i.d. observational samples to generate.
        sem_type: Type of structural equations:
            'linear' - x_i = Σ_j w_ij * x_j + ε_i
                       Edge weights sampled from Uniform([-w_max, -w_min] ∪ [w_min, w_max]).
            'mlp' or 'nonlinear' - x_i = MLP(x_parents(i)) + ε_i
                       Random 1-hidden-layer MLP with ReLU activation and 10
                       hidden units (paper spec).  All MLP weights are drawn
                       from Uniform([-w_max, -w_min] ∪ [w_min, w_max]) -- the
                       same ``weight_range`` used by the linear SEM -- and
                       hidden-layer weights of each node's non-parents are
                       implicitly zero (only ``parents`` index ``W1``).
            'mim' - x_i = tanh(x_parents(i) · w + b) + ε_i
                    Multiplicative interaction model with random weights.
        noise_scale: Reference noise standard deviation s (see ``noise_type``).
        weight_range: (w_min, w_max) tuple for linear SEM edge weight bounds.
                      Weights are sampled with random sign to avoid bias.
        rng_seed: Random seed for reproducibility.
        noise_type: Distribution of the additive noise ε (all zero-mean):
            'gaussian' (default) - ε ~ N(0, s²).
            'hetero_gaussian' - across-node heteroscedastic Gaussian:
                per-node scales σ_i ~ Uniform(0.5, 2.0) * s are drawn once
                per dataset, then ε_i ~ N(0, σ_i²).
            'gumbel' - centered Gumbel with Var = s²:
                ε = Gumbel(0, β) − β·γ_E with β = s·√6/π.
            'exponential' - centered exponential with std = s:
                ε = Exp(scale=s) − s.

    Returns:
        data: [num_samples, m] observation matrix as float32.
        W: [m, m] weighted adjacency matrix (for linear SEM only; None for nonlinear).
    """
    rng = np.random.default_rng(rng_seed)
    m = adj.shape[0]

    # Validate DAG structure using networkx
    # adj.T converts our j→i convention to networkx i→j
    G = nx.DiGraph(adj.T)
    if not nx.is_directed_acyclic_graph(G):
        raise ValueError("Input adjacency matrix does not represent a DAG.")
    topo_order = list(nx.topological_sort(G))

    # Per-node additive-noise sampler shared by every SEM type. For the
    # default 'gaussian' the underlying RNG stream is identical to the
    # historical rng.normal(0, noise_scale, ...) calls, so pre-existing
    # benchmark draws (cases 2/3) are unchanged.
    if noise_type == 'gaussian':
        def _noise(node):
            return rng.normal(0, noise_scale, size=num_samples).astype(np.float32)
    elif noise_type == 'hetero_gaussian':
        node_scales = (rng.uniform(0.5, 2.0, size=m) * noise_scale).astype(np.float32)

        def _noise(node):
            return rng.normal(0, node_scales[node], size=num_samples).astype(np.float32)
    elif noise_type == 'gumbel':
        gumbel_beta = noise_scale * np.sqrt(6.0) / np.pi

        def _noise(node):
            eps = rng.gumbel(0.0, gumbel_beta, size=num_samples)
            return (eps - gumbel_beta * np.euler_gamma).astype(np.float32)
    elif noise_type == 'exponential':
        def _noise(node):
            eps = rng.exponential(noise_scale, size=num_samples)
            return (eps - noise_scale).astype(np.float32)
    else:
        raise ValueError(
            f"Unknown noise_type: '{noise_type}'. Options: 'gaussian', "
            f"'hetero_gaussian', 'gumbel', 'exponential'."
        )

    data = np.zeros((num_samples, m), dtype=np.float32)
    W = None

    if sem_type == 'linear':
        w_min, w_max = weight_range

        # Build weighted adjacency: W[i,j] = weight of edge j→i
        W = np.zeros((m, m), dtype=np.float32)
        edge_rows, edge_cols = np.where(adj != 0)
        n_edges = len(edge_rows)
        if n_edges > 0:
            weights = rng.uniform(w_min, w_max, size=n_edges).astype(np.float32)
            signs = rng.choice(
                np.array([-1.0, 1.0], dtype=np.float32), size=n_edges
            )
            W[edge_rows, edge_cols] = weights * signs

        for node in topo_order:
            parents = np.where(adj[node, :] != 0)[0]
            if len(parents) > 0:
                # x_i = Σ_j W[i,j] * x_j
                data[:, node] = data[:, parents] @ W[node, parents]
            data[:, node] += _noise(node)

    elif sem_type in ('mlp', 'nonlinear'):
        # ----------------------------------------------------------------
        # Paper-spec nonlinear SEM:
        #   * single hidden layer of 10 neurons
        #   * ReLU activation
        #   * weights drawn from U([-w_max, -w_min] U [w_min, w_max]),
        #     i.e. magnitude ~ Uniform(w_min, w_max) with a random sign,
        #     using the same ``weight_range`` that controls the linear SEM
        #     (default (0.3, 0.7) per the paper)
        #   * hidden weights of node k's non-parents are zero -- enforced
        #     here by indexing ``W1`` only over actual parents
        # ----------------------------------------------------------------
        hidden_dim = 10
        w_min, w_max = weight_range

        def _signed_uniform(shape):
            mag = rng.uniform(w_min, w_max, size=shape).astype(np.float32)
            sign = rng.choice(
                np.array([-1.0, 1.0], dtype=np.float32), size=shape
            )
            return mag * sign

        for node in topo_order:
            parents = np.where(adj[node, :] != 0)[0]
            if len(parents) == 0:
                # Root node: sample from noise distribution
                data[:, node] = _noise(node)
            else:
                n_pa = len(parents)
                x_pa = data[:, parents]  # [N, n_pa]

                # Random 1-hidden-layer MLP: ReLU(X @ W1 + b1) @ W2
                W1 = _signed_uniform((n_pa, hidden_dim))
                b1 = _signed_uniform((hidden_dim,))
                W2 = _signed_uniform((hidden_dim,))

                pre = x_pa @ W1 + b1
                hidden = np.maximum(pre, 0.0)  # ReLU
                signal = hidden @ W2
                data[:, node] = signal + _noise(node)

    elif sem_type == 'mim':
        for node in topo_order:
            parents = np.where(adj[node, :] != 0)[0]
            if len(parents) == 0:
                data[:, node] = _noise(node)
            else:
                n_pa = len(parents)
                x_pa = data[:, parents]  # [N, n_pa]

                # Multiplicative interaction: tanh(X @ w + b)
                w = rng.standard_normal(n_pa).astype(np.float32)
                b = rng.standard_normal(1).astype(np.float32)
                signal = np.tanh(x_pa @ w + b)
                data[:, node] = signal + _noise(node)
    else:
        raise ValueError(
            f"Unknown sem_type: '{sem_type}'. "
            f"Options: 'linear', 'mlp'/'nonlinear', 'mim'."
        )

    return data, W


# =============================================================================
# Simulator
# =============================================================================

def simulate(spec: SimSpec, seed: int, m: Optional[int] = None):
    """
    Draws one dataset with its graph and latent order.

    NOTE: the order of the calls on the random generator is frozen.  The
    meta-training corpora and the benchmark's shift data were generated with
    it, so reordering any draw changes every dataset.

    Args:
        spec: Simulator specification
        seed: Seed of the NumPy generator (see ``stable_seed``)
        m: Number of edges; None draws it uniformly from [m_min, m_max]

    Returns:
        X: Data [n, p] float32
        G: DAG adjacency, G[i, j] = 1 means i -> j [p, p] int8
        order: Latent topological order [p] int32
    """
    rng = np.random.default_rng(seed)
    p = spec.p
    if spec.graph == "er_bern":
        # Every forward pair of a uniform order is an edge with probability rho
        order = rng.permutation(p)
        rank = np.empty_like(order)
        rank[order] = np.arange(p)
        G = ((rng.random((p, p)) < spec.rho) & (rank[:, None] < rank[None, :])).astype(np.int8)
    else:
        # RNG call order (m, then order, then skeleton) is frozen: the
        # meta-training corpora were generated with it.
        if m is None:
            m = int(rng.integers(spec.m_min, spec.m_max + 1))
        m = min(m, p * (p - 1) // 2)
        order = rng.permutation(p)
        skel = skeleton_er(p, m, rng) if spec.graph == "er" else skeleton_sf(p, m, rng)
        G = orient(skel, order)
    if spec.mechanism == "nig":
        X = nig_mechanism_data(G, order, spec.n, rng, spec.nig_tau2, spec.nig_a0, spec.nig_b0)
    elif spec.mechanism == "gp":
        X = gp_mechanism_data(G, order, spec.n, rng)
    else:
        # simulate_sem takes A[i, j] = 1 meaning j -> i, hence the transpose
        X, _ = simulate_sem(G.T.astype(np.int32), num_samples=spec.n, sem_type=spec.mechanism,
                            noise_scale=spec.noise_scale, weight_range=spec.weight_range,
                            rng_seed=int(rng.integers(2 ** 31 - 1)), noise_type=spec.noise)
    if spec.standardize:
        X = (X - X.mean(0)) / (X.std(0) + 1e-8)
    return X.astype(np.float32), G, order.astype(np.int32)


# =============================================================================
# Order Utilities
# =============================================================================

def is_compatible(G: np.ndarray, order: np.ndarray) -> bool:
    """
    Checks that every edge of G points forward in the order.

    Args:
        G: Adjacency, G[i, j] = 1 means i -> j [p, p]
        order: Order, order[t] = node at position t [p]

    Returns:
        True if the order is a topological order of G
    """
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    i, j = np.nonzero(G)
    return bool(np.all(rank[i] < rank[j]))


def random_source_order(G: np.ndarray, rng):
    """
    Samples a topological order by removing a uniformly chosen source at
    every step, r(pi | G).

    Args:
        G: DAG adjacency, G[i, j] = 1 means i -> j [p, p]
        rng: NumPy random generator

    Returns:
        order: Sampled topological order [p] int32
        logr: log r(order | G)
    """
    p = G.shape[0]
    remaining = np.ones(p, bool)
    indeg = G.sum(0).astype(int)
    order, logr = [], 0.0
    for _ in range(p):
        sources = np.where(remaining & (indeg == 0))[0]
        v = rng.choice(sources)
        logr -= np.log(len(sources))
        order.append(v)
        remaining[v] = False
        indeg -= G[v].astype(int)
    return np.array(order, np.int32), logr
