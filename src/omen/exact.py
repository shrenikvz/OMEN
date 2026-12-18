'''
Exact module for OMEN: exact posteriors for small d by enumeration, used by
the exact-posterior benchmark.

Target model E (= the simulator for this benchmark):

    pi ~ Unif(S_d),  G_{pi_s pi_t} ~ Bern(rho) for s < t,
    x_j | x_Pa ~ NIG Bayesian linear regression.

Its graph prior is order-modular:

    p(G) = |L(G)| / d! * rho^|G| (1 - rho)^(C(d,2) - |G|),

with L(G) the set of linear extensions (topological orders) of G.

For OMEN the model marginal q(G | X) = sum_{pi in L(G)} q(pi, G | X) is
computed exactly by evaluating q on every (pi, G) pair with G compatible with
pi (d! * 2^C(d,2) pairs).

Author: Shrenik Zinage
'''

import itertools
import math
from functools import lru_cache

import numpy as np
import jax
import jax.numpy as jnp
from scipy.special import logsumexp

from .scores import NIGPrior, linear_local_score


# =============================================================================
# Enumeration of Orders and DAGs
# =============================================================================

@lru_cache(maxsize=4)
def order_graph_pairs(d: int):
    """
    Enumerates all (pi, G) pairs with G compatible with pi.

    For every permutation, every subset of its d(d-1)/2 forward pairs is one
    graph, so there are d! * 2^C(d,2) pairs and each DAG appears once per
    linear extension.

    Args:
        d: Number of nodes

    Returns:
        orders: Orders [M, d] int32
        graphs: Adjacencies, G[i, j] = True means i -> j [M, d, d] bool
        dag_id: Index of the DAG of every pair, in the order of ``all_dags``
            [M]
        counts: Number of linear extensions of every DAG [number of DAGs]
    """
    perms = list(itertools.permutations(range(d)))
    npairs = d * (d - 1) // 2
    orders, graphs = [], []
    for perm in perms:
        # Forward pairs (earlier node, later node) of this order
        pairs = [(perm[s], perm[t]) for t in range(d) for s in range(t)]
        for mask in range(1 << npairs):
            G = np.zeros((d, d), bool)
            for b, (i, j) in enumerate(pairs):
                if mask >> b & 1:
                    G[i, j] = True
            orders.append(perm)
            graphs.append(G)
    orders = np.array(orders, np.int32)
    graphs = np.stack(graphs)
    # Identify equal graphs by their packed bits
    flat = np.packbits(graphs.reshape(len(graphs), -1), axis=1)
    _, dag_id, counts = np.unique(flat, axis=0, return_inverse=True, return_counts=True)
    return orders, graphs, dag_id.reshape(-1), counts


@lru_cache(maxsize=4)
def all_dags(d: int):
    """
    Enumerates all DAGs on d nodes.

    Args:
        d: Number of nodes

    Returns:
        dags: Adjacencies [number of DAGs, d, d] bool
        counts: Number of linear extensions |L(G)| of every DAG
    """
    orders, graphs, dag_id, counts = order_graph_pairs(d)
    # First (order, graph) pair in which every DAG occurs
    first = np.zeros(counts.shape[0], np.int64)
    seen = np.zeros(counts.shape[0], bool)
    for k, g in enumerate(dag_id):
        if not seen[g]:
            first[g] = k
            seen[g] = True
    return graphs[first], counts


def mec_ids(d: int):
    """
    Computes the Markov equivalence class (CPDAG) of every DAG.

    Args:
        d: Number of nodes

    Returns:
        Class index of every DAG of ``all_dags(d)`` [number of DAGs]
    """
    from omen.metrics import dag_to_cpdag

    dags, _ = all_dags(d)
    keys = [dag_to_cpdag(G.astype(int)).astype(np.int8).tobytes() for G in dags]
    uniq = {k: i for i, k in enumerate(dict.fromkeys(keys))}
    return np.array([uniq[k] for k in keys])


def dag_index(d: int):
    """Maps the packed bits of every DAG of ``all_dags(d)`` to its index."""
    dags, _ = all_dags(d)
    return {np.packbits(G.reshape(-1)).tobytes(): i for i, G in enumerate(dags)}


# =============================================================================
# Exact Posteriors
# =============================================================================

def exact_log_posterior(X, rho, prior: NIGPrior = NIGPrior(tau2=1.0, a0=3.0, b0=2.0)):
    """
    Computes the exact posterior log p_E(G | X) of the explicit model E.

    Args:
        X: Raw data [n, d]
        rho: Prior edge probability of the order-modular graph prior
        prior: NIG hyperparameters of the local regressions

    Returns:
        Normalized log-posterior of every DAG of ``all_dags(d)``
    """
    d = X.shape[1]
    dags, n_ext = all_dags(d)
    C = jnp.asarray(X.T @ X, jnp.float32)
    n = float(X.shape[0])

    # Local score table over (child, parent subset).
    table = {}
    for j in range(d):
        others = [i for i in range(d) if i != j]
        for r in range(len(others) + 1):
            for pa in itertools.combinations(others, r):
                mask = np.zeros(d, bool)
                mask[list(pa)] = True
                table[(j, pa)] = float(linear_local_score(C, n, j, jnp.asarray(mask), prior))

    # Unnormalized log-posterior = log prior + sum of local scores
    npairs = d * (d - 1) // 2
    log_post = np.empty(len(dags))
    for g, G in enumerate(dags):
        num_edges = int(G.sum())
        total = (math.log(n_ext[g]) - math.lgamma(d + 1) + num_edges * math.log(rho)
                 + (npairs - num_edges) * math.log1p(-rho))
        for j in range(d):
            total += table[(j, tuple(np.where(G[:, j])[0]))]
        log_post[g] = total
    return log_post - logsumexp(log_post)


def omen_log_marginal(model, params, X, batch=4096):
    """
    Computes the exact model marginal log q(G | X) of an OMEN model.

    The joint density q(pi, G | X) is evaluated on every compatible pair and
    summed over the linear extensions of each DAG.  X is used as given (not
    standardized): the models of the exact benchmark are trained on raw data.

    Args:
        model: OMEN module
        params: Model parameters
        X: Data [n, d]
        batch: Number of (pi, G) pairs per forward pass

    Returns:
        log q(G | X) for every DAG of ``all_dags(d)``
    """
    from .data import pad_batch

    d = X.shape[1]
    orders, graphs, dag_id, _ = order_graph_pairs(d)
    x, n_valid, d_valid = pad_batch([X.astype(np.float32)])
    h = model.apply(params, x, n_valid, d_valid, method=type(model).encode)

    @jax.jit
    def log_prob(params, h_batch, order_batch, graph_batch):
        return model.apply(
            params, h_batch, jnp.broadcast_to(d_valid, (order_batch.shape[0],)),
            order_batch, graph_batch, method=type(model).log_prob_given_h)

    chunks = []
    for start in range(0, len(orders), batch):
        order_batch = orders[start:start + batch]
        graph_batch = graphs[start:start + batch]
        h_batch = jnp.broadcast_to(h, (order_batch.shape[0],) + h.shape[1:])
        chunks.append(np.asarray(log_prob(params, h_batch, order_batch, graph_batch),
                                 np.float64))
    logq_pairs = np.concatenate(chunks)

    # Sum q over the linear extensions of each DAG, in log space
    num_dags = dag_id.max() + 1
    logq = np.full(num_dags, -np.inf)
    np.logaddexp.at(logq, dag_id, logq_pairs)
    return logq


# =============================================================================
# Comparison of Distributions over DAGs
# =============================================================================

def empirical_dag_probs(samples, d):
    """
    Computes the empirical distribution of graph samples over all DAGs.

    Args:
        samples: Sampled adjacencies [S, d, d]
        d: Number of nodes

    Returns:
        Relative frequency of every DAG of ``all_dags(d)``
    """
    idx = dag_index(d)
    probs = np.zeros(len(idx))
    for G in samples:
        probs[idx[np.packbits(np.asarray(G, bool).reshape(-1)).tobytes()]] += 1
    return probs / max(1, len(samples))


def compare(p, q, d):
    """
    Computes divergences between the exact posterior p and an approximation q
    over all DAGs.

    Args:
        p: Exact posterior over the DAGs of ``all_dags(d)``
        q: Approximate posterior over the same DAGs
        d: Number of nodes

    Returns:
        Dict with ``tv_dag`` (total variation over DAGs), ``tv_mec`` (total
        variation over Markov equivalence classes), ``edge_mae`` (mean
        absolute error of the edge marginals) and ``kl_p_q`` (KL(p || q))
    """
    dags, _ = all_dags(d)
    mec = mec_ids(d)
    # Class probabilities
    p_mec = np.bincount(mec, weights=p)
    q_mec = np.bincount(mec, weights=q)
    # Edge marginals [d, d]
    p_edge = np.tensordot(p, dags.astype(float), 1)
    q_edge = np.tensordot(q, dags.astype(float), 1)
    out = {
        "tv_dag": 0.5 * float(np.abs(p - q).sum()),
        "tv_mec": 0.5 * float(np.abs(p_mec - q_mec).sum()),
        "edge_mae": float(np.abs(p_edge - q_edge)[~np.eye(d, dtype=bool)].mean()),
    }
    with np.errstate(divide="ignore", invalid="ignore"):
        # The floor on q keeps the KL finite when a sample estimate misses a DAG
        kl = np.where(p > 0, p * (np.log(p) - np.log(np.maximum(q, 1e-300))), 0.0).sum()
    out["kl_p_q"] = float(kl)
    return out
