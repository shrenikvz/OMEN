'''
Ablations module for OMEN: the marginal training objective, an ablation of
exact joint training on simulator orders.

``marginal_loss`` replaces the joint NLL by the per-edge mixture objective of
BCNP's released code (causaltransformernp.py: calculate_loss):

    L = -(1/D^2) sum_ij log (1/S) sum_s Bern(G_ij ; p^s_ij),   pi_s ~ q(pi | X),

with p^s_ij the probability that i -> j under order pi_s (the parent-set
mixture marginalized per edge).  Without a simulator order the order head has
no direct target, so it is trained with the score-function estimator and a
leave-one-out baseline on the per-sample edge log-likelihood
r_s = sum_ij log Bern(G_ij ; p^s_ij).  BCNP itself uses a straight-through
Gumbel-Sinkhorn estimator instead; OMEN's autoregressive head has no
straight-through counterpart, which is the reason for this estimator.

The architectural ablations (Plackett-Luce order head, prefix-independent
symmetric edges, one mixture component) are switches of ``OMENConfig`` and
need no code here.

Author: Shrenik Zinage
'''

import jax
import jax.numpy as jnp
import jax.random as jrand

from .model import (
    OMEN,
    NEG_INF,
    masked_order_logprobs,
    parent_logits,
    _lengths_mask,
)


# =============================================================================
# Order Sampling and Per-Edge Probabilities
# =============================================================================

def _sample_orders(model, params, h, d_valid, key, S):
    """
    Samples orders from the order head only, for one dataset.

    Args:
        model: OMEN module
        params: Model parameters
        h: Node summaries of one dataset [1, D, H]
        d_valid: Number of valid nodes (scalar)
        key: JAX PRNG key
        S: Number of orders

    Returns:
        Orders [S, D], with gradients stopped
    """
    D = h.shape[1]
    h_samples = jnp.broadcast_to(h, (S,) + h.shape[1:])
    d_valid_samples = jnp.broadcast_to(d_valid, (S,))
    valid = _lengths_mask(d_valid_samples, D)

    def body(carry, t):
        placed, logq, key = carry
        key, k_order = jrand.split(key)
        order_logits, _, _, _, _ = model.apply(
            params, h_samples, placed, d_valid_samples, method=OMEN.step)
        logp_order, allowed = masked_order_logprobs(order_logits, placed, valid)
        # Gumbel-max draw of the next node
        gumbel = jrand.gumbel(k_order, logp_order.shape)
        node = jnp.argmax(jnp.where(allowed, logp_order + gumbel, NEG_INF), axis=1)
        active = t < d_valid_samples
        logq = logq + jnp.where(
            active, jnp.take_along_axis(logp_order, node[:, None], 1)[:, 0], 0.0)
        placed = placed | (jax.nn.one_hot(node, D, dtype=bool) & active[:, None])
        # Padded positions get the remaining padded nodes in index order.
        node = jnp.where(active, node, t)
        return (placed, logq, key), node

    init = (jnp.zeros((S, D), bool), jnp.zeros((S,)), key)
    (_, _, _), orders = jax.lax.scan(body, init, jnp.arange(D))
    orders = orders.T
    return jax.lax.stop_gradient(orders)


def _edge_probs_and_logq(model, params, h, d_valid, orders):
    """
    Runs a teacher-forced pass along given orders.

    Args:
        model: OMEN module
        params: Model parameters
        h: Node summaries of one dataset [1, D, H]
        d_valid: Number of valid nodes (scalar)
        orders: Orders to follow [S, D]

    Returns:
        P: Edge probabilities under each order, P[s, i, j] = P(i -> j | pi_s)
            [S, D, D]
        logq: Log-probability of each order under the order head [S]
    """
    S, D = orders.shape
    H = h.shape[-1]

    # Prefix set of every (order, step), flattened to one batch axis of S * D
    rank = jnp.argsort(orders, axis=1)
    t_idx = jnp.arange(D)
    placed = rank[:, None, :] < t_idx[None, :, None]                     # [S, T, D]
    h_steps = jnp.broadcast_to(h, (S * D, D, H))
    d_valid_steps = jnp.full((S * D,), d_valid)
    placed_steps = placed.reshape(S * D, D)
    valid = _lengths_mask(d_valid_steps, D)
    order_logits, qk, kk, mix, bias = model.apply(
        params, h_steps, placed_steps, d_valid_steps, method=OMEN.step)

    # Order log-probability of the node placed at every step
    logp_order, _ = masked_order_logprobs(order_logits, placed_steps, valid)
    child = orders.reshape(S * D)
    logq_steps = jnp.take_along_axis(logp_order, child[:, None], 1)[:, 0]

    # Per-edge probability: the parent-set mixture marginalized per edge
    logits = parent_logits(qk, kk, bias, child)                          # [S*D, D, K]
    weights = jax.nn.softmax(jnp.take_along_axis(mix, child[:, None, None], 1)[:, 0], -1)
    p_edge = jnp.einsum("mik,mk->mi", jax.nn.sigmoid(logits), weights)   # P(i is a parent)
    p_edge = jnp.where(placed_steps & valid, p_edge, 0.0)

    step_valid = jnp.broadcast_to((t_idx < d_valid)[None, :], (S, D)).reshape(S * D)
    logq = jnp.where(step_valid, logq_steps, 0.0).reshape(S, D).sum(1)
    # Scatter column `child` of each step into an [S, D, D] matrix (rows = parents).
    P = jnp.zeros((S, D, D))
    P = P.at[jnp.repeat(jnp.arange(S), D), :, child].set(p_edge)
    return P, logq


# =============================================================================
# Marginal Loss
# =============================================================================

def marginal_loss(params, model, batch, key, S=8):
    """
    Computes the marginal (per-edge mixture) training objective.

    Args:
        params: Model parameters
        model: OMEN module
        batch: Dict with ``x`` [B, N, D], ``n_valid`` [B], ``d_valid`` [B]
            and ``graph`` [B, D, D]
        key: JAX PRNG key
        S: Number of sampled orders per dataset

    Returns:
        total: Mean over the batch of edge loss + order surrogate (the
            quantity to differentiate)
        edge: Mean over the batch of the edge loss alone
    """
    h = model.apply(params, batch["x"], batch["n_valid"], batch["d_valid"], method=OMEN.encode)
    B, D, _ = h.shape
    keys = jrand.split(key, B)

    def one(h_one, d_valid, key_one, G):
        """Loss terms of one dataset."""
        orders = _sample_orders(model, params, h_one[None], d_valid, key_one, S)
        P, logq = _edge_probs_and_logq(model, params, h_one[None], d_valid, orders)
        P = jnp.clip(P, 1e-6, 1 - 1e-6)  # Keep both logs finite
        y = G.astype(jnp.float32)[None]
        ll = y * jnp.log(P) + (1 - y) * jnp.log1p(-P)                     # [S, D, D]
        # Off-diagonal pairs of valid nodes
        pair_mask = (_lengths_mask(d_valid[None], D)[0][:, None]
                     & _lengths_mask(d_valid[None], D)[0][None, :]
                     & ~jnp.eye(D, dtype=bool))
        # Edge loss: per-edge mixture over the S orders
        log_mix = jax.nn.logsumexp(ll, axis=0) - jnp.log(S)
        edge_loss = -jnp.sum(jnp.where(pair_mask, log_mix, 0.0)) / (d_valid * d_valid)
        # Order head: score-function estimator with a leave-one-out baseline
        reward = jnp.sum(jnp.where(pair_mask[None], ll, 0.0), axis=(1, 2))  # per order
        reward = jax.lax.stop_gradient(reward)
        baseline = (jnp.sum(reward) - reward) / (S - 1)
        order_surrogate = -jnp.mean((reward - baseline) * logq) / (d_valid * d_valid)
        return edge_loss + order_surrogate, edge_loss

    total, edge = jax.vmap(one)(h, batch["d_valid"], keys, batch["graph"])
    return jnp.mean(total), jnp.mean(edge)
