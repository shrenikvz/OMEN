'''
Network module for OMEN: an equivariant set encoder and a node-placement
decoder.

The posterior is

    q(pi, G | X) = prod_t q(pi_t | U_t, X) q(Pa_G(pi_t) | U_t, pi_t, X)
                   * 1[G compatible with pi],

where U_t = {pi_1, ..., pi_{t-1}}.  Both factors depend on the prefix only
through the set U_t, which is the structure of order-modular posteriors.

Shapes: B batch, N samples (padded at the end), D nodes (padded at the end),
H width, K parent-set mixture components.  Adjacency convention: G[i, j] = 1
means i -> j.

Author: Shrenik Zinage
'''

from dataclasses import dataclass
from typing import Optional

import jax
import jax.numpy as jnp
import jax.random as jrand
from flax import linen as nn

# =============================================================================
# Constants and Configuration
# =============================================================================
# Logit assigned to forbidden choices.  A large finite value is used instead of
# -inf so that a fully masked row (padded decoding steps) gives finite numbers.
NEG_INF = -1e9

# Query chunk length of the memory-bounded "chunked" attention path.
ATTN_CHUNK = 128


@dataclass(frozen=True)
class OMENConfig:
    """
    Architecture of the OMEN network.

    The field names are the schema of the ``"omen"`` entry of a checkpoint's
    ``config.json`` and of the ``--config`` overrides of ``omen.train``, so
    they must not be renamed.
    """
    width: int = 512           # Attention width H (matches BCNP App. B.3)
    num_heads: int = 8         # Attention heads
    ff_width: int = 1024       # Hidden width of the feed-forward sublayers
    enc_layers: int = 4        # Alternating sample / node attention layers
    dec_layers: int = 4        # Node-attention layers in the decoder
    mix_components: int = 4    # K in the parent-set mixture
    key_width: int = 64        # Per-component key width h of the edge logits
    dtype: str = "bfloat16"    # Activation dtype of the trunk: bfloat16 | float32
    remat: bool = True         # Rematerialize encoder blocks (changes parameter names)
    attn_impl: Optional[str] = None   # None lets JAX choose; "cudnn" for flash attention
    # Ablation switches (single-component changes; see omen.ablations and
    # OMEN.step):
    order_conditional: bool = True    # False: order logits ignore the prefix (Plackett-Luce)
    parent_conditional: bool = True   # False: symmetric, prefix-independent pair logits

    @property
    def jdtype(self):
        """JAX dtype of the trunk activations."""
        return jnp.bfloat16 if self.dtype == "bfloat16" else jnp.float32


def _lengths_mask(lengths, size):
    """
    Boolean mask of the first ``lengths`` positions along a padded axis.

    Args:
        lengths: Number of valid positions per row [M]
        size: Padded length of the axis

    Returns:
        Mask [M, size], True at valid positions
    """
    return jnp.arange(size)[None, :] < lengths[:, None]


# =============================================================================
# Attention Building Blocks
# =============================================================================
# NOTE: the class names ``MHA`` and ``Block``, the explicit layer names
# ("q", "k", "v", "o") and the order in which layers are created inside each
# ``@nn.compact`` method define the parameter keys of the released checkpoints
# (``Block_0``, ``CheckpointBlock_0``, ``MHA_0``, ``Dense_0``, ...).  Renaming
# a class or reordering layer creation breaks checkpoint loading, or worse,
# loads same-shaped layers into the wrong place without an error.

class MHA(nn.Module):
    """Multi-head attention with length masking of the key/value sequence."""
    width: int                        # Model width H
    num_heads: int                    # Number of attention heads
    dtype: jnp.dtype                  # Activation dtype
    attn_impl: Optional[str] = None   # None | "xla" | "cudnn" | "chunked"

    @nn.compact
    def __call__(self, xq, xkv, kv_lengths):
        """
        Attends from the query sequence to the valid part of the key/value
        sequence.

        Args:
            xq: Query sequence [M, T, H]
            xkv: Key/value sequence [M, S, H]
            kv_lengths: Number of valid key/value positions [M]

        Returns:
            Attention output [M, T, H]
        """
        head_dim = self.width // self.num_heads

        def dense(name):
            return nn.DenseGeneral((self.num_heads, head_dim), dtype=self.dtype, name=name)

        q = dense("q")(xq)
        k = dense("k")(xkv)
        v = dense("v")(xkv)
        kv_lengths = kv_lengths.astype(jnp.int32)
        T = xq.shape[1]
        if self.attn_impl == "chunked" and T > ATTN_CHUNK:
            # Memory-bounded fallback: attend in query chunks of 128, so the
            # score tensor is [M, heads, 128, S] instead of [M, heads, T, S].
            pad = (-T) % ATTN_CHUNK
            q_padded = jnp.pad(q, ((0, 0), (0, pad), (0, 0), (0, 0)))
            q_chunks = q_padded.reshape(
                q_padded.shape[0], -1, ATTN_CHUNK, *q_padded.shape[2:]
            ).swapaxes(0, 1)

            def attend_chunk(q_chunk):
                return jax.nn.dot_product_attention(
                    q_chunk, k, v, key_value_seq_lengths=kv_lengths, implementation="xla")

            out = jax.lax.map(jax.checkpoint(attend_chunk), q_chunks)
            out = out.swapaxes(0, 1).reshape(q_padded.shape)[:, :T]
        else:
            q_lengths = jnp.full((xq.shape[0],), T, dtype=jnp.int32)
            out = jax.nn.dot_product_attention(
                q, k, v,
                query_seq_lengths=q_lengths,
                key_value_seq_lengths=kv_lengths,
                implementation=None if self.attn_impl in (None, "chunked") else self.attn_impl,
            )
        # Merge the heads back into the model width
        return nn.DenseGeneral(self.width, axis=(-2, -1), dtype=self.dtype, name="o")(out)


class Block(nn.Module):
    """Pre-norm transformer block with self-attention over axis 1."""
    width: int                        # Model width H
    num_heads: int                    # Number of attention heads
    ff_width: int                     # Hidden width of the feed-forward sublayer
    dtype: jnp.dtype                  # Activation dtype
    attn_impl: Optional[str] = None   # Attention implementation passed to MHA

    @nn.compact
    def __call__(self, x, lengths):
        """
        Applies self-attention and a feed-forward sublayer, each with a
        residual connection.

        Args:
            x: Token sequence [M, T, H]
            lengths: Number of valid tokens per sequence [M]

        Returns:
            Updated tokens [M, T, H]
        """
        # Self-attention sublayer
        y = nn.LayerNorm(dtype=self.dtype)(x)
        x = x + MHA(self.width, self.num_heads, self.dtype, self.attn_impl)(y, y, lengths)
        # Feed-forward sublayer
        y = nn.LayerNorm(dtype=self.dtype)(x)
        y = nn.Dense(self.ff_width, dtype=self.dtype)(y)
        y = nn.Dense(self.width, dtype=self.dtype)(nn.gelu(y))
        return x + y


# =============================================================================
# Dataset Encoder
# =============================================================================

class Encoder(nn.Module):
    """
    Sample-invariant, node-equivariant dataset encoder (BCNP/AVICI design).

    Each scalar entry X[n, d] becomes a token.  Layers alternate between
    attention over the samples of one node and attention over the nodes of
    one sample, so permuting rows leaves the output unchanged and permuting
    columns permutes it.  One query token per node (all zeros, placed before
    the samples) is pooled by cross-attention into one summary vector per
    node.
    """
    cfg: OMENConfig

    @nn.compact
    def __call__(self, x, n_valid, d_valid):
        """
        Encodes a batch of datasets into one vector per node.

        Args:
            x: Data, standardized unless the model was trained on raw data
                [B, N, D]
            n_valid: Number of valid rows per dataset [B]
            d_valid: Number of valid nodes per dataset [B]

        Returns:
            Node summaries [B, D, H]
        """
        cfg = self.cfg
        dtype = cfg.jdtype
        B, N, D = x.shape

        # Step 1: Embed every scalar entry and zero out the padded rows
        e = nn.Dense(cfg.width, dtype=dtype)(x[..., None].astype(dtype))
        e = nn.Dense(cfg.width, dtype=dtype)(nn.gelu(e))            # [B, N, D, H]
        e = jnp.where(_lengths_mask(n_valid, N)[:, :, None, None], e, 0.0)

        # Step 2: Prepend one query token per node
        query = jnp.zeros((B, 1, D, cfg.width), dtype)
        z = jnp.concatenate([query, e], axis=1)                     # [B, N+1, D, H]

        # Step 3: Alternate attention over samples and attention over nodes
        block_cls = nn.remat(Block) if cfg.remat else Block
        for layer in range(cfg.enc_layers):
            if layer % 2 == 0:
                # Attention over samples, shared across nodes
                tokens = jnp.swapaxes(z, 1, 2).reshape(B * D, N + 1, cfg.width)
                lengths = jnp.repeat(n_valid + 1, D)
                # cuDNN flash attention needs a sequence length that is a
                # multiple of 64 (see data.BUCKETS); otherwise fall back to the
                # chunked XLA path.
                use_requested = cfg.attn_impl != "cudnn" or (N + 1) % 64 == 0
                impl = cfg.attn_impl if use_requested else "chunked"
                tokens = block_cls(cfg.width, cfg.num_heads, cfg.ff_width, dtype, impl)(
                    tokens, lengths)
                z = jnp.swapaxes(tokens.reshape(B, D, N + 1, cfg.width), 1, 2)
            else:
                # Attention over nodes, shared across samples
                tokens = z.reshape(B * (N + 1), D, cfg.width)
                lengths = jnp.repeat(d_valid, N + 1)
                # Node attention is short (D <= 100); the default XLA path is used.
                tokens = block_cls(cfg.width, cfg.num_heads, cfg.ff_width, dtype, None)(
                    tokens, lengths)
                z = tokens.reshape(B, N + 1, D, cfg.width)

        # Step 4: Cross-attention pooling: the query token of each node attends
        # to the valid samples of that node.
        q = jnp.swapaxes(z[:, :1], 1, 2).reshape(B * D, 1, cfg.width)
        kv = jnp.swapaxes(z[:, 1:], 1, 2).reshape(B * D, N, cfg.width)
        q_normed = nn.LayerNorm(dtype=dtype)(q)
        kv_normed = nn.LayerNorm(dtype=dtype)(kv)
        pool_impl = "chunked" if cfg.attn_impl == "chunked" else None
        h = q + MHA(cfg.width, cfg.num_heads, dtype, pool_impl)(
            q_normed, kv_normed, jnp.repeat(n_valid, D))
        y = nn.Dense(cfg.ff_width, dtype=dtype)(nn.LayerNorm(dtype=dtype)(h))
        h = h + nn.Dense(cfg.width, dtype=dtype)(nn.gelu(y))
        return h.reshape(B, D, cfg.width)


# =============================================================================
# Node-Placement Decoder
# =============================================================================

class PlacementDecoder(nn.Module):
    """
    Set-conditioned node representations Z(U) and the two output heads.

    The decoder sees the node summaries and, for each node, one bit that says
    whether the node is already placed.  It therefore depends on the prefix of
    the order only through the set U of placed nodes.  The order head scores
    which node to place next; the parent head gives, for K mixture components,
    query and key vectors whose scaled dot product is the logit of an edge.
    """
    cfg: OMENConfig

    @nn.compact
    def __call__(self, h, placed, d_valid):
        """
        Computes the order logits and the parent-head projections for one
        decoding state.

        Args:
            h: Node summaries from the encoder [M, D, H]
            placed: True for nodes already placed [M, D]
            d_valid: Number of valid nodes [M]

        Returns:
            order_logits: Unnormalized log-probability of placing each node
                next [M, D]
            qk: Parent-side (query) projections [M, D, K, h]
            kk: Child-side (key) projections [M, D, K, h]
            mix: Mixture logits of the parent-set mixture, indexed by the
                child [M, D, K]
            bias: Per-component edge bias [K]
        """
        cfg = self.cfg
        dtype = cfg.jdtype
        # Mark the placed nodes with a learned embedding
        flag = nn.Embed(2, cfg.width, dtype=dtype)(placed.astype(jnp.int32))
        z = h.astype(dtype) + flag
        for _ in range(cfg.dec_layers):
            z = Block(cfg.width, cfg.num_heads, cfg.ff_width, dtype, None)(z, d_valid)
        z = nn.LayerNorm(dtype=dtype)(z)
        # Order head.  The heads are float32 even when the trunk is bfloat16,
        # so that log-probabilities are computed at full single precision.
        o = nn.Dense(cfg.width, dtype=dtype)(z)
        order_logits = nn.Dense(1, dtype=jnp.float32)(nn.gelu(o))[..., 0]  # [M, D]
        # Parent head
        key_shape = (cfg.mix_components, cfg.key_width)
        qk = nn.DenseGeneral(key_shape, dtype=jnp.float32, name="pq")(z)   # [M, D, K, h]
        kk = nn.DenseGeneral(key_shape, dtype=jnp.float32, name="pk")(z)   # [M, D, K, h]
        mix = nn.Dense(cfg.mix_components, dtype=jnp.float32, name="mix")(z)  # [M, D, K]
        # Negative initial bias: edges start out improbable (sparse graphs)
        bias = self.param("edge_bias", nn.initializers.constant(-2.0), (cfg.mix_components,))
        return order_logits, qk, kk, mix, bias


# =============================================================================
# Density Helpers
# =============================================================================

def parent_logits(qk, kk, bias, child):
    """
    Computes the edge logits l[i, k] for every candidate parent i of ``child``.

    Args:
        qk: Query projections of all nodes [M, D, K, h]
        kk: Key projections of all nodes [M, D, K, h]
        bias: Per-component edge bias [K]
        child: Index of the node being placed [M]

    Returns:
        Edge logits [M, D, K], one column per mixture component
    """
    # Select the key of the node being placed
    child_key = jnp.take_along_axis(kk, child[:, None, None, None], axis=1)[:, 0]  # [M, K, h]
    # Scaled dot product between every candidate parent and the child
    scale = 1.0 / jnp.sqrt(qk.shape[-1])
    return jnp.einsum("mikh,mkh->mik", qk, child_key) * scale + bias


def parent_set_logprob(logits, mix_logits_child, parents, cand_mask):
    """
    Computes log q(Pa | U, child) under the K-component product-Bernoulli
    mixture.

    Within a component the candidate parents are independent Bernoulli
    variables; the mixture over components makes them dependent.

    Args:
        logits: Edge logits [M, D, K]
        mix_logits_child: Mixture logits of the child [M, K]
        parents: Parent indicator of the child, values in {0, 1} [M, D]
        cand_mask: True for candidate parents (placed and valid) [M, D]

    Returns:
        Log-probability of the parent set [M]
    """
    y = parents[..., None].astype(jnp.float32)
    # Bernoulli log-likelihood of every candidate under every component
    ll = y * jax.nn.log_sigmoid(logits) + (1.0 - y) * jax.nn.log_sigmoid(-logits)
    ll = jnp.where(cand_mask[..., None], ll, 0.0).sum(axis=1)                  # [M, K]
    return jax.nn.logsumexp(jax.nn.log_softmax(mix_logits_child, axis=-1) + ll, axis=-1)


def masked_order_logprobs(order_logits, placed, valid):
    """
    Normalizes the order logits over the nodes that can still be placed.

    Args:
        order_logits: Order-head logits [M, D]
        placed: True for nodes already placed [M, D]
        valid: True for non-padded nodes [M, D]

    Returns:
        logp_order: Log-probability of placing each node next [M, D]
        allowed: True for nodes that are valid and not yet placed [M, D]
    """
    allowed = (~placed) & valid
    masked_logits = jnp.where(allowed, order_logits, NEG_INF)
    return jax.nn.log_softmax(masked_logits, axis=-1), allowed


# =============================================================================
# OMEN Model
# =============================================================================

class OMEN(nn.Module):
    """
    The OMEN posterior network q(pi, G | X).

    The attribute names ``encoder`` and ``decoder`` are the top-level keys of
    the parameter tree of the released checkpoints.
    """
    cfg: OMENConfig

    def setup(self):
        self.encoder = Encoder(self.cfg)
        self.decoder = PlacementDecoder(self.cfg)

    def encode(self, x, n_valid, d_valid):
        """Encodes datasets x [B, N, D] into node summaries [B, D, H]."""
        return self.encoder(x, n_valid, d_valid)

    def step(self, h, placed, d_valid):
        """
        Evaluates both heads for one decoding state, applying the ablation
        switches of the configuration.

        Args:
            h: Node summaries [M, D, H]
            placed: True for nodes already placed [M, D]
            d_valid: Number of valid nodes [M]

        Returns:
            The tuple (order_logits, qk, kk, mix, bias) of PlacementDecoder
        """
        cfg = self.cfg
        if cfg.order_conditional and cfg.parent_conditional:
            return self.decoder(h, placed, d_valid)
        # Ablations: ``cond`` is the full, prefix-conditional decoder state;
        # ``static`` is the decoder evaluated with no node marked as placed.
        cond = self.decoder(h, placed, d_valid)
        static = self.decoder(h, jnp.zeros_like(placed), d_valid)
        order_logits = cond[0] if cfg.order_conditional else static[0]
        if cfg.parent_conditional:
            qk, kk, mix = cond[1], cond[2], cond[3]
        else:
            # l_ij = (q_i.k_j + k_i.q_j)/2: symmetric and independent of the prefix.
            qk = jnp.concatenate([static[1], static[2]], axis=-1)
            kk = 0.5 * jnp.concatenate([static[2], static[1]], axis=-1)
            mix = static[3]
        return order_logits, qk, kk, mix, cond[4]

    def __call__(self, x, n_valid, d_valid, order, graph):
        """
        Teacher-forced log q(pi, G | X).

        Args:
            x: Data [B, N, D]
            n_valid: Number of valid rows [B]
            d_valid: Number of valid nodes [B]
            order: Topological order, valid nodes first [B, D]
            graph: Adjacency, graph[b, i, j] = 1 means i -> j [B, D, D]

        Returns:
            Log-density of (order, graph) for every dataset [B]
        """
        h = self.encode(x, n_valid, d_valid)
        return self.log_prob_given_h(h, d_valid, order, graph)

    def log_prob_given_h(self, h, d_valid, order, graph):
        """
        Computes log q(pi, G | X) from precomputed node summaries.

        All D decoding steps are evaluated in parallel: step t of dataset b
        becomes one row of a [B * D]-sized batch, with the nodes placed before
        step t marked as the prefix.

        Args:
            h: Node summaries [B, D, H]
            d_valid: Number of valid nodes [B]
            order: Topological order, valid nodes first [B, D]
            graph: Adjacency, graph[b, i, j] = 1 means i -> j [B, D, D]

        Returns:
            Log-density of (order, graph) for every dataset [B]
        """
        B, D, H = h.shape
        valid = _lengths_mask(d_valid, D)                              # [B, D]

        # Step 1: Build the prefix set of every decoding step
        rank = jnp.argsort(order, axis=1)                              # position of each node
        t_idx = jnp.arange(D)
        placed = rank[:, None, :] < t_idx[None, :, None]               # [B, T, D]

        # Step 2: Flatten (dataset, step) into one batch axis of size B * D
        h_steps = jnp.broadcast_to(h[:, None], (B, D, D, H)).reshape(B * D, D, H)
        placed_steps = placed.reshape(B * D, D)
        d_valid_steps = jnp.repeat(d_valid, D)
        valid_steps = jnp.repeat(valid, D, axis=0)
        order_logits, qk, kk, mix, bias = self.step(h_steps, placed_steps, d_valid_steps)

        # Step 3: Order factor log q(pi_t | U_t, X)
        logp_order, _ = masked_order_logprobs(order_logits, placed_steps, valid_steps)
        child = order.reshape(B * D)
        logp_order_child = jnp.take_along_axis(logp_order, child[:, None], axis=1)[:, 0]

        # Step 4: Parent factor log q(Pa(pi_t) | U_t, pi_t, X)
        logits = parent_logits(qk, kk, bias, child)
        mix_child = jnp.take_along_axis(mix, child[:, None, None], axis=1)[:, 0]
        # Column ``child`` of the adjacency holds the parents of the child
        parents = jnp.take_along_axis(
            jnp.repeat(graph, D, axis=0), child[:, None, None], axis=2)[..., 0]
        logp_parents = parent_set_logprob(logits, mix_child, parents, placed_steps & valid_steps)

        # Step 5: Sum the valid steps of every dataset
        step_valid = (t_idx[None, :] < d_valid[:, None]).reshape(B * D)
        total = jnp.where(step_valid, logp_order_child + logp_parents, 0.0)
        return total.reshape(B, D).sum(axis=1)                         # [B]


# =============================================================================
# Ancestral Sampling
# =============================================================================

def sample_from_h(model, params, h, d_valid, key, num_samples):
    """
    Draws ancestral samples (pi, G) and their log-density for one dataset.

    At each of the D steps every sample places one more node (Gumbel-max over
    the order head), picks a mixture component, and draws the parents of the
    new node among the nodes placed so far.  Every graph is therefore acyclic
    by construction.

    NOTE: the PRNG key is split into exactly four sub-keys per step, in the
    order (carry, order, component, parents).  This pattern determines every
    sampled graph for a given seed and must not change.

    Args:
        model: OMEN module
        params: Model parameters
        h: Node summaries of ONE dataset [1, D, H]
        d_valid: Number of valid nodes (scalar)
        key: JAX PRNG key
        num_samples: Number of samples S

    Returns:
        order: Sampled orders, -1 at padded steps [S, D]
        graph: Sampled adjacencies, graph[s, i, j] = True means i -> j
            [S, D, D]
        logq: log q(pi, G | X) of every sample [S]
    """
    D = h.shape[1]
    h_samples = jnp.broadcast_to(h, (num_samples,) + h.shape[1:])
    d_valid_samples = jnp.broadcast_to(d_valid, (num_samples,))
    valid = _lengths_mask(d_valid_samples, D)

    def body(carry, t):
        placed, graph, logq, key = carry
        key, k_order, k_comp, k_parent = jrand.split(key, 4)
        order_logits, qk, kk, mix, bias = model.apply(
            params, h_samples, placed, d_valid_samples, method=OMEN.step)

        # Place the next node: Gumbel-max draw from the masked order head
        logp_order, allowed = masked_order_logprobs(order_logits, placed, valid)
        gumbel = jrand.gumbel(k_order, logp_order.shape)
        node = jnp.argmax(jnp.where(allowed, logp_order + gumbel, NEG_INF), axis=1)
        active = t < d_valid_samples
        logp_order_node = jnp.take_along_axis(logp_order, node[:, None], axis=1)[:, 0]

        # Draw the parents: pick a mixture component, then independent
        # Bernoulli edges from the nodes placed so far
        logits = parent_logits(qk, kk, bias, node)
        mix_node = jnp.take_along_axis(mix, node[:, None, None], axis=1)[:, 0]
        comp = jrand.categorical(k_comp, mix_node, axis=-1)
        comp_logits = jnp.take_along_axis(logits, comp[:, None, None], axis=2)[..., 0]
        cand = placed & valid
        parents = (
            (jrand.uniform(k_parent, comp_logits.shape) < jax.nn.sigmoid(comp_logits))
            & cand & active[:, None]
        )
        # The density marginalizes over the component, so it is exact
        logp_parents = parent_set_logprob(logits, mix_node, parents, cand)

        # Write the new column of the adjacency and extend the prefix
        onehot_node = jax.nn.one_hot(node, D, dtype=bool) & active[:, None]
        graph = graph | (parents[:, :, None] & onehot_node[:, None, :])
        placed = placed | onehot_node
        logq = logq + jnp.where(active, logp_order_node + logp_parents, 0.0)
        return (placed, graph, logq, key), jnp.where(active, node, -1)

    init = (
        jnp.zeros((num_samples, D), bool),
        jnp.zeros((num_samples, D, D), bool),
        jnp.zeros((num_samples,), jnp.float32),
        key,
    )
    (placed, graph, logq, _), order = jax.lax.scan(body, init, jnp.arange(D))
    return order.T, graph, logq
