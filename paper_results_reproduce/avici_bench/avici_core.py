"""
AVICI on the shared benchmark: model, padding mask and sampler
==============================================================

AVICI (Lorch et al., NeurIPS 2022) is run from the authors' code,
github.com/larslorch/avici at commit 40fb30d, vendored unchanged in
``other_algorithms/codes_jax/avici/avici``.  This module imports the upstream
modules it needs (``avici.model``, ``avici.backbone``) and adds the two
changes that the shared corpus and the benchmark sample sizes require.  Both
leave the function computed by the network unchanged:

1. Padded rows.  The shared batch loader (``omen.data.BatchStream``) pads the
   rows of a batch to a bucket size and reports the number of valid rows
   ``n_valid``.  Upstream AVICI has no padding.  Here the attention over the
   observation axis ignores padded keys and the max-pool ignores padded rows,
   so a padded dataset gives exactly the output of the unpadded one (padded
   rows never reach a valid row: attention over the variable axis acts row by
   row, and layer norm and the feed-forward layers act token by token).

2. Memory.  ``hk.MultiHeadAttention`` builds the full [T, T] attention matrix.
   At N = 10,000 rows and 25 variables that is 80 GB.  ``ChunkedMHA``
   computes the same attention for blocks of queries in turn (each query's
   softmax is over all keys, as before) under ``jax.checkpoint``.  It keeps
   the upstream parameter names, so a checkpoint loads in upstream
   ``avici.load_pretrained`` and vice versa.

Everything else is upstream: architecture and initialization
(``avici.model.BaseModel``), loss and acyclicity penalty
(``avici.model.InferenceModel.loss``), and the update rule (``avici.backbone``).
``tests/test_avici_core.py`` checks the two changes against the upstream
forward pass.

The upstream package's ``__init__`` imports its data buffer, which needs
``pyarrow.plasma`` and TensorFlow.  We do not use the buffer, so the package
is registered without running its ``__init__``.

Author: Shrenik Zinage
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[2]
AVICI_ROOT = REPO / "other_algorithms" / "codes_jax" / "avici"
UPSTREAM_COMMIT = "40fb30d"          # github.com/larslorch/avici, master, 2024


# ---------------------------------------------------------------------------
# Upstream import
# ---------------------------------------------------------------------------
def _register_upstream() -> None:
    """Makes ``import avici.model`` and ``import avici.backbone`` work without ``avici/__init__``."""
    if "avici" in sys.modules and getattr(sys.modules["avici"], "__omen_stub__", False):
        return
    pkg = types.ModuleType("avici")
    pkg.__path__ = [str(AVICI_ROOT / "avici")]
    pkg.__omen_stub__ = True
    sys.modules["avici"] = pkg
    # avici.backbone imports DeepDiff at module level; it is used only to
    # print a warning when a checkpoint directory's kwargs differ, which this
    # pipeline does not use.
    if "deepdiff" not in sys.modules:
        try:
            import deepdiff  # noqa: F401
        except ImportError:
            stub = types.ModuleType("deepdiff")
            stub.DeepDiff = None
            sys.modules["deepdiff"] = stub


_register_upstream()

import jax                      # noqa: E402
import jax.numpy as jnp         # noqa: E402
import haiku as hk              # noqa: E402

from avici.model import BaseModel, InferenceModel, layer_norm  # noqa: E402,F401
from avici import backbone      # noqa: E402,F401


# ---------------------------------------------------------------------------
# Upstream hyperparameters (paper App. B and example-custom/train.py)
# ---------------------------------------------------------------------------
# Architecture: L = 8 layers of 4 residual sublayers, model size 128, key size
# 32, 8 heads, feed-forward width 4 x 128 = 512.  The learned log-temperature
# starts at 2.0 and the logit bias at -3.0 (BaseModel default).
NET_KWARGS = dict(dim=128, out_dim=None, layers=8, key_size=32, num_heads=8,
                  widening_factor=4, cosine_temp_init=2.0)
# Dropout per domain (paper App. B.2): 0.0 for linear SCMs, 0.1 for nonlinear.
DROPOUT = {"linear": 0.0, "nonlinear": 0.1, "nig": 0.0}
# Acyclicity penalty (paper App. B.1 and the training script's defaults)
ACYC_POWER_ITERS = 10


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------
QUERY_CHUNK = 256   # Queries per block of the observation-axis attention.


class ChunkedMHA(hk.MultiHeadAttention):
    """
    ``hk.MultiHeadAttention`` that attends one block of queries at a time.

    Same parameters and the same output as the parent class.  The projections
    are computed once; then each block of ``chunk`` queries attends over all
    keys inside ``jax.lax.map`` under ``jax.checkpoint``, so at most one
    [chunk, T] attention matrix per head is alive in the forward or backward
    pass.
    """

    def __init__(self, *args, chunk: int = QUERY_CHUNK, **kwargs):
        super().__init__(*args, **kwargs)
        self.chunk = int(chunk)

    def __call__(self, query, key, value, mask=None):
        *leading, t_q, _ = query.shape
        q = self._linear_projection(query, self.key_size, "query")      # [..., Tq, H, K]
        k = self._linear_projection(key, self.key_size, "key")          # [..., T, H, K]
        v = self._linear_projection(value, self.value_size, "value")    # [..., T, H, V]
        scale = np.sqrt(self.key_size).astype(key.dtype)

        def attend(q_blk):
            logits = jnp.einsum("...thd,...Thd->...htT", q_blk, k) / scale
            if mask is not None:
                logits = jnp.where(mask, logits, -1e30)
            w = jax.nn.softmax(logits)
            return jnp.einsum("...htT,...Thd->...thd", w, v)

        if t_q <= self.chunk:
            attn = attend(q)
        else:
            n_blk = -(-t_q // self.chunk)
            pad = n_blk * self.chunk - t_q
            qp = jnp.pad(q, [(0, 0)] * len(leading) + [(0, pad), (0, 0), (0, 0)])
            # [..., n_blk, chunk, H, K] -> [n_blk, ..., chunk, H, K]
            qb = jnp.moveaxis(qp.reshape(*leading, n_blk, self.chunk, *q.shape[-2:]),
                              len(leading), 0)
            out = jax.lax.map(jax.checkpoint(attend), qb)               # [n_blk, ..., chunk, H, V]
            out = jnp.moveaxis(out, 0, len(leading))
            attn = out.reshape(*leading, n_blk * self.chunk, *out.shape[-2:])[..., :t_q, :, :]
        attn = attn.reshape(*leading, t_q, -1)
        final = hk.Linear(self.model_size, w_init=self.w_init, with_bias=self.with_bias,
                          b_init=self.b_init)
        return final(attn)


class MaskedBaseModel(BaseModel):
    """
    ``avici.model.BaseModel`` with a row mask and chunked observation attention.

    ``__call__(x, is_training, n_valid=None)``: x is [..., N, d, 2] (value and
    intervention indicator).  Rows at index >= n_valid of each dataset are
    padding.  With ``n_valid=None`` every row is valid and the output equals
    upstream ``BaseModel.__call__`` (up to floating-point summation order).
    Modules are created in the upstream order with the upstream names.
    """

    @hk.transparent
    def _block_masked(self, z, dropout_rate, key_mask, chunk):
        # Same sublayers as BaseModel._block; the attention module is the
        # chunked subclass under the upstream module name.
        q_in = layer_norm(axis=self.ln_axis)(z)
        k_in = layer_norm(axis=self.ln_axis)(z)
        v_in = layer_norm(axis=self.ln_axis)(z)
        z_attn = ChunkedMHA(
            num_heads=self.num_heads,
            key_size=self.key_size,
            w_init_scale=2.0,
            model_size=self.dim,
            chunk=chunk,
            name="multi_head_attention",
        )(q_in, k_in, v_in, mask=key_mask)
        z = z + hk.dropout(hk.next_rng_key(), dropout_rate, z_attn)

        z_in = layer_norm(axis=self.ln_axis)(z)
        z_ffn = hk.Sequential([
            hk.Linear(self.widening_factor * self.dim, w_init=self.w_init),
            jax.nn.relu,
            hk.Linear(self.dim, w_init=self.w_init),
        ])(z_in)
        z = z + hk.dropout(hk.next_rng_key(), dropout_rate, z_ffn)
        return z

    def __call__(self, x, is_training, n_valid=None, chunk=QUERY_CHUNK):
        dropout_rate = self.dropout if is_training else 0.0
        z = hk.Linear(self.dim)(x)                     # [..., N, d, dim]
        n_rows = z.shape[-3]
        lead = z.shape[:-3]
        if n_valid is None:
            row_ok = jnp.ones(lead + (n_rows,), bool)
        else:
            row_ok = jnp.arange(n_rows) < jnp.asarray(n_valid).reshape(lead + (1,))
        # Mask of the attention over the observation axis.  There z is
        # [..., d, N, dim], the logits are [..., d, H, N, N] and padded keys
        # are excluded: mask [..., 1, 1, 1, N].
        obs_mask = row_ok[..., None, None, None, :]

        assert not self.layers % 2, "Number of layers must be even"
        for layer in range(self.layers):
            # Even sublayers attend over the variable axis (all valid), odd
            # ones over the observation axis, as in BaseModel.
            over_obs = layer % 2 == 1
            z = hk.remat(self._block_masked, static_argnums=(1, 3))(
                z, dropout_rate, obs_mask if over_obs else None, chunk) \
                if is_training else self._block_masked(
                    z, dropout_rate, obs_mask if over_obs else None, chunk)
            z = jnp.swapaxes(z, -3, -2)

        z = layer_norm(axis=self.ln_axis)(z)
        # Max-pool over valid rows only: [..., N, d, dim] -> [..., d, dim]
        z = jnp.where(row_ok[..., :, None, None], z, -jnp.inf)
        z = jnp.max(z, axis=-3)

        # Edge logits, unchanged from BaseModel.__call__
        u = hk.Sequential([layer_norm(axis=self.ln_axis),
                           hk.Linear(self.out_dim, w_init=self.w_init)])(z)
        v = hk.Sequential([layer_norm(axis=self.ln_axis),
                           hk.Linear(self.out_dim, w_init=self.w_init)])(z)
        u /= jnp.linalg.norm(u, axis=-1, ord=2, keepdims=True)
        v /= jnp.linalg.norm(v, axis=-1, ord=2, keepdims=True)
        logit_ij = jnp.einsum("...id,...jd->...ij", u, v)
        temp = hk.get_parameter("learned_temp", (1, 1, 1), logit_ij.dtype,
                                init=hk.initializers.Constant(self.cosine_temp_init)).squeeze()
        logit_ij *= jnp.exp(temp)
        bias = hk.get_parameter("final_matrix_bias", (1, 1, 1), logit_ij.dtype,
                                init=hk.initializers.Constant(self.logit_bias_init)).squeeze()
        return logit_ij + bias


def make_net(dropout: float):
    """Returns the haiku-transformed masked network with the upstream sizes."""
    kwargs = dict(NET_KWARGS, dropout=float(dropout))
    return hk.transform(lambda *a, **k: MaskedBaseModel(**kwargs)(*a, **k)), kwargs


def to_avici_input(X: np.ndarray, standardize: bool = True) -> np.ndarray:
    """
    Builds AVICI's input [..., N, d, 2] from observational data.

    The second channel is the intervention indicator, zero for observational
    data.  By default the value channel is z-standardized per variable with
    the population standard deviation, as upstream
    ``avici.utils.data_jax.jax_standardize_default_simple`` does (a constant
    column is left centred).  ``standardize=False`` passes the raw values, for
    a model trained with ``train_avici.py --no-standardize``.
    """
    X = np.asarray(X, np.float32)
    if standardize:
        mean = X.mean(-2, keepdims=True)
        std = X.std(-2, keepdims=True)
        X = (X - mean) / np.where(std == 0.0, 1.0, std)
    return np.stack([X, np.zeros_like(X)], axis=-1)


def standardizes(kwargs: Dict) -> bool:
    """Whether the run of ``kwargs`` (its kwargs.json) was trained on standardized data."""
    return not kwargs.get("train_script_kwargs", {}).get("no_standardize", False)


# ---------------------------------------------------------------------------
# Checkpoints (upstream format: checkpoint_<step>.pkl + kwargs.json)
# ---------------------------------------------------------------------------
def load(run_dir) -> Tuple[Dict, Dict]:
    """
    Loads the parameters and kwargs of a trained AVICI run.

    Returns ``state.params`` (not the Polyak average), which is what upstream
    ``avici.load_pretrained`` uses for inference.
    """
    import json
    import pickle
    run_dir = Path(run_dir)
    ckpts = sorted(p for p in run_dir.iterdir()
                   if p.name.startswith("checkpoint_") and p.suffix == ".pkl")
    if not ckpts:
        raise FileNotFoundError(f"no checkpoint_*.pkl in {run_dir}")
    with open(ckpts[-1], "rb") as f:
        state = pickle.load(f)
    kwargs = json.loads((run_dir / "kwargs.json").read_text())
    params = state["params"] if isinstance(state, dict) else state.params
    return jax.device_put(params), kwargs


_FORWARD_CACHE: Dict = {}


def edge_probs(params, kwargs: Dict, X: np.ndarray, chunk: int = 256) -> np.ndarray:
    """
    Edge probabilities theta [d, d] of one dataset, theta[i, j] = q(i -> j).

    As upstream ``InferenceModel.infer_edge_probs`` with ``mask_diag=True``:
    sigmoid of the logits with a zero diagonal.  The input is standardized
    exactly when the model was trained on standardized data.
    """
    nk = dict(kwargs["neural_net_kwargs"])
    key = (tuple(sorted(nk.items())), int(chunk))
    if key not in _FORWARD_CACHE:
        model = MaskedBaseModel
        net = hk.transform(lambda *a, **k: model(**nk)(*a, **k))

        @jax.jit
        def fwd(p, x):
            logits = net.apply(p, jax.random.PRNGKey(0), x, False, None, chunk)
            prob = jax.nn.sigmoid(logits)
            d = prob.shape[-1]
            return prob.at[..., jnp.arange(d), jnp.arange(d)].set(0.0)
        _FORWARD_CACHE[key] = fwd
    x = jnp.asarray(to_avici_input(X, standardizes(kwargs)))
    return np.asarray(_FORWARD_CACHE[key](params, x), np.float64)


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------
def is_acyclic_batch(G: np.ndarray) -> np.ndarray:
    """
    Tests a batch of directed graphs [B, d, d] (G[i, j] = 1 means i -> j) for cycles.

    Kahn-style peeling: a graph is acyclic iff repeatedly removing nodes with
    no incoming edge from the remaining nodes removes every node.
    """
    G = np.asarray(G, bool)
    B, d, _ = G.shape
    alive = np.ones((B, d), bool)
    for _ in range(d):
        indeg = np.einsum("bij,bi->bj", G, alive) * alive
        src = alive & (indeg == 0)
        if not src.any():
            break
        alive &= ~src
    return ~alive.any(1)


def sample_dags(theta: np.ndarray, num_samples: int, seed: int,
                max_draws: int = 1_000_000, batch: int = 20_000) -> Tuple[np.ndarray, Dict]:
    """
    Draws S graphs from AVICI's q(G) = prod_ij Bern(theta_ij) conditioned on acyclicity.

    AVICI's variational family puts mass on cyclic graphs; the benchmark needs
    DAG samples.  As for DiBS (FAIRNESS.md, DiBS: cyclic particles are
    discarded), cyclic draws are rejected.  Draws continue in batches until S
    acyclic graphs are found or ``max_draws`` graphs have been drawn.  With
    fewer than S but at least one acyclic graph, S graphs are resampled
    uniformly with replacement from the acyclic draws (the DiBS rule); with
    none the call raises.

    Returns:
        samples: [S, d, d] uint8, G[i, j] = 1 means i -> j
        info: ``draws``, ``acyclic_draws``, ``acyclic_rate``, ``resampled``
    """
    rng = np.random.default_rng(int(seed))
    theta = np.asarray(theta, np.float64)
    d = theta.shape[0]
    kept, draws, n_ok = [], 0, 0
    while n_ok < num_samples and draws < max_draws:
        b = min(batch, max_draws - draws)
        G = rng.random((b, d, d)) < theta
        G[:, np.arange(d), np.arange(d)] = False
        ok = is_acyclic_batch(G)
        draws += b
        if ok.any():
            kept.append(G[ok])
            n_ok += int(ok.sum())
    info = {"draws": int(draws), "acyclic_draws": int(n_ok),
            "acyclic_rate": float(n_ok / max(draws, 1)), "resampled": False}
    if n_ok == 0:
        raise RuntimeError(f"AVICI: no acyclic graph in {draws} draws from q(G).")
    A = np.concatenate(kept)
    if n_ok >= num_samples:
        A = A[:num_samples]
    else:
        A = A[rng.integers(0, n_ok, size=num_samples)]
        info["resampled"] = True
    return A.astype(np.uint8), info


def sample_raw(theta: np.ndarray, num_samples: int, seed: int) -> np.ndarray:
    """Draws S graphs from the unconditioned q(G) (cyclic graphs kept)."""
    rng = np.random.default_rng(int(seed))
    d = theta.shape[0]
    G = rng.random((num_samples, d, d)) < np.asarray(theta)
    G[:, np.arange(d), np.arange(d)] = False
    return G.astype(np.uint8)
