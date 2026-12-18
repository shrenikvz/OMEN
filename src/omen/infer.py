'''
Inference module for OMEN: loads a trained checkpoint and draws posterior
samples for one dataset.

    graphs, info = sample_posterior(X, ckpt_dir, num_samples=1000, seed=0)

X is standardized here when the model was trained on standardized data (the
default), matching meta-training.  ``graphs`` is [S, D, D] bool with
G[i, j] = 1 meaning i -> j.

A checkpoint directory holds ``config.json`` (written by ``omen.train``) and
``final.msgpack`` (or ``ckpt.msgpack`` for a run that has not finished).

Author: Shrenik Zinage
'''

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
import jax.random as jrand
from flax import serialization

from .data import pad_batch, standardize
from .model import OMEN, OMENConfig, sample_from_h

# =============================================================================
# Checkpoint Loading
# =============================================================================
# Key of the model configuration in a checkpoint's config.json
CONFIG_KEY = "omen"


def _read_config(ckpt_dir):
    """Reads ``config.json`` of a checkpoint directory."""
    config_path = Path(ckpt_dir) / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(
            f"{config_path} not found: a checkpoint directory holds config.json "
            f"and final.msgpack."
        )
    return json.loads(config_path.read_text())


def uses_standardization(ckpt_dir) -> bool:
    """
    Tells whether the model of a checkpoint was trained on standardized data.

    Args:
        ckpt_dir: Checkpoint directory

    Returns:
        False only for models trained with ``--no-standardize`` (the models
        of the exact-posterior benchmark)
    """
    meta = _read_config(ckpt_dir)
    return not meta.get("train", {}).get("no_standardize", False)


@lru_cache(maxsize=4)
def load(ckpt_dir: str):
    """
    Loads the module and the parameters of a checkpoint.

    The result is cached on the path string, so repeated calls for the same
    checkpoint do not read the weights again.

    Args:
        ckpt_dir: Checkpoint directory (a string, so that it can be cached)

    Returns:
        model: OMEN module
        params: Model parameters
    """
    ckpt_dir = Path(ckpt_dir)
    meta = _read_config(ckpt_dir)
    if CONFIG_KEY not in meta:
        raise ValueError(
            f"{ckpt_dir / 'config.json'} has no \"{CONFIG_KEY}\" entry. "
            f"Found: {sorted(meta)}."
        )
    # Keep the trained configuration: nn.remat changes parameter names, so
    # ``remat`` must match.
    cfg_kwargs = dict(meta[CONFIG_KEY])
    if cfg_kwargs.get("attn_impl") == "cudnn" and jax.default_backend() != "gpu":
        # cuDNN fused attention has no CPU lowering; the attention
        # implementation does not change the parameters, so CPU runs use the
        # chunked XLA attention.
        cfg_kwargs["attn_impl"] = "chunked"
    cfg = OMENConfig(**cfg_kwargs)
    model = OMEN(cfg)

    # Flax needs a forward pass to build the parameter tree that the stored
    # values are restored into.  The network has no parameter whose shape
    # depends on the data, so a tiny dummy dataset is enough.
    D = 3
    x = np.zeros((1, 16, D), np.float32)
    n_valid, d_valid = np.array([16], np.int32), np.array([D], np.int32)
    params = model.init(jrand.PRNGKey(0), x, n_valid, d_valid,
                        np.arange(D, dtype=np.int32)[None], np.zeros((1, D, D), bool))

    # final.msgpack of a finished run, else the latest resumable checkpoint
    has_final = (ckpt_dir / "final.msgpack").exists()
    path = ckpt_dir / ("final.msgpack" if has_final else "ckpt.msgpack")
    if not path.exists():
        raise FileNotFoundError(f"No final.msgpack or ckpt.msgpack in {ckpt_dir}.")
    state = serialization.msgpack_restore(path.read_bytes())
    params = serialization.from_state_dict(params, state["params"])
    return model, params


# =============================================================================
# Posterior Sampling
# =============================================================================

def _encode(model, params, X, std=True):
    """
    Encodes one dataset into node summaries.

    Args:
        model: OMEN module
        params: Model parameters
        X: Data [n, d]
        std: Standardize the columns first

    Returns:
        h: Node summaries [1, d, H]
        d: Number of variables
    """
    X = X.astype(np.float32)
    x, n_valid, d_valid = pad_batch([standardize(X) if std else X])

    @jax.jit
    def encode(params, x, n_valid, d_valid):
        return model.apply(params, x, n_valid, d_valid, method=OMEN.encode)

    h = encode(params, x, n_valid, d_valid)
    return h, int(d_valid[0])


def sample_posterior(X, ckpt_dir, num_samples=1000, seed=0):
    """
    Draws posterior samples of DAGs for one dataset.

    The dataset is encoded once; the graphs are then drawn by ancestral
    sampling of node placements, so every sample is acyclic.  The function is
    deterministic in ``seed`` (on a fixed device type).  It compiles on every
    call, so the first seconds of a call are compilation.

    Args:
        X: Data, rows are observations [n, d]
        ckpt_dir: Checkpoint directory
        num_samples: Number of graphs S
        seed: Seed of the JAX PRNG key

    Returns:
        graphs: Sampled adjacencies, graphs[s, i, j] = True means i -> j
            [S, d, d] bool
        info: Dict with ``variant`` (always "amortized") and ``mean_logq``
            (mean log q(pi, G | X) of the samples)
    """
    model, params = load(str(ckpt_dir))
    std = uses_standardization(ckpt_dir)
    h, d = _encode(model, params, X, std)
    # The key is used as is (not split): this fixes the graphs of a seed
    key = jrand.PRNGKey(seed)

    @jax.jit
    def draw(params, h, key):
        return sample_from_h(model, params, h, d, key, num_samples)

    _, graphs, logq = draw(params, h, key)
    info = {"variant": "amortized", "mean_logq": float(jnp.mean(logq))}
    return np.asarray(graphs), info
