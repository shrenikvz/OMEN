"""
Checks of the AVICI wrapper against the upstream network
========================================================

1. ``MaskedBaseModel`` has the same parameter tree as upstream
   ``avici.model.BaseModel`` (so checkpoints are interchangeable).
2. With every row valid it returns the upstream logits, with and without
   chunking of the observation-axis attention.
3. A dataset padded with arbitrary rows and ``n_valid`` gives the logits of
   the unpadded dataset.
4. The training-mode forward (remat) matches the evaluation forward when
   dropout is zero.
5. ``is_acyclic_batch`` agrees with a reference test and ``sample_dags``
   returns acyclic graphs.

Run: ``python -m pytest paper_results_reproduce/avici_bench/tests -q``

Author: Shrenik Zinage
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from avici_bench import avici_core as ac  # noqa: E402

import haiku as hk  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

KW = dict(ac.NET_KWARGS, dim=32, key_size=8, num_heads=4, layers=2, dropout=0.0)


def _nets():
    up = hk.transform(lambda x, t: ac.BaseModel(**KW)(x, t))
    mk = hk.transform(lambda x, t, n=None, c=ac.QUERY_CHUNK: ac.MaskedBaseModel(**KW)(x, t, n, c))
    return up, mk


def _data(n=150, d=6, seed=0):
    rng = np.random.default_rng(seed)
    return jnp.asarray(ac.to_avici_input(rng.normal(size=(n, d))))


def test_param_tree_matches_upstream():
    up, mk = _nets()
    x = _data()
    p_up = up.init(jax.random.PRNGKey(0), x, True)
    p_mk = mk.init(jax.random.PRNGKey(0), x, True)
    shapes = lambda p: jax.tree_util.tree_map(lambda a: a.shape, p)
    assert shapes(p_up) == shapes(p_mk)


@pytest.mark.parametrize("chunk", [1024, 32])
def test_forward_matches_upstream(chunk):
    up, mk = _nets()
    x = _data()
    p = up.init(jax.random.PRNGKey(1), x, True)
    a = up.apply(p, jax.random.PRNGKey(2), x, False)
    b = mk.apply(p, jax.random.PRNGKey(2), x, False, None, chunk)
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-4, atol=1e-4)


def test_padding_is_ignored():
    up, mk = _nets()
    x = _data(n=100)
    rng = np.random.default_rng(3)
    pad = jnp.asarray(rng.normal(size=(60,) + x.shape[1:]) * 50.0, x.dtype)
    xp = jnp.concatenate([x, pad], 0)
    p = up.init(jax.random.PRNGKey(4), x, True)
    a = mk.apply(p, jax.random.PRNGKey(0), x, False, None, 32)
    b = mk.apply(p, jax.random.PRNGKey(0), xp, False, jnp.asarray(100), 32)
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-4, atol=1e-4)
    # Batched, with different numbers of valid rows
    xb = jnp.stack([xp, xp])
    nb = jnp.asarray([100, 160])
    c = mk.apply(p, jax.random.PRNGKey(0), xb, False, nb, 32)
    np.testing.assert_allclose(np.asarray(c[0]), np.asarray(a), rtol=1e-4, atol=1e-4)
    d = mk.apply(p, jax.random.PRNGKey(0), xp, False, None, 32)
    np.testing.assert_allclose(np.asarray(c[1]), np.asarray(d), rtol=1e-4, atol=1e-4)


def test_training_forward_matches_eval_without_dropout():
    up, mk = _nets()
    x = _data()
    p = up.init(jax.random.PRNGKey(5), x, True)
    a = mk.apply(p, jax.random.PRNGKey(6), x, False, None, 32)
    b = mk.apply(p, jax.random.PRNGKey(6), x, True, None, 32)
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-4, atol=1e-4)
    # Gradients exist and are finite through remat + chunked attention
    g = jax.grad(lambda q: mk.apply(q, jax.random.PRNGKey(6), x, True, None, 32).sum())(p)
    assert all(np.isfinite(np.asarray(l)).all() for l in jax.tree_util.tree_leaves(g))


def _acyclic_ref(G):
    d = G.shape[0]
    M = np.eye(d, dtype=np.int64)
    for _ in range(d):
        M = (M @ G.astype(np.int64) > 0).astype(np.int64)
        if np.trace(M) > 0:
            return False
    return True


def test_acyclicity_and_sampler():
    rng = np.random.default_rng(7)
    G = rng.random((500, 6, 6)) < 0.25
    G[:, np.arange(6), np.arange(6)] = False
    ok = ac.is_acyclic_batch(G)
    assert all(ok[i] == _acyclic_ref(G[i]) for i in range(len(G)))
    theta = rng.uniform(0, 0.6, size=(6, 6))
    A, info = ac.sample_dags(theta, 300, seed=0)
    assert A.shape == (300, 6, 6) and ac.is_acyclic_batch(A).all()
    assert 0 < info["acyclic_rate"] <= 1


def test_input_standardization_follows_training_flag():
    """Raw input for a --no-standardize run, z-scored input otherwise."""
    rng = np.random.default_rng(1)
    X = rng.normal(3.0, 2.0, size=(50, 4)).astype(np.float32)
    raw = ac.to_avici_input(X, standardize=False)
    np.testing.assert_array_equal(raw[..., 0], X)
    np.testing.assert_array_equal(raw[..., 1], 0.0)
    z = ac.to_avici_input(X)[..., 0]
    np.testing.assert_allclose(z.mean(0), 0.0, atol=1e-5)
    np.testing.assert_allclose(z.std(0), 1.0, atol=1e-5)
    assert ac.standardizes({"train_script_kwargs": {"no_standardize": False}})
    assert ac.standardizes({"train_script_kwargs": {}})
    assert not ac.standardizes({"train_script_kwargs": {"no_standardize": True}})
