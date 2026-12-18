"""
Baseline runners shared by the benchmark adapters
=================================================

* ``bcd_runner.fit_bcd``           -- function-style BCD Nets trainer.
* ``dds_runner._fast_model_class`` -- VI-DP-DAG (DDS) autoencoder with the
  Bernoulli-KL sparsity term and a jitted training step.
* ``dibs_wrapper._grad_mc_chunk_for`` -- memory rule for DiBS's Monte Carlo
  gradient.
* ``bcnp_wrapper.run``             -- BCNP sampler (PyTorch, own interpreter).

Adjacency conventions are named ``"j_to_i"`` (the scorer's: ``A[i, j] = 1`` means
``j -> i``) or ``"i_to_j"`` (``A[i, j] = 1`` means ``i -> j``).

Importing this package also installs the ``jax.numpy.logsumexp``
compatibility shim below, which the BayesDAG and DDS ports need.

Author: Shrenik Zinage
"""

# ---------------------------------------------------------------------------
# JAX compatibility shim: ``jax.numpy.logsumexp`` was removed in JAX 0.4.26+,
# but two vendored baselines (BayesDAG, VI-DP-DAG/DDS) still reference it.
# Re-expose it from ``jax.scipy.special`` so those imports succeed without
# editing the algorithm source.  Idempotent on older JAX where the attribute
# already exists.
# ---------------------------------------------------------------------------
try:
    import jax.numpy as _jnp
    if not hasattr(_jnp, "logsumexp"):
        from jax.scipy.special import logsumexp as _logsumexp
        _jnp.logsumexp = _logsumexp
except Exception:  # pragma: no cover
    pass
