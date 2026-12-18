# BayesDAG (JAX port)

- **Paper:** Annadani, Pawlowski, Jennings, Bauer, Zhang and Gong, "BayesDAG:
  Gradient-Based Posterior Inference for Causal Discovery", NeurIPS 2023
  ([arXiv:2307.13917](https://arxiv.org/abs/2307.13917)).
- **Upstream repository:** <https://github.com/microsoft/Project-BayesDAG>
  (PyTorch, built on Causica). The upstream commit that was ported was not
  recorded.
- **This directory:** a JAX rewrite of the continuous-data path of BayesDAG.
  No upstream Python file is included.

## Contents

| Path | What it is |
|---|---|
| `src/bayesdag_jax/model.py` | The port: `BayesDAGLinear`, `BayesDAGNonLinear`, the helper-network variational updates, the SG-MCMC updates for the node potential `p` and the SEM weights, adjacency sampling, and `train_from_config_dict` / `train_from_config`. |
| `upstream_configs/` | Three upstream configuration files, **byte-identical** to `src/configs/bayesdag/` of the upstream repository. These are the files the benchmark reads. Do not edit them. |
| `LICENSE`, `NOTICE` | Upstream licence files, unchanged. |

## How the benchmark uses it

`paper_results_reproduce/fair/adapters/bayesdag_fair.py` adds this directory
and `src/` to `sys.path`, loads a file from `upstream_configs/`, and calls
`bayesdag_jax.train_from_config_dict`. The settings that differ from the
upstream file (sparsity grid, SEM network size, all rows used for training)
are listed in the docstring of that adapter.

## Differences from upstream

- Only the continuous-data setting is ported. The Causica experiment
  framework, the intervention interface and the discrete-variable likelihoods
  are not.
- The hard permutation step keeps the exact Hungarian assignment: SciPy's
  `linear_sum_assignment` is called through `jax.pure_callback`.
- Sinkhorn runs a fixed number of iterations (`sinkhorn_n_iter`). Upstream
  stops early at a tolerance.
- The LayerNorm of the SEM network has no affine parameters.
- Both optimizer updates reject a step, leaf by leaf, when it would make the
  state non-finite. A run that never produces a non-finite value is unchanged
  by this guard. Without it, large sample sizes overflow float32 in the
  SG-MCMC preconditioner and the Hungarian solver aborts on NaN.
- Speed: every training computation runs under `jax.jit`, each epoch is one
  `lax.scan`, and compiled functions are reused across fits in one process.
  The sparsity weight, the dataset size and the SG-MCMC noise scales are
  traced, so a grid over them does not recompile. Set `BAYESDAG_JAX_CACHE_DIR`
  to keep compiled code across processes.

## Status

The BayesDAG results of the paper were produced with this port, run end to
end through the adapter above (linear and nonlinear synthetic data, and
Sachs).

## Licence

MIT, Copyright (c) Microsoft Corporation: see [`LICENSE`](./LICENSE).
[`NOTICE`](./NOTICE) is the upstream third-party notice file. The two
components it names (a NOTEARS data-generation utility and a Set Transformer
implementation) are not part of this port; the file is kept unchanged because
the port derives from the upstream repository.
