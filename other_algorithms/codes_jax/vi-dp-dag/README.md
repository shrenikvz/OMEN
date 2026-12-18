# DDS: Differentiable DAG Sampling, VI-DP-DAG (JAX port)

- **Paper:** Charpentier, Kibler and Günnemann, "Differentiable DAG Sampling",
  ICLR 2022 (<https://openreview.net/forum?id=9wOQOgNe-w>).
- **Upstream repository:**
  <https://github.com/sharpenb/Differentiable-DAG-Sampling> (PyTorch). The
  upstream commit that was ported was not recorded.
- **This directory:** a JAX rewrite of the upstream `src/` package. No
  upstream Python file is included. The benchmark calls this method DDS.

## Contents

The package is imported under the name `src`, with this directory on
`sys.path`, as upstream does.

| Path under `src/` | What it holds |
|---|---|
| `probabilistic_dag_model/probabilistic_dag.py` | The DAG sampler: a permutation (Sinkhorn or top-k) and an upper-triangular edge mask |
| `probabilistic_dag_model/soft_sort.py` | Differentiable sorting (`sinkhorn`, `topk`) |
| `probabilistic_dag_model/masked_autoencoder.py`, `probabilistic_dag_autoencoder.py` | The masked autoencoder and the full VI-DP-DAG model |
| `probabilistic_dag_model/train_probabilistic_dag_autoencoder.py`, `test_probabilistic_dag_autoencoder.py` | Training loop (with best-validation checkpoint) and evaluation of the autoencoder |
| `probabilistic_dag_model/train_dag.py`, `test_dag.py` | Training and evaluation of the sampler alone against a known graph |
| `architectures/` | Linear layers with PyTorch's default initialisation |
| `jax_utils.py` | Hand-written Adam, data loader, checkpoints |
| `datasets/`, `metrics/` | Dataset loading and graph metrics of the upstream runners |
| `run_probabilistic_dag.py`, `run_probabilistic_dag_autoencoder.py` | The upstream runner entry points, ported |

## How the benchmark uses it

`paper_results_reproduce/fair/adapters/dds_fair.py` trains the autoencoder
pipeline with this port's `train_autoencoder` loop and `ArrayDataLoader`. The
model class comes from
`paper_results_reproduce/case_4/baselines/dds_runner.py`, which subclasses
`ProbabilisticDAGAutoencoder` to replace the sparsity term by a Bernoulli KL
divergence and to jit the training step. That subclass lives in the harness;
the files here are not changed by it. The benchmark does not use `datasets/`,
`metrics/`, `train_dag.py`, `test_dag.py`,
`test_probabilistic_dag_autoencoder.py`, `architectures/ParallelLinear.py` or
the two runners. The two runners import the optional package `seml`, which is
not in the lockfile.

## Differences from upstream

- The hard Sinkhorn permutation calls SciPy's Hungarian assignment through a
  host callback, as the upstream code calls SciPy directly.
- Only the linear autoencoder of the training path is implemented. Dropout
  and the spectral-norm layer raise `NotImplementedError`.
- `cdt` is optional and is needed only for the upstream Sachs loader and the
  SID metric.
- The upstream `run_probabilistic_dag.py` did not pass `dataset_directory`
  although the loader needs it. The port reads it from the environment
  variable `VI_DP_DAG_DATASET_DIRECTORY` when the dataset is not Sachs.
- `soft_sort.py` calls `jax.numpy.logsumexp`, which JAX 0.5 does not have.
  Importing `case_4.baselines` (the harness does) attaches it from
  `jax.scipy.special`.

## Status

The DDS results of the paper were produced with this port, run end to end
through the adapter above. Its hyperparameter grid covers both orderings
(`topk` and `sinkhorn`).

## Licence

The upstream repository contains **no licence file**. This port is a
translation of that code, so no licence is granted by this repository for the
code in this directory; the rights in the original remain with the upstream
authors. The root `LICENSE` of this repository does not cover it.
