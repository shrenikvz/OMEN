# AVICI (upstream JAX package)

- **Paper:** Lorch, Sussex, Rothfuss, Krause and Schölkopf, "Amortized
  Inference for Causal Structure Learning", NeurIPS 2022
  ([arXiv:2205.12934](https://arxiv.org/abs/2205.12934)).
- **Upstream repository:** <https://github.com/larslorch/avici> at commit
  `40fb30de976b4264627b3c32996e4d059130aa4e` (package `avici`, version 1.0.7
  according to the upstream `setup.py`).
- **This directory:** the upstream `avici` Python package, unchanged. The
  upstream documentation, example notebooks, packaging files and the
  `assets/*.tsv` lookup tables of the pretrained-model downloader are not
  included; the benchmark meta-trains its own models and never downloads the
  released checkpoints.

## Contents

`avici/` is the upstream package: `model.py` (`BaseModel`, the alternating
variable/sample attention network, and `InferenceModel`, the forward-KL loss
with the spectral acyclicity penalty), `backbone.py` (`Updater`: the
optimizer step, the dual ascent on the acyclicity weight and the Polyak
average), `train.py`, `pretrain.py`, `buffer.py`, `data.py`, `metrics.py`,
`synthetic/` and `config/`.

## Changes from upstream

None to the files here. Two things the benchmark needs are added around
them, in `paper_results_reproduce/avici_bench/avici_core.py`:

- **No package import side effects.** Upstream `avici/__init__.py` imports
  the training data pipeline, which needs `pyarrow.plasma` and TensorFlow.
  `avici_core` registers a namespace stub for `avici` that points at this
  directory, so `avici.model` and `avici.backbone` import without it.
- **Variable sample size in a batch.** Upstream trains with a fixed number of
  observations per batch. The benchmark draws N ~ U{10..1000} per step (as for
  OMEN and BCNP), so `MaskedBaseModel` subclasses `BaseModel` and masks the
  padded rows in the attention over observations and in the max-pool over
  observations. With no padding it computes the same function as upstream,
  with the same parameter tree (`avici_bench/tests/test_avici_core.py`
  checks both). The attention over observations is evaluated in query chunks
  with rematerialization, which changes peak memory, not the output.

## How the benchmark uses it

- Training: `paper_results_reproduce/avici_bench/train_avici.py`, with the
  upstream loss, optimizer (LAMB with gradient clipping), acyclicity dual
  ascent and Polyak averaging; the schedule constants (burn-in, inner steps,
  Polyak rate) are the upstream ones scaled to the 31,250 steps of the shared
  protocol, and the learning rate follows the upstream rule for batch size 32
  (3e-5 times the square root of 32). See
  `paper_results_reproduce/fair/FAIRNESS.md`, Section 8, AVICI. The four
  trained models are the release asset `omen-paper-avici-checkpoints.tar`.
- Inference: `paper_results_reproduce/fair/adapters/avici_fair.py` computes
  the edge probabilities with one forward pass and draws 1000 DAGs by
  rejection sampling from the factorized Bernoulli q(G), keeping only acyclic
  draws, so the samples come from q(G | G is acyclic).
- Exact benchmark: `paper_results_reproduce/avici_bench/exact_avici.py`.

`jax`, `dm-haiku` and `optax` must be installed (they are already
dependencies of OMEN).

## Licence

MIT, Copyright (c) 2022 Lars Lorch: see [`LICENSE`](./LICENSE).
