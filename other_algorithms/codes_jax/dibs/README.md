# DiBS (upstream JAX package)

- **Paper:** Lorch, Rothfuss, Schölkopf and Krause, "DiBS: Differentiable
  Bayesian Structure Learning", NeurIPS 2021
  ([arXiv:2105.11839](https://arxiv.org/abs/2105.11839)).
- **Upstream repository:** <https://github.com/larslorch/dibs> (JAX; the
  package `dibs-lib`, version 1.3.3 according to the upstream `setup.py`).
- **This directory:** the upstream `dibs` Python package with one option added
  in two files. The upstream documentation, example notebooks and packaging
  files are not included.

## Contents

`dibs/` is the upstream package: `inference/` (`JointDiBS`, `MarginalDiBS`,
SVGD), `models/` (graph priors, linear and nonlinear Gaussian models),
`target.py`, `kernel.py`, `graph_utils.py`, `metrics.py` and `utils/`.

## Changes from upstream

One option, `grad_mc_chunk_size`, in two files:

- `dibs/inference/dibs.py`: a method `_mc_map` evaluates the Monte Carlo
  samples of the gradient estimators in chunks (`lax.map` over `vmap`) when
  `grad_mc_chunk_size` is set. The samples, their order and the estimate are
  the same; only peak memory changes. With the default `None` the code path
  is the upstream `vmap`.
- `dibs/inference/svgd.py`: `MarginalDiBS` and `JointDiBS` accept the argument
  and pass it on.

Without it, the nonlinear model at 25 variables and 10,000 observations needs
about 60 GiB for the gradient estimator and does not fit on a 40 GB GPU.

## How the benchmark uses it

`paper_results_reproduce/fair/adapters/dibs_fair.py` adds this directory to
`sys.path` and imports `dibs.inference`, `dibs.models.graph` and
`dibs.target`. The chunk size comes from `_grad_mc_chunk_for` in
`paper_results_reproduce/case_4/baselines/dibs_wrapper.py`.
`dibs/utils/__init__.py` imports the plotting helper, so `matplotlib`,
`imageio` and `igraph` must be installed.

## Status

The DiBS results of the paper were produced with this copy, run end to end
through the adapter above.

## Licence

MIT, Copyright (c) 2021 Lars Lorch: see [`LICENCE`](./LICENCE).

## Reference

```bibtex
@article{lorch2021dibs,
  title   = {DiBS: Differentiable Bayesian Structure Learning},
  author  = {Lorch, Lars and Rothfuss, Jonas and Sch{\"o}lkopf, Bernhard and Krause, Andreas},
  journal = {Advances in Neural Information Processing Systems},
  volume  = {34},
  year    = {2021}
}
```
