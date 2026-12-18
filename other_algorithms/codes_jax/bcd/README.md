# BCD Nets (upstream JAX modules)

- **Paper:** Cundy, Grover and Ermon, "BCD Nets: Scalable Variational
  Approaches for Bayesian Causal Discovery", NeurIPS 2021
  ([arXiv:2112.02761](https://arxiv.org/abs/2112.02761)).
- **Upstream repository:** <https://github.com/ermongroup/BCD-Nets> (JAX,
  dm-haiku). The upstream commit of this copy was not recorded.
- **This directory:** the seven upstream modules that the BCD Nets posterior
  needs, four of them edited so that they import with the pinned versions of
  JAX, ott-jax and cdt.

## Contents

| File | What it holds | Changed from upstream? |
|---|---|---|
| `models.py` | The dm-haiku networks of the variational posterior | no |
| `doubly_stochastic.py` | Gumbel-Sinkhorn relaxation of the permutation | no |
| `divergences.py` | Divergences used by the evaluation helpers | no |
| `implicit_sinkhorn.py` | Sinkhorn with implicit differentiation (ott-jax) | yes |
| `hungarian_callback.py` | Hungarian assignment called from jitted code | yes |
| `utils.py` | Parameter packing, permutation and metric helpers | yes |
| `dag_utils.py` | Synthetic data and graph helpers | yes |

The edits, all for compatibility and none to the method:

- `implicit_sinkhorn.py`: the functional `ott.core.sinkhorn.sinkhorn` no
  longer exists in ott-jax 0.6. The module falls back to the class
  `ott.solvers.linear.sinkhorn.Sinkhorn` with implicit differentiation and the
  ridge terms `ridge_kernel = ridge_identity = 1e-2`, which a comment in the
  upstream file already carried.
- `hungarian_callback.py`: `jax.experimental.host_callback.call` was removed
  from JAX and is replaced by `jax.pure_callback`. The import of the optional
  Cython solver `c_modules.mine` is wrapped in `try/except`; the SciPy solver
  is the one in use.
- `utils.py`: `jax.ops.index_update` is replaced by `.at[...].set(...)`, and
  the `cdt` imports are optional.
- `dag_utils.py`: the `cdt.data` import is optional.

## What is not here

- **The training loop.** Upstream `main.py` is a single command-line script
  that also runs GOLEM and several other methods; it does not import with the
  pinned environment. The BCD Nets training loop of this benchmark is
  `paper_results_reproduce/case_4/baselines/bcd_runner.py` (`fit_bcd`), a
  function-style version of the training part of upstream `main.py`. Its
  docstring lists the points where it follows upstream and the three optional
  convergence fixes.
- The normalizing-flow posterior (`flows.py` and the bundled `nux` library),
  the GOLEM and other-method baselines (`baselines.py`, `golem_utils.py`,
  `our_linalg.py`, `metrics.py`), the Cython and C Hungarian solver
  (`c_modules/`), the R code (`codeforGDSEEV/`, `bc_mcmc.r`) and the bundled
  Sachs files (`data/`). None of them is used by the benchmark, and the flow
  and GOLEM modules do not import with the pinned environment.
- Because `data/` is not here, `dag_utils.process_sachs` and
  `dag_utils.get_sachs_ground_truth` cannot run. The benchmark loads Sachs
  through `paper_results_reproduce/case_4/common.py` instead.

## How the benchmark uses it

`paper_results_reproduce/fair/adapters/bcd_fair.py` calls `fit_bcd`, which
adds this directory to `sys.path` and imports `doubly_stochastic`, `models`
and `utils` as top-level modules. It enables 64-bit JAX for the process, as
upstream does.

## Status

The BCD Nets results of the paper were produced with these modules, run end
to end through `fit_bcd`.

## Licence

The upstream repository contains **no licence file**, and no file kept here
carries a licence header. No licence is granted by this repository for the
code in this directory; the rights remain with the upstream authors. The root
`LICENSE` of this repository does not cover it.
