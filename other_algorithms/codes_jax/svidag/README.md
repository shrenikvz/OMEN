## SVI-DAG

JAX implementation of SVI-DAG, a per-dataset Bayesian causal discovery method
(variational inference with a normalizing flow and SVGD). In this repository
it is a baseline: the benchmark fits it to every dataset through
`paper_results_reproduce/fair/adapters/svidag_fair.py`.

Like every method of the benchmark, it is scored with `omen.metrics` and run
on data from `omen.simulator`. `svidag.utils` and `svidag.data` import the
graph metrics and `simulate_sem` from there, so the repository has one
implementation of each.

| Path | Contents |
|---|---|
| `svidag/` | the package (`model`, `flows`, `bayesian`, `train`, `eval`, `data`, `utils`, `config`, `runner`, `plots`) |
| `profiles/` | the hyperparameter files the benchmark runs SVI-DAG with; see [`profiles/README.md`](./profiles/README.md) |
| `tests/` | unit tests of the package |

### How it is imported

`pip install -e .` at the repository root installs `svidag` next to `omen`.
Without an install, `pytest.ini`, `paper_results_reproduce/env.sh`
and the benchmark harness add this directory to the import path themselves.

### Tests

```bash
pytest -q other_algorithms/codes_jax/svidag/tests
```

### Licence

Apache License 2.0, the `LICENSE` file at the repository root.
