## codes_jax

JAX code of the baselines of the OMEN benchmark. Only the code that the
methods need is kept here: no upstream documentation, notebooks, datasets,
R scripts or C extensions.

| Directory | Method | What it is | Licence |
|---|---|---|---|
| [`avici/`](./avici/README.md) | AVICI | upstream JAX package, unchanged (a masked subclass lives in `paper_results_reproduce/avici_bench/`) | MIT (`LICENSE`) |
| [`bayesdag/`](./bayesdag/README.md) | BayesDAG | JAX port of the PyTorch original | MIT (`LICENSE`, `NOTICE`) |
| [`bcd/`](./bcd/README.md) | BCD Nets | upstream JAX modules, edited for current library versions | upstream ships no licence file |
| [`dibs/`](./dibs/README.md) | DiBS | upstream JAX package, one option added | MIT (`LICENCE`) |
| [`svidag/`](./svidag/README.md) | SVI-DAG | the authors' JAX package, with its profiles and tests | Apache 2.0 (the root `LICENSE`) |
| [`vi-dp-dag/`](./vi-dp-dag/README.md) | DDS (VI-DP-DAG) | JAX port of the PyTorch original | upstream ships no licence file |

Each directory has a `README.md` with the upstream repository, the paper,
what was changed for this benchmark, and the licence situation.

### Where each baseline is called from

BayesDAG, BCD Nets, DiBS and DDS are **not** installed as packages. The benchmark harness adds
the baseline's directory to `sys.path` and imports it under its upstream
top-level names (`dibs`, `bayesdag_jax`, `src`, `utils`, `models`, ...).
These names collide across baselines, so one process runs one baseline, which
is how `paper_results_reproduce/fair/run_cell.py` works. Do not `pip install`
anything from this directory.

| Method | Adapter (`paper_results_reproduce/fair/adapters/`) | Helper (`paper_results_reproduce/case_4/baselines/`) | Path added to `sys.path` |
|---|---|---|---|
| BayesDAG | `bayesdag_fair.py` | — | `bayesdag/` and `bayesdag/src/` |
| BCD Nets | `bcd_fair.py` | `bcd_runner.py` (the training loop) | `bcd/` |
| DiBS | `dibs_fair.py` | `dibs_wrapper.py` (memory rule only) | `dibs/` |
| DDS | `dds_fair.py` | `dds_runner.py` (model subclass) | `vi-dp-dag/` |

`scripts/check_env.py` imports the baselines once to catch a missing
dependency before a long run. Importing `case_4.baselines` re-attaches
`logsumexp` to `jax.numpy`, which the DDS port calls on its Sinkhorn path, so
import that package before using `vi-dp-dag` outside the harness.

AVICI is imported differently: `paper_results_reproduce/avici_bench/avici_core.py`
registers `avici/` as the package `avici` without running its `__init__.py`
(which needs TensorFlow), and the adapter `fair/adapters/avici_fair.py` loads a
checkpoint meta-trained by `avici_bench/train_avici.py`.

### Baselines that are not in this directory

- **SVI-DAG** is in [`svidag/`](./svidag): the package `svidag`, the
  hyperparameter profiles the benchmark runs it with (`svidag/profiles/`)
  and its unit tests. Unlike the four baselines above it is installed as a
  package by `pip install -e .`, because its case runners import it by name.
- **BCNP** is PyTorch, not JAX, and none of its code is in this repository.
  Clone `https://github.com/Anish144/CausalStructureNeuralProcess` at commit
  `4dd32a905b0192d58a056a92ce5784882a868ff7` (MIT licence) and point
  `BCNP_REPO` at it. It runs in its own interpreter (`BCNP_PYTHON`), driven by
  the scripts in
  [`paper_results_reproduce/bcnp/`](../../paper_results_reproduce/bcnp) and by
  `paper_results_reproduce/case_4/baselines/bcnp_wrapper.py`.
