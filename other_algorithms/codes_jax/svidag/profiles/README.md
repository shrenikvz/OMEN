# SVI-DAG hyperparameter profiles

Each `case<N>.env` is a shell file of `export` lines: the hyperparameters with
which SVI-DAG was run on case N of the SVI-DAG paper. They are kept here
unchanged because the OMEN benchmark runs the SVI-DAG baseline with them.

| file | SVI-DAG case | used by the OMEN benchmark for |
|---|---|---|
| `case2.env` | linear data, 25 variables | the linear conditions (`lin_p25` group) |
| `case3.env` | nonlinear data, 25 variables | the nonlinear conditions (`nl_p25` group) |
| `case4.env` | Sachs protein data | Sachs |

The 50-variable shift condition `lin_er_p50_from25` belongs to the linear
group and runs with `case2.env`.

## How a profile is read

`paper_results_reproduce/fair/adapters/svidag_fair.py` parses the file (it
does not source it in a shell): it reads the `export KEY=VALUE` lines and
then applies the benchmark protocol on top:

- the sparsity prior is matched to the other methods
  (`SVIDAG_PRIOR_P0` = 3 / (m - 1) for m variables, `SVIDAG_PRIOR_NU` unset);
- the configuration grid of the search stage varies the flow scale, the
  number of particles and the posterior tempering.

`paper_results_reproduce/fair/FAIRNESS.md` states the protocol in full. A
variable that a profile does not set takes its default from
`../svidag/config.py`.

## What is in each file

| block | applies to |
|---|---|
| `SVIDAG_*` | SVI-DAG |
| `CASE<N>_SEED`, `CASE<N>_NUM_REPLICATES` | data generation of the SVI-DAG case scripts; not read by the benchmark, which sets its own seeds |
| `BAYESDAG_*` | the BayesDAG wrapper of the SVI-DAG paper; not read by the benchmark, whose BayesDAG settings are in `paper_results_reproduce/fair/adapters/` |

Editing a profile changes the SVI-DAG baseline, so the stored benchmark
results no longer correspond to it.
