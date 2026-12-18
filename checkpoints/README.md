# Trained OMEN Models

Model card for the two models of **"OMEN: An Order-Modular Approach to Meta-Learned Bayesian Causal Discovery"**. They are the models behind every 25-variable result, every shift result and the Sachs result of the paper. How to run them on your own data is in the [repository README](../README.md#-running-omen-on-your-own-data).

| model | meta-trained on | use it for |
|---|---|---|
| [`linear_p25/`](linear_p25) | linear-Gaussian structural causal models | data you believe are close to linear with Gaussian noise |
| [`nonlinear_p25/`](nonlinear_p25) | nonlinear structural causal models with Gaussian noise | everything else; the paper uses it for the Sachs data |

## What the models do

Given one dataset `X` of shape `[n, d]` (rows are observations, columns are variables, observational data only), a model returns samples of DAGs on the `d` variables from an approximate posterior, together with the exact log-probability of each sampled (order, graph) pair. Nothing is fitted to the dataset. `G[i, j] = 1` means the edge i → j.

## Training data

Each model was trained on its own corpus of simulated datasets, generated from seeds by `python -m omen.corpus`:

| | `linear_p25` | `nonlinear_p25` |
|---|---|---|
| training datasets | 500,000 | 500,000 |
| variables | 25 | 25 |
| observations stored per dataset | 1,000 | 1,000 |
| graphs | Erdős–Rényi; the number of edges is uniform on 25 to 50; a uniformly random order orients them | the same |
| mechanisms | linear, weights uniform on ±[0.3, 0.7] | the nonlinear mechanisms of the benchmark simulator (`omen.simulator.simulate_sem`) |
| noise | Gaussian, unit scale | the same |
| preprocessing | each column standardized | the same |

During training, every batch uses a random number of observations per dataset, uniform on 10 to 1,000.

## Architecture and training

Both models have the same network and the same training settings; `config.json` in each directory records them.

| setting | value |
|---|---|
| encoder | 4 attention layers, alternating between attention over observations and over variables |
| decoder | 4 attention blocks; an order head that places the next node and a parent-set head with a mixture of 4 components |
| width, heads, feed-forward width | 512, 8, 1024 |
| parameters | 19,719,689 |
| objective | exact joint negative log-likelihood of the simulator's order and graph |
| batch size, steps | 32 datasets, 31,250 steps (1,000,000 datasets, two passes over the corpus) |
| optimizer | AdamW, learning rate 1e-4, weight decay 1e-5, linear warm-up over the first 10% of the steps, gradient clipping at 1.0 |
| precision | bfloat16 activations |
| seed | 0; each model was trained **once** |
| training time | 7.1 h (`linear_p25`) and 7.5 h (`nonlinear_p25`) on one GPU |
| final validation loss per node, N = 100 / N = 1000 | 5.96 / 4.29 (`linear_p25`), 5.30 / 3.70 (`nonlinear_p25`) |

To train such a model yourself, see [Training Your Own Model](../README.md#-training-your-own-model).

## Intended use and limits

- **In the training range** (25 variables, 10 to 1,000 observations, sparse graphs, Gaussian noise) the models are used as trained. They accept other numbers of variables and observations without change.
- **What the paper measured outside it:** 11 variables (Sachs), 50 variables (linear data), up to 10,000 observations, scale-free and dense graphs, Gaussian-process mechanisms and Gumbel noise. Accuracy relative to methods fitted to each dataset drops most under a change of mechanism class and on linear-Gaussian data. The [repository README](../README.md#limits) lists the numbers.
- **Not supported:** interventional data, missing values.
- **One training run per model.** A retrained model gives somewhat different samples.

## Files

Each directory holds four files, all tracked by git:

| file | contents |
|---|---|
| `config.json` | `{"omen": ..., "train": ...}`: the network settings (`OMENConfig`) and the command-line values of the `omen.train` run |
| `final.msgpack` | the trained parameters (78,884,137 bytes) |
| `metrics.jsonl` | the training and validation log of the run |
| `DONE` | marker written when training finished |

[`SHA256SUMS`](SHA256SUMS) lists the eight files. To check them:

```bash
(cd checkpoints && sha256sum -c SHA256SUMS)
```

`final.msgpack` holds the parameters only. The checkpoints written during training also held the optimizer state, which sampling does not read.

## Loading

```python
from omen.pretrained import sample
graphs, info = sample(X, model="nonlinear_p25", num_samples=1000, seed=0)
```

A released model name (`linear_p25`, `nonlinear_p25`) resolves to `$OMEN_CHECKPOINTS/<name>` if `OMEN_CHECKPOINTS` is set, else to this directory. `omen.infer.load(<directory>)` reads `config.json` (its `"omen"` entry) and `final.msgpack` and returns the Flax module and its parameters.

## Other models of the paper

The ablated models, the 5-variable models of the enumerable benchmark and the BCNP models are in `omen-paper-checkpoints.tar`, a release asset of the repository. It also holds these two models, under `results/meta_train/omen_linear_p25` and `omen_nonlinear_p25`. See the [reproduction guide](../paper_results_reproduce/README.md#b2-the-checkpoints).
