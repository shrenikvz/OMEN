# OMEN: An Order-Modular Approach to Meta-Learned Bayesian Causal Discovery

**Shrenik Zinage, Rosen Ting-Ying Yu, Faez Ahmed**

Massachusetts Institute of Technology

[![arXiv](https://img.shields.io/badge/arXiv-2612.31767-b31b1b.svg)](https://arxiv.org/abs/2612.31767)

Official implementation of **["OMEN: An Order-Modular Approach to Meta-Learned Bayesian Causal Discovery"](https://arxiv.org/abs/2612.31767)** (arXiv:2612.31767).

> [!IMPORTANT]
>
> This code base is refactored by AI (Claude), and AI can make mistakes. Please feel free to open up any issue when you have any trouble or questions regarding the code.

This repository contains the OMEN code, two trained models, the code of the baselines, and everything needed to reproduce the paper's results.

## 🛠️ Installation

### Prerequisites

- **conda** (Miniconda or Miniforge). `setup_env.sh` refuses to run without it and prints the download link.
- **No GPU is needed to run the trained models.** 1,000 graph samples for a 25-variable dataset take about 35 seconds on 8 CPU cores.
- **An NVIDIA GPU** with a driver new enough for **CUDA 12.4** (`nvidia-smi` reporting `CUDA Version: 12.4` or higher) is needed to train models and to rerun the paper's benchmark. Python 3.11 is supplied by the conda environment.
- **Disk**: roughly 8 GB for the GPU environment (the CUDA wheels dominate); the repository itself is about 160 MB, of which the two trained models are 158 MB.

### Environment Setup

Everything is installed into a **new, isolated conda environment**; nothing already on your machine is touched.

```bash
git clone https://github.com/shrenikvz/OMEN.git
cd OMEN
bash setup_env.sh
conda activate omen
```

`setup_env.sh` detects whether an NVIDIA GPU is present, creates the matching environment (`omen` for GPU, `omen-cpu` otherwise), installs the pinned package set, installs this repository (the package `omen` and the SVI-DAG baseline), and verifies the result. Useful flags:

```bash
bash setup_env.sh --gpu           # force the GPU environment
bash setup_env.sh --cpu           # force the CPU-only environment
bash setup_env.sh --force         # delete and rebuild an existing environment
bash setup_env.sh --name myenv    # use a different environment name
```

### Manual Setup (Optional)

The script is a convenience wrapper around these steps:

```bash
conda env create -f environment.yml      # environment-cpu.yml for CPU-only
conda activate omen                      # omen-cpu for CPU-only
pip install -r requirements-omen.txt
pip install -e . --no-deps
python scripts/check_env.py
```

`--no-deps` matters. The lockfile is the authority on versions, and `pyproject.toml` lists its dependencies *unpinned* so that an accidental `pip install -e .` cannot float them. The editable install is optional for sampling: `main.py` puts `src/` on `sys.path` itself.

| file | contents |
|---|---|
| [`requirements.txt`](./requirements.txt) | complete lock, direct **and** transitive, platform independent (JAX 0.5.0, Flax 0.10.3) |
| [`requirements-cuda12.txt`](./requirements-cuda12.txt) | the NVIDIA CUDA 12.4 wheels, GPU installs only |
| [`requirements-omen.txt`](./requirements-omen.txt) | `h5py`, which reads and writes training corpora; sampling does not need it |
| [`requirements-direct.txt`](./requirements-direct.txt) | annotated list of *direct* dependencies, for humans. **Do not install this one** |

To change a dependency, follow [`scripts/lock_requirements.md`](./scripts/lock_requirements.md).

### Baselines Setup

No extra install is needed for AVICI, BayesDAG, BCD Nets, DiBS and DDS: their JAX code is under [`other_algorithms/codes_jax/`](./other_algorithms/codes_jax/README.md) and is reached by `sys.path` injection from the benchmark harness. AVICI's upstream package imports TensorFlow in its `__init__`; [`paper_results_reproduce/avici_bench/avici_core.py`](./paper_results_reproduce/avici_bench/avici_core.py) loads its model code without it, so AVICI needs nothing beyond the `omen` environment. SVI-DAG is the package `svidag` in [`other_algorithms/codes_jax/svidag/`](./other_algorithms/codes_jax/svidag/README.md), which `setup_env.sh` installs together with `omen`.

**BCNP is PyTorch code and is not in this repository.** It is needed only to rerun the benchmark. Clone it at the commit the paper used and build its own environment as the [reproduction guide](./paper_results_reproduce/README.md#b1-environments-and-the-bcnp-code) describes.

> [!WARNING]
>
> **The bundled baselines are not installable packages.** They have no `setup.py`; the harness imports them through `sys.path` under their upstream top-level names, which collide across baselines, so each baseline runs in its own process.

### ⚙️ Verifying the Environment

```bash
python scripts/check_env.py     # Python version, JAX devices, pinned versions, imports, benchmark harness, Sachs data
pytest -q -m "not slow"         # unit tests (13 to 20 minutes on 8 CPU cores)
```

A missing GPU is reported as a warning, not a failure. If JAX fails at startup with `Bus error` or `CUDNN_STATUS_INTERNAL_ERROR`, the CUDA wheels have desynced from the pinned versions; reinstall exactly the pinned set.

### CPU-only

```bash
bash setup_env.sh --cpu
conda activate omen-cpu
python main.py --data data/sachs/sachs.data.txt --out sachs_results
```

Sampling from the trained models and regenerating the paper's tables and figures from the stored results both work on CPU. Training and the benchmark need a GPU. Apple Silicon and AMD/ROCm are not covered by the pinned wheels; both fall back to the CPU backend.

## 📦 Repository Structure

```
├── README.md
├── LICENSE                     # Apache License 2.0
├── main.py                     # 🧭 command line: sample graphs for your own data file
├── setup_env.sh                # one-command install into a fresh conda env
├── environment.yml             # conda env, GPU (CUDA 12.4)
├── environment-cpu.yml         # conda env, CPU only
├── requirements.txt            # complete lockfile, platform independent
├── requirements-cuda12.txt     # NVIDIA CUDA 12.4 wheels (GPU installs)
├── requirements-omen.txt       # h5py, for the training corpora
├── requirements-direct.txt     # annotated direct dependencies (documentation)
├── pyproject.toml              # package metadata, requires-python
├── pytest.ini                  # test paths and markers
├── checkpoints/
│   ├── linear_p25/             # trained model for linear-Gaussian data: config, weights, training log
│   ├── nonlinear_p25/          # trained model for nonlinear data
│   ├── SHA256SUMS              # checksums of the eight files
│   └── README.md               # model card
├── data/sachs/
│   └── sachs.data.txt          # Sachs, 853-row observational subset
├── src/omen/
│   ├── model.py                # 🧭 OMEN: encoder, node-placement decoder, exact log-density
│   ├── pretrained.py           # sample(), edge_probabilities() and the command line
│   ├── infer.py                # load a checkpoint, draw posterior samples
│   ├── train.py                # meta-training with the exact joint likelihood
│   ├── corpus.py               # write a training corpus (HDF5 shards and a manifest)
│   ├── data.py                 # read corpora, pad and standardize batches
│   ├── simulator.py            # seeded simulators for meta-training and the shift conditions
│   ├── ablations.py            # the ablated models of the paper
│   ├── scores.py               # linear-Gaussian local score of the enumerable benchmark
│   ├── exact.py                # exact posterior over all 29,281 DAGs on five nodes
│   └── exact_benchmark.py      # total variation to that exact posterior
├── paper_results_reproduce/
│   ├── README.md               # 🧭 the reproduction guide
│   ├── env.sh, paths.py        # workspace and interpreter locations (shell and Python)
│   ├── floatsum.py             # float summation as in Python 3.12, used by the aggregation
│   ├── results/                # the stored results of the paper (omen-paper-results.tar.gz)
│   ├── fair/                   # benchmark harness: conditions, seeds, method adapters, scorer, protocol
│   ├── bcnp/                   # drivers for BCNP data, training and evaluation
│   ├── avici_bench/            # AVICI: meta-training on the shared corpora, inference, the enumerable benchmark
│   ├── case_2/ … case_5/       # data generators and case runners that the harness imports
│   ├── case_4/baselines/       # helpers for the baselines and the BCNP wrapper
│   ├── scripts/                # cell lists, array drivers, aggregation, analyses, tables, figures
│   ├── slurm/                  # job scripts: corpora, meta-training, benchmark arrays, timing, tests
│   ├── config/                 # data splits, the frozen hyperparameter selection, the DiBS rerun setting
│   ├── envs/                   # exact package sets of the paper's two environments
│   └── lean/                   # Lean 4 proofs of the paper's three propositions
├── other_algorithms/
│   └── codes_jax/              # JAX code of the baselines: SVI-DAG, AVICI, BayesDAG, BCD Nets, DiBS and DDS
│       └── svidag/             # SVI-DAG (package, hyperparameter profiles, tests)
├── scripts/
│   ├── check_env.py            # environment verification
│   └── lock_requirements.md    # how to regenerate the lockfile
└── tests/                      # unit tests (omen, scorer, aggregation)
```

## 🚀 Quick Start

### Run OMEN on your own data

The two trained models are part of this repository (`checkpoints/`), so there is nothing to download. Put your data in a text file with one row per observation and one column per variable, and run [`main.py`](./main.py) from the repository root:

```bash
python main.py --data my_data.csv --model nonlinear_p25 --num-samples 1000 --seed 0 --out results_dir
```

To try it right now, use the Sachs protein data that ships with the repository (853 observations of 11 proteins, tab-separated, with a header line):

```bash
python main.py --data data/sachs/sachs.data.txt --model nonlinear_p25 --num-samples 1000 --seed 0 --out sachs_results
```

This takes 15 to 25 seconds on 8 CPU cores, depending on the machine, and 2.4 GB of memory. [Running OMEN on Your Own Data](#-running-omen-on-your-own-data) describes the input format, the outputs, the Python interface and the limits.

### Example output

The Sachs command above prints:

```
======================================================================
OMEN posterior samples
======================================================================
  Data:              data/sachs/sachs.data.txt  (853 observations, 11 variables)
  Model:             nonlinear_p25  (<repo>/checkpoints/nonlinear_p25)
  Samples:           1000 DAGs (seed 0), 1000 distinct
  Mean edges/graph:  9.77
  Mean log q:        -27.358
  Time:              14.4s

  Most probable edges (top 10):
    PKC -> P38    0.972
    P38 -> PKA    0.704
    PKC -> Jnk    0.668
    Plcg -> PKA    0.602
    Akt -> Erk    0.505
    Raf -> Mek    0.493
    Erk -> Akt    0.464
    P38 -> Raf    0.397
    PIP3 -> Mek    0.364
    Raf -> Plcg    0.326

  note: the released models were meta-trained on 25-variable datasets with 10 to 1000 observations; this dataset is outside that range.

  Saved graphs             -> sachs_results/graphs.npy
  Saved edge probabilities -> sachs_results/edge_probabilities.csv
  Saved summary            -> sachs_results/summary.json
```

The numbers are those of a run on 8 CPU cores (paths shortened); the time depends on your machine. The same seed gives the same graphs on one machine type; across CPU or GPU types the edge probabilities can differ in the third decimal. `Mean log q` is the average log-probability that OMEN assigns to its own sampled (order, graph) pairs.

### Reproduce the paper's tables and figures

The stored results of the paper are in the repository. Three commands regenerate every table and figure that is computed from results, in 20 to 45 seconds on CPU:

```bash
source paper_results_reproduce/env.sh
mkdir -p "$OMEN_WORK" && tar xzf paper_results_reproduce/results/omen-paper-results.tar.gz -C "$OMEN_WORK"
bash paper_results_reproduce/scripts/make_paper_outputs.sh
```

See [Reproducing the Paper](#-reproducing-the-paper).

## 🔮 Running OMEN on Your Own Data

### Input

- **One dataset per call**: a table with one row per observation and one column per variable.
- **File formats**: a text table (comma-, tab-, semicolon- or whitespace-separated; the delimiter is detected from the first line) or a NumPy `.npy` array of shape `[n, d]`. Blank lines and lines that start with `#` are skipped.
- **Header**: by default (`--header auto`) the first line is taken as variable names if any of its cells is not a number. Use `--header yes` when your variable names are numbers, and `--header no` to force a file without a header.
- **Numbers only, no gaps**: at least 2 rows and 2 columns, no missing cells, no NaN or infinite values. Invalid input in a text file stops with a message that names the file, line and column, for example `error: data.csv, line 3, column 2 (b): cannot read 'oops' as a number.`, and exit status 2. In a `.npy` array, a NaN or infinite value is reported by its 0-based row and column.
- **Observational data only.** The models were trained on observational data from fully observed systems. Interventional data are not supported.
- **Units do not matter.** Each column is standardized before it enters the network, as in meta-training.

### Which model

| model | meta-trained on | use it for |
|---|---|---|
| `linear_p25` | linear-Gaussian structural causal models with 25 variables | data you believe are close to linear with Gaussian noise. Such data identify a graph only up to its Markov equivalence class, so read edge directions with care |
| `nonlinear_p25` (default) | nonlinear structural causal models with 25 variables and Gaussian noise | everything else. It is the model the paper uses for the Sachs data |

Both were trained on Erdős–Rényi graphs with 25 to 50 edges and on 10 to 1,000 observations per dataset. [`checkpoints/README.md`](./checkpoints/README.md) is the model card.

### Command line

| option | default | meaning |
|---|---|---|
| `--data` | required | the data file |
| `--model` | `nonlinear_p25` | `linear_p25`, `nonlinear_p25`, or the path of a checkpoint directory that holds `config.json` and `final.msgpack` |
| `--num-samples` | `1000` | number of graphs to draw |
| `--seed` | `0` | random seed; the same seed gives the same graphs on one machine type (across CPU or GPU types, edge probabilities can differ in the third decimal) |
| `--out` | `omen_results` | output directory, created if missing |
| `--header` | `auto` | `auto`, `yes` or `no`: whether the first line of a text file holds variable names |

`python main.py --help` prints the same list. `python -m omen.pretrained` is the same program once the package is installed.

### Outputs and how to read them

The command writes three files to `--out`:

| file | contents |
|---|---|
| `graphs.npy` | the sampled graphs, a `uint8` array of shape `[num_samples, d, d]`. Every graph is acyclic |
| `edge_probabilities.csv` | a `d × d` matrix: row i, column j is the fraction of sampled graphs that contain the edge i → j. It has a header line and row labels when the data file had a header |
| `summary.json` | the settings, the mean number of edges, the number of distinct graphs, the ten most probable edges, constant columns, and the run time |

> **Note on the adjacency convention.** Everywhere in `omen`, `G[i, j] = 1` means the edge **i → j** (row causes column), and `P[i, j]` is the posterior probability of i → j. Variables are numbered in the order of the columns of your data, from 0. The benchmark scorer (`omen.metrics`) uses the transposed convention; the benchmark harness converts between them.

The graphs are samples from OMEN's approximation of the posterior over DAGs given your data. An edge probability of 0.97 means that 97% of the sampled graphs contain that edge. `P[i, j]` and `P[j, i]` are separate numbers: when the data cannot tell the direction of an edge, both are well below 1 and their sum says how sure the model is that the two variables are adjacent.

**The posterior mean of any function of the graph is its average over the samples.** Edge probabilities are one example. The Python example below computes two more: the expected number of edges, and the probability that one variable is an ancestor of another.

### From Python

```python
from omen.pretrained import load_data, sample, edge_probabilities

X, names = load_data("data/sachs/sachs.data.txt")     # X: [n, d] float array; names: list of d names, or None
graphs, info = sample(X, model="nonlinear_p25", num_samples=1000, seed=0)
P = edge_probabilities(graphs)                         # P[i, j] = Pr(i -> j | data)
```

- `X` can be any array of shape `[n, d]`: build it yourself, or read a file with `load_data(path, header="auto")`.
- `graphs` is a `uint8` array of shape `[num_samples, d, d]`.
- `info` is a dict with `mean_logq`, the resolved `checkpoint` directory, the model `variant`, `n` and `d`.
- `model` is a released model name or the path of a checkpoint directory. Released names are looked up in `$OMEN_CHECKPOINTS` if that variable is set, else in `checkpoints/` of this repository.

**A complete example on synthetic data.** It simulates a 25-variable linear-Gaussian dataset with NumPy, samples 1,000 graphs with `linear_p25`, and compares the edge probabilities with the true graph. Save it as `example.py` in the repository root and run `python example.py` (after `bash setup_env.sh`, or with `PYTHONPATH=src`):

```python
import numpy as np
from omen.pretrained import sample, edge_probabilities

# Synthetic data: a random DAG on 25 variables with 40 edges, linear mechanisms, Gaussian noise.
rng = np.random.default_rng(0)
d, num_edges, n = 25, 40, 500
order = rng.permutation(d)                       # a topological order
pairs = [(order[a], order[b]) for a in range(d) for b in range(a + 1, d)]
G_true = np.zeros((d, d), dtype=int)             # G_true[i, j] = 1 means i -> j
for k in rng.choice(len(pairs), size=num_edges, replace=False):
    G_true[pairs[k]] = 1
W = G_true * rng.uniform(0.3, 0.7, size=(d, d)) * rng.choice([-1.0, 1.0], size=(d, d))
X = np.zeros((n, d))
for j in order:                                  # parents come before children
    X[:, j] = X @ W[:, j] + rng.normal(size=n)

graphs, info = sample(X, model="linear_p25", num_samples=1000, seed=0)
P = edge_probabilities(graphs)                   # P[i, j] = Pr(i -> j | data)

print("graphs:", graphs.shape, graphs.dtype)
print("mean probability of the 40 true edges:  %.3f" % P[G_true == 1].mean())
print("mean probability of all other pairs:    %.3f" % P[(G_true == 0) & ~np.eye(d, dtype=bool)].mean())

# The posterior mean of any function of the graph is its average over the samples.
num_edges_per_sample = graphs.sum(axis=(1, 2))
reach = np.stack([np.linalg.matrix_power(np.eye(d, dtype=int) + G, d - 1) > 0 for G in graphs])
i, j = order[0], order[-1]
print("E[number of edges] = %.1f" % num_edges_per_sample.mean())
print("Pr(variable %d is an ancestor of variable %d) = %.3f" % (i, j, reach[:, i, j].mean()))
```

Output, after 56 seconds on 8 CPU cores without a GPU (3.3 GB peak memory):

```
graphs: (1000, 25, 25) uint8
mean probability of the 40 true edges:  0.248
mean probability of all other pairs:    0.052
E[number of edges] = 38.9
Pr(variable 19 is an ancestor of variable 15) = 0.527
```

On another CPU or GPU type the probabilities can differ in the third decimal. The true edges get a much higher probability than the other pairs. Linear-Gaussian data identify a graph only up to its Markov equivalence class, so an edge whose direction is not identified shares its probability between `P[i, j]` and `P[j, i]`.

### Run time and memory

| setting | measured |
|---|---|
| 1,000 samples, 25 variables, 200 to 300 observations, 8 CPU cores, no GPU | 34 to 35 s, about 3.4 GB peak memory |
| 1,000 samples, 11 variables, 853 observations (Sachs), 8 CPU cores | 15 to 25 s, 2.4 GB |
| 1,000 samples, 25 variables, 1,000 observations, one NVIDIA L40S GPU (the paper's cost table) | 25 s |

With the GPU environment the model runs on the GPU without any flag. `JAX_PLATFORMS=cpu python main.py ...` forces the CPU.

Each call compiles the model again, and most of the time above is compilation. Sampling takes one decoder step per variable, so the cost grows with the number of variables.

On a machine with very many cores and a low per-user process limit (for example a cluster login node), JAX can abort with `pthread_create() failed`. Restrict the process to a few cores: `taskset -c 0-7 python main.py ...`.

### Limits

The models are meta-trained on simulated data: 25 variables, Erdős–Rényi graphs with 25 to 50 edges, Gaussian noise, and 10 to 1,000 observations per dataset. They accept any number of variables and observations, and the command line prints a note when your data are outside that range. What the paper measured away from the training distribution:

- **Other numbers of variables.** On the Sachs data (11 variables) `nonlinear_p25` has an AUROC of 0.639 ± 0.008, second of the eight methods compared after AVICI (0.719 ± 0.015). On linear data with 50 variables, `linear_p25` runs unchanged but is less accurate than methods fitted to the dataset and than AVICI (Brier score 0.034 against 0.018 for SVI-DAG and DDS and 0.031 for AVICI at 1,000 observations).
- **More observations.** The paper evaluates up to 10,000 observations. On nonlinear data OMEN keeps the lowest Brier score at every sample size.
- **Other graph families.** On nonlinear data with scale-free or dense graphs, OMEN keeps the lowest Brier score.
- **Other mechanisms.** With Gaussian-process mechanisms, and when nonlinear data are given to the linear model, methods fitted to the dataset overtake OMEN at 1,000 observations. Pick the model class that matches your data, and prefer `nonlinear_p25` when unsure.
- **Linear-Gaussian data.** Several per-dataset baselines are more accurate than `linear_p25` at most sample sizes (Brier score at 1,000 observations: SVI-DAG 0.036, OMEN 0.047), and AVICI is from 32 to 316 observations.
- **Not tested here:** datasets with far more than 50 variables, or with more than 1,000 observations on CPU.
- **One training run per model.** A retrained model would give somewhat different samples.

### Use your own checkpoint

`--model` and `model=` also take the path of a run directory written by `omen.train` (next section):

```bash
python main.py --data my_data.csv --model runs/my_model --out results_dir
```

A checkpoint directory holds `config.json` (`{"omen": <network settings>, "train": <training settings>}`) and `final.msgpack` (the parameters; `ckpt.msgpack` while a run is unfinished). The lower-level functions are `omen.infer.load(ckpt_dir)`, which returns the Flax module and its parameters, and `omen.infer.sample_posterior(X, ckpt_dir, num_samples=1000, seed=0)`, which the benchmark harness calls.

## 🎓 Training Your Own Model

Meta-training has two steps: write a corpus of simulated datasets, then train on it. Both commands need the package on the import path (`bash setup_env.sh` installs it; otherwise prefix them with `PYTHONPATH=src`).

**A smoke test on CPU** (about 2 minutes on 8 cores): a tiny corpus of 5-variable datasets and a small network. It checks the whole path, and the model it gives is of no use.

```bash
python -m omen.corpus --out corpora --name tiny_linear --mechanism linear --p 5 --m-min 5 --m-max 10 \
    --n 100 --train-datasets 400 --val-datasets 64 --shard-size 200 --workers 2
python -m omen.train --corpus corpora/tiny_linear --out runs/tiny --steps 50 --n-max 101 \
    --val-every 25 --val-datasets 64 --config '{"width": 64, "ff_width": 128, "dtype": "float32"}'
python main.py --data data/sachs/sachs.data.txt --model runs/tiny --num-samples 100 --out tiny_results
```

**The paper's setting** for `linear_p25` (use `--mechanism nonlinear` and other names for `nonlinear_p25`). The paper's training runs took about 7 hours each on one GPU; the corpus job of the paper asked for 32 CPU cores:

```bash
python -m omen.corpus --out corpora --name linear_p25 --mechanism linear --p 25 --m-min 25 --m-max 50 \
    --train-datasets 500000 --val-datasets 2000 --shard-size 20000 --workers 30
python -m omen.train --corpus corpora/linear_p25 --out runs/omen_linear_p25 --steps 31250 \
    --val-every 2000 --val-datasets 512 --config '{"attn_impl": "cudnn"}'
```

| `omen.corpus` flag | meaning |
|---|---|
| `--out`, `--name` | the corpus is written to `<out>/<name>/`; the name is part of every dataset's seed |
| `--mechanism` | `linear`, `nonlinear`, `mim`, `gp` or `nig` (default `linear`) |
| `--graph` | `er`, `sf` or `er_bern` (default `er`) |
| `--p` | number of variables |
| `--m-min`, `--m-max` | range of the number of edges |
| `--n` | observations per dataset (default 1000) |
| `--train-datasets`, `--val-datasets`, `--shard-size` | corpus size and datasets per HDF5 shard (defaults 500000, 2000, 20000) |
| `--workers` | parallel processes (default 8) |

| `omen.train` flag | meaning |
|---|---|
| `--corpus`, `--out` | corpus directory and run directory |
| `--steps` | number of gradient steps (required) |
| `--batch`, `--lr`, `--weight-decay`, `--warmup-frac`, `--clip` | optimization (defaults 32, 1e-4, 1e-5, 0.1, 1.0) |
| `--n-min`, `--n-max` | each batch uses a random number of observations in `[n-min, n-max)` (defaults 10, 1001) |
| `--config` | JSON overrides of the network settings (`OMENConfig`), such as `width`, `enc_layers`, `mix_components` |
| `--val-every`, `--val-datasets` | validation schedule |
| `--save-every-min`, `--max-minutes` | checkpoint interval; exit cleanly after a wall-time budget. Running the same command again resumes |
| `--seed` | training seed (default 0) |

A corpus is generated from seeds: the same name and settings give the same datasets. A run directory holds `config.json`, `ckpt.msgpack`, `metrics.jsonl`, and, when training has finished, `final.msgpack` and `DONE`. `python -m omen.corpus --help` and `python -m omen.train --help` list every flag. On a Slurm cluster, use the job scripts [`paper_results_reproduce/slurm/omen_corpus.sbatch`](./paper_results_reproduce/slurm/omen_corpus.sbatch) and [`omen_train_long.sbatch`](./paper_results_reproduce/slurm/omen_train_long.sbatch).

## 📊 Baselines Comparison

| Method | Type | Inference | Code |
|--------|------|-----------|------|
| **OMEN** | amortized (meta-learned) | one forward pass; node-by-node decoder with an exact density over (order, graph) | `src/omen` (JAX) |
| BCNP | amortized (meta-learned) | one forward pass; a sampled permutation masks independently sampled edges | **PyTorch, external**: [Anish144/CausalStructureNeuralProcess](https://github.com/Anish144/CausalStructureNeuralProcess) at commit `4dd32a9` |
| AVICI | amortized (meta-learned) | one forward pass; independent edge probabilities, cyclic draws discarded | `other_algorithms/codes_jax/avici` (JAX, upstream [larslorch/avici](https://github.com/larslorch/avici) at commit `40fb30d`) and `paper_results_reproduce/avici_bench` |
| SVI-DAG | fitted per dataset | variational inference with a normalizing flow and SVGD | `other_algorithms/codes_jax/svidag` (JAX) |
| BayesDAG | fitted per dataset | SG-MCMC with variational inference | `other_algorithms/codes_jax/bayesdag` (JAX port) |
| DDS (VI-DP-DAG) | fitted per dataset | variational inference with differentiable DAG sampling | `other_algorithms/codes_jax/vi-dp-dag` (JAX port) |
| BCD Nets | fitted per dataset | variational inference over permutations and weights | `other_algorithms/codes_jax/bcd` (JAX) |
| DiBS | fitted per dataset | SVGD over latent graph embeddings | `other_algorithms/codes_jax/dibs` (JAX) |

All eight methods run through one harness, [`paper_results_reproduce/fair/`](./paper_results_reproduce/fair): each adapter standardizes the data, returns 1,000 binary graph samples with a declared adjacency convention, and one scorer (`fair/score.py`) evaluates all of them against the same reference graph. [`fair/FAIRNESS.md`](./paper_results_reproduce/fair/FAIRNESS.md) is the protocol: data splits, hyperparameter selection, the prior information each method is given, time limits and reruns. BCNP runs in its own interpreter through `paper_results_reproduce/case_4/baselines/bcnp_wrapper.py`; [`bcnp/ADAPTATIONS.md`](./paper_results_reproduce/bcnp/ADAPTATIONS.md) lists every difference from its paper and code. AVICI, BCNP and OMEN are meta-trained on the same simulated datasets with the same batch size and number of steps; AVICI keeps its own architecture, optimizer and acyclicity penalty (`fair/FAIRNESS.md`, section 8).

## 📈 Metrics

All metrics are computed from 1,000 posterior graph samples per dataset.

- **Agreement with the exact posterior** (enumerable benchmark, 5 variables): total variation between the sampled distribution and the exact posterior over all 29,281 DAGs, at the DAG level and at the level of Markov equivalence classes (MEC).
- **Edge probabilities**: Brier score, AUROC and edge log-probability of the posterior edge marginals against the reference graph.
- **Sampled graphs**: expected structural Hamming distance (E-SHD) and expected F1 score (E-F1).

Linear-Gaussian conditions are scored at the CPDAG level, because only the equivalence class is identifiable; nonlinear conditions, the Gumbel-noise condition, the Sachs data and the SynTReN data are scored at the DAG level.

## 📂 Data Availability

Every dataset of the paper is generated from seeds or shipped in this repository, except the SynTReN data, which `paper_results_reproduce/scripts/fetch_syntren.sh` downloads at a pinned commit and checks by SHA-256.

### Datasets

| Experiment | Dataset | Variables / Edges | Sample sizes | Datasets | Generator |
|------------|---------|-------------------|--------------|----------|-----------|
| Enumerable benchmark | linear-Gaussian model with a conjugate prior | m = 5, edge probability 0.3 | 20, 100 | 50 per sample size | `omen.exact_benchmark` |
| In-distribution | linear-Gaussian and nonlinear, Erdős–Rényi | m = 25, s = 40 | 10, 32, 100, 316, 1000, 3162, 10,000 | 5 per cell | `paper_results_reproduce/fair/cells.py` |
| Distribution shift | scale-free graphs, dense graphs, GP mechanisms, Gumbel noise, nonlinear data for linear models, m = 50 | m = 25 (one condition m = 50) | 100, 1000 | 5 per cell | `paper_results_reproduce/fair/cells.py` |
| Real data | Sachs protein signaling | m = 11 | 10 random row partitions of 7,466 rows; 8 for evaluation, 2 for tuning | 8 | `paper_results_reproduce/case_4/common.py` |
| Semi-synthetic data | SynTReN gene expression (the datasets BCNP reports) | m = 20, 19 to 34 edges | 500 | 10, all for evaluation | `paper_results_reproduce/fair/cells.py` |
| Meta-training | two corpora of 500,000 datasets (linear, nonlinear) | m = 25, 25 to 50 edges | 1,000 stored; 10 to 1,000 used per batch | — | `omen.corpus` |

Test datasets and training corpora use separate seed namespaces, so no test graph or dataset is shared with meta-training.

### Original Dataset Sources

- **Sachs.** The benchmark loads the 7,466-row dataset bundled with the [`cdt`](https://github.com/FenTechSolutions/CausalDiscoveryToolbox) package, whose consensus network is the reference graph. The file in `data/sachs/` is the 853-row observational subset, used here as example input. The data are from Sachs et al., "Causal protein-signaling networks derived from multiparameter single-cell data", *Science* 308 (2005).
- **SynTReN.** The ten datasets of Lachapelle et al., "Gradient-based neural DAG learning", *ICLR* (2020), generated with SynTReN (Van den Bulcke et al., *BMC Bioinformatics* 7, 2006), from `data/syntren_p20.zip` of [GraN-DAG](https://github.com/kurowasan/GraN-DAG) (MIT license) at commit `d86ab59`.
- **Synthetic data.** Graphs and mechanisms come from the simulator in `src/omen/simulator.py`.

## 🔁 Reproducing the Paper

[`paper_results_reproduce/README.md`](./paper_results_reproduce/README.md) is the step-by-step guide. It starts with a table that maps every table and figure of the paper to the command that regenerates it, and has three levels:

| level | what you rerun | needs | cost |
|---|---|---|---|
| **A** | tables and figures from the stored per-replicate results | this repository | 20 to 45 s on CPU |
| **B** | every benchmark replicate, from the released checkpoints | `omen-paper-checkpoints.tar` and `omen-paper-avici-checkpoints.tar` (release assets of the repository), a Slurm cluster with GPUs, the BCNP code | GPU and CPU days |
| **C** | the training corpora and the meta-training of every model, then B | a Slurm cluster with GPUs | several more GPU days |

### Level A

```bash
(cd paper_results_reproduce/results && sha256sum -c SHA256SUMS)       # check the archive
source paper_results_reproduce/env.sh                                 # sets OMEN_WORK (default: <repo>/work)
mkdir -p "$OMEN_WORK" && tar xzf paper_results_reproduce/results/omen-paper-results.tar.gz -C "$OMEN_WORK"
(cd "$OMEN_WORK" && sha256sum -c --quiet SHA256SUMS-results.txt)      # check every extracted file
bash paper_results_reproduce/scripts/make_paper_outputs.sh            # tables and figures
```

Run these in the activated environment. If `python3` on your `PATH` is not the environment's interpreter, `export OMEN_PY="$(which python)"` before sourcing `env.sh`.

### What you should get

17 `.tex` files in `$OMEN_WORK/paper/tables/` and three figures in `$OMEN_WORK/paper/figures/` (`exact_benchmark`, `results_p25_linear`, `results_p25_nonlinear`, each as `.pdf` and `.png` with its data and plot script). Numbers to check against the paper:

| Result | OMEN | Reference |
|---|---|---|
| Total variation to the exact posterior, 5 variables, N = 100 | 0.336 | BCNP 0.568; AVICI 0.606; Monte Carlo floor 0.044 |
| Brier score, nonlinear data, 25 variables, N = 1000 | 0.030 | AVICI 0.037; BayesDAG 0.040; BCNP 0.052 |
| Brier score, linear-Gaussian data, 25 variables, N = 1000 | 0.047 | SVI-DAG 0.036; AVICI 0.047 |
| Sachs data, AUROC | 0.639 ± 0.008 | AVICI 0.719 ± 0.015; DiBS 0.551 |
| Wall time for 1,000 samples, 25 variables, N = 1000, one L40S GPU | 25 s | per-dataset methods 22 s to 1,240 s; AVICI 8 s; BCNP 4 s to 13 s |

### Reproducibility

- **Seeds.** Every test dataset, every training shard and every per-replicate seed is a hash of fixed strings, so a rerun draws the same data.
- **Stored results are pinned.** The index files record the SHA-256 of every replicate file, and the aggregation stops if one does not match.
- **Level A is exact.** It gives the paper's numbers on any machine with the pinned environment.
- **Levels B and C are not bit-exact.** GPU kernels are not deterministic, and each meta-learner was trained once. The guide says how large the differences were in a check.
- **Not generated by any script:** the LaTeX styling of the paper's tables, its property table, its hyperparameter table and its three schematics.

## ⚙️ Hyperparameters

**OMEN.** The network and training settings of the two released models are in `checkpoints/<model>/config.json`:

| setting | value |
|---|---|
| attention width, heads, feed-forward width | 512, 8, 1024 |
| encoder layers, decoder blocks | 4, 4 |
| parent-set mixture components | 4 |
| batch size, steps | 32, 31,250 |
| optimizer | AdamW, learning rate 1e-4, weight decay 1e-5, 10% linear warm-up, gradient clipping at 1.0 |
| observations per batch | uniform on 10 to 1,000 |
| activation precision | bfloat16 |

**Baselines.** Each per-dataset baseline has a small grid of configurations, listed in [`fair/FAIRNESS.md`](./paper_results_reproduce/fair/FAIRNESS.md) (section 8). One configuration per method and model class was selected on tuning datasets; the selection is frozen in [`paper_results_reproduce/config/selected_configs_p25.json`](./paper_results_reproduce/config/selected_configs_p25.json). SVI-DAG starts from the profiles in [`profiles/`](./profiles/README.md). AVICI and BCNP run a single configuration; AVICI's training settings are recorded in each model's `kwargs.json`.

## 🖥️ Running on a Slurm Cluster

Levels B and C run as Slurm jobs. The job scripts in `paper_results_reproduce/slurm/` name no partition and ask only for a generic GPU.

**1. Paths.** `source paper_results_reproduce/env.sh` sets the workspace (`OMEN_WORK`, which must be on a file system the compute nodes see) and the interpreters.

**2. Site options.** For a job you submit by hand, pass them on the command line:

```bash
sbatch -p <partition> paper_results_reproduce/slurm/pytest_cpu.sbatch "$OMEN_WORK/logs/pytest.xml" -m "not slow"
```

The drivers that submit many jobs read their `sbatch` options from `OMEN_SBATCH_*` variables. Their defaults are the partitions and GPU types of the cluster the paper ran on; set your own in `paper_results_reproduce/local.env`.

**3. Submit.** The guide lists the commands in order, with a [table of the variables](./paper_results_reproduce/README.md#b3-cluster-settings) and an example `local.env`.

## 🧪 Testing

```bash
pytest -q -m "not slow"                       # the whole suite without the slow tests
pytest -q tests/test_omen.py                  # OMEN, with the three slow tests that read the weights
pytest -q paper_results_reproduce/fair/tests/test_fair_smoke.py -m slow -k "not BCD"   # the baselines' real libraries
```

`pytest -q -m "not slow"` covers `omen`, the SVI-DAG baseline, the scorer, the benchmark harness and AVICI's model code (`tests/`, `paper_results_reproduce/fair/tests/`, `paper_results_reproduce/avici_bench/tests/` and `other_algorithms/codes_jax/svidag/tests/`). Under Python 3.11 on 8 CPU cores it takes 11 to 20 minutes, depending on the node, and gives **490 passed, 14 skipped, 13 deselected** in a workspace that holds only the results archive (tests that need the SynTReN data, the BCNP environment or a local corpus are skipped when these are absent).

- **The skipped tests**: the SynTReN tests, which need the data that `paper_results_reproduce/scripts/fetch_syntren.sh` downloads; a BCNP test, which needs the BCNP environment; a comparison of `floatsum` with the built-in `sum()`, which needs Python 3.12; and a test that regenerates rows of a training corpus, which needs a pilot corpus named `linear_p25_pilot` under `$OMEN_SCRATCH/corpora/`. No command of the reproduction guide writes that corpus, so this test is skipped unless you have it.
- **The 13 slow tests**: three read the 79 MB weight files and pass on CPU; nine run the adapters with the baselines' real libraries (`paper_results_reproduce/fair/tests/test_fair_smoke.py`), of which the eight without BCD Nets pass in 3 to 5 minutes on CPU and the BCD Nets case did not finish within 60 minutes on CPU; one runs BCNP's convention check and needs `BCNP_PYTHON` and `BCNP_REPO`.

## 📝 Citation

If you use this code or the trained models, please cite [the paper](https://arxiv.org/abs/2612.31767):

```bibtex
@misc{zinage2026omen,
  title         = {OMEN: An Order-Modular Approach to Meta-Learned Bayesian
                   Causal Discovery},
  author        = {Zinage, Shrenik and Yu, Rosen Ting-Ying and Ahmed, Faez},
  year          = {2026},
  eprint        = {2612.31767},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.31767}
}
```

## 📄 License

This project is licensed under the Apache License 2.0; see the [LICENSE](LICENSE) file for details.

The baselines under `other_algorithms/codes_jax/` are third-party code and are **not** covered by that license. AVICI, BayesDAG and DiBS carry their upstream MIT license files. Upstream BCD Nets and DDS ship no license file; see the README in each directory and [`other_algorithms/codes_jax/README.md`](./other_algorithms/codes_jax/README.md). BCNP (MIT License) is not distributed here.

`data/sachs/sachs.data.txt` is third-party data (Sachs et al., 2005) and is likewise not covered by the Apache license.
