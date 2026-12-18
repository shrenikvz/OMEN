# Reproducing the OMEN Paper

This guide tells you how to regenerate every table and figure of **"OMEN: An Order-Modular Approach to Meta-Learned Bayesian Causal Discovery"** that is computed from results. It has three levels, and you can stop after any of them:

| level | what you rerun | what you need | cost | expected agreement |
|---|---|---|---|---|
| [**A**](#-level-a-tables-and-figures-from-the-stored-results) | aggregation, paired analysis, tables, figures | this repository and its Python environment | 20 to 45 s on 8 CPU cores, no GPU | identical numbers |
| [**B**](#-level-b-rerun-the-benchmark-from-the-released-checkpoints) | every benchmark replicate, from the released checkpoints, on the same seeded datasets | `omen-paper-checkpoints.tar` and `omen-paper-avici-checkpoints.tar`, a Slurm cluster with GPUs, the BCNP code | GPU and CPU days | same datasets and settings; CPU parts match, GPU parts can differ in the last digits |
| [**C**](#-level-c-regenerate-the-corpora-and-retrain-everything) | the training corpora, the meta-training of OMEN, its ablations, BCNP and AVICI, then level B | a Slurm cluster with GPUs | several more GPU days | close, **not** identical: each model was trained once |

Every command below is run from the repository root unless it says otherwise. All commands were checked against the scripts they call; [What was run for this guide](#what-was-run-for-this-guide) says which ones were executed.

**Notation.** The paper writes `m` for the number of variables and `N` for the number of samples, and this guide does the same. The code and the stored files use older keys, which are kept because they are part of file names and result records: `p25` in a condition key means m = 25, `n100` in a path means N = 100, and `d` in array shapes is the number of variables.

## 🧭 Map of the Paper's Tables and Figures

After level A, tables are in `$OMEN_WORK/paper/tables/` and figures in `$OMEN_WORK/paper/figures/`. One command writes all of them:

```bash
bash paper_results_reproduce/scripts/make_paper_outputs.sh
```

The last column names the step of that command that writes the item; the [single-item commands](#single-item-commands) are listed after level A. Stored inputs are relative to `$OMEN_WORK`.

| Paper item (LaTeX label) | Section of the paper | Output file | Stored input | Written by |
|---|---|---|---|---|
| Figure: total variation to the exact posterior (`fig:exact`) | Accuracy to an Exact Posterior | `figures/exact_benchmark.pdf` | `results/exact/final/*_n{20,100}.json` | `make_exact_figure.sh final` |
| Figure: nonlinear ER data, m = 25 (`fig:nonlinear`) | In-Distribution Synthetic Data | `figures/results_p25_nonlinear.pdf` | `results/analysis/final_p25_with_bcnp_avici.json` | `make_results_figure.sh … p25_nonlinear` |
| Figure: linear ER data, m = 25 (`fig:linear`) | In-Distribution Synthetic Data | `figures/results_p25_linear.pdf` | same | `make_results_figure.sh … p25_linear` |
| Table: Brier score under shift, N = 1000 (`tab:shift`) | Distribution Shift | `tables/shift.tex` | same; for the "Empty graph" row `results/analysis/reference_rows.json` | `make_tables.py --kind shift --extra-rows` |
| Table: Sachs data (`tab:sachs`) | Real Data | `tables/sachs.tex` | same, plus `results/analysis/sachs_empty_graph.json` | `make_tables.py --kind sachs` |
| Table: SynTReN data (`tab:syntren`), and the edge counts and per-dataset comparison with BCNP in the text next to it | Appendix, Dataset Selection | `tables/syntren.tex`, `results/analysis/syntren_text_numbers.json` | `results/bench/final/*/syntren/nsplit/cfg*/rep*.json` | `syntren_table.py` |
| Table: ablations, variant minus OMEN (`tab:ablation-p25`) | Ablation Studies | `tables/ablations.tex` | `results/analysis/paired_p25.json` | `make_tables.py --kind ablation_paired` |
| Table: wall time per dataset (`tab:cost`) | Inference Cost | `tables/cost.tex` | `results/analysis/cost_summary.json` | `make_tables.py --kind cost` |
| Ten tables of full results (`tab:full-lin-er-p25`, `tab:full-nl-er-p25`, `tab:full-lin-sf-p25`, `tab:full-nl-sf-p25`, `tab:full-lin-dense-p25`, `tab:full-nl-dense-p25`, `tab:full-gp-er-p25`, `tab:full-nl-on-lin-p25`, `tab:full-lin-gumbel-p25`, `tab:full-lin-er-p50-from25`) | Appendix, Full Results | `tables/full_<condition>.tex` | `results/analysis/final_p25_with_bcnp_avici.json`; for the DiBS row at N = 10,000 of `full_nl_er_p25.tex` also `results/pilot/dibs_beta_scaled/nl_er_p25_n10000/` | `make_tables.py --kind condition` |
| Table 1: properties of amortized methods (`tab:comparison`) | Related Works | — | — | written by hand; no numbers |
| Table: network sizes and training settings (`tab:hyper`) | Appendix, Detailed Model Specifications | — | [`checkpoints/linear_p25/config.json`](../checkpoints/linear_p25/config.json) | written by hand from the configuration files |
| Figures: encoder, decoder, training step (`fig:encoder`, `fig:decoder`, `fig:training`) | Our Approach; Appendix | — | — | schematics drawn by hand |

**What no script reproduces.**

- **The LaTeX styling of the paper's tables.** The paper's table files were formatted by hand from the generated ones: captions, panel headings, orange bold for the best entry and an underline for the second best. `make_tables.py` writes plain `tabular` files with the same numbers and bolds the best entry only. The generated `sachs.tex` and `full_<condition>.tex` files also have a "scored" column (replicates scored out of replicates run), and `sachs.tex` an "empty graph" row, that the paper does not print. `bcnp_paired.tex`, `avici_marginals.tex` (AVICI's edge marginals before the acyclicity conditioning, and its rate of acyclic draws) and `avici_exact.tex` (both AVICI models on the enumerable benchmark) are written too; the paper does not print them.
- **One row was entered by hand in the paper:** DiBS at N = 10,000 in `tab:full-nl-er-p25`. Its numbers are regenerated by a documented command, see [The DiBS row at N = 10,000](#the-dibs-row-at-n--10000).
- **Table 1, the hyperparameter table and the three schematics** hold no computed results.
- **The run times of ProDAG** in the appendix on baseline selection (1.5 and 4.1 hours for the five linear datasets of one sample size). ProDAG was removed from the benchmark before its final results were examined; its code and its runs are not in this repository, and no reported result depends on it.
- **Numbers cited from other papers** (the AUROC values of CSIvA and AVICI in the benchmark of BCNP).

### Condition keys

A *condition* is one data-generating setting. Its key appears in file names, result paths and table names.

| key | in the paper's terms | m | edges s | sample sizes N | scored at |
|---|---|---|---|---|---|
| `lin_er_p25` | linear-Gaussian, Erdős–Rényi (ER); in-distribution | 25 | 40 | 10, 32, 100, 316, 1000, 3162, 10,000 | CPDAG |
| `nl_er_p25` | nonlinear, ER; in-distribution | 25 | 40 | same seven | DAG |
| `lin_sf_p25` | shift: linear, scale-free (SF) graphs | 25 | 47 | 100, 1000 | CPDAG |
| `nl_sf_p25` | shift: nonlinear, SF graphs | 25 | 47 | 100, 1000 | DAG |
| `lin_dense_p25` | shift: linear, dense graphs (3m edges) | 25 | 75 | 100, 1000 | CPDAG |
| `nl_dense_p25` | shift: nonlinear, dense graphs | 25 | 75 | 100, 1000 | DAG |
| `gp_er_p25` | shift: Gaussian-process (GP) mechanisms, given to the nonlinear models | 25 | 40 | 100, 1000 | DAG |
| `nl_on_lin_p25` | shift: nonlinear data given to the linear models ("Nonlin. Data") | 25 | 40 | 100, 1000 | DAG |
| `lin_gumbel_p25` | shift: linear mechanisms with Gumbel noise | 25 | 40 | 100, 1000 | DAG |
| `lin_er_p50_from25` | shift: linear ER data with m = 50, given to the models of m = 25; BCNP cannot run it | 50 | 80 | 100, 1000 | CPDAG |
| `sachs` | the Sachs protein data, 11 variables, 8 evaluation partitions | 11 | — | — | DAG |
| `syntren` | the SynTReN gene expression data of Lachapelle et al. (2019), 20 genes, 500 samples, datasets 1-10 (D-030) | 20 | 19 to 34 | 500 | DAG |

The SF graphs grow by preferential attachment with two edges per added node, which gives 47 edges at m = 25 (the `true_edges` of every stored replicate), whatever number of edges the condition registers in `fair/cells.py`.

Each synthetic cell has five datasets (replicates 0 to 4). Configurations are chosen per *group*: `lin_p25` (conditions run with the linear models), `nl_p25` (the nonlinear models) and `sachs`; `syntren` is a shift condition of `nl_p25` and is not tuned on. Method keys are `omen`, `bcnp`, `avici`, `svidag`, `bayesdag`, `dds`, `bcd` (BCD Nets) and `dibs`; the ablations are `omen_abl_pl`, `omen_abl_oi`, `omen_abl_k1` and `omen_abl_marginal`.

## 🔧 Setup

**1. The Python environment.** Install it as the Installation section of the [repository README](../README.md) says (`bash setup_env.sh`, then `conda activate omen`). Level A needs nothing else.

**2. Paths.** Source [`env.sh`](env.sh) once per shell, before any script of this directory:

```bash
conda activate omen                          # the environment of the repository README
export OMEN_PY="$(which python)"             # the interpreter the scripts will call
source paper_results_reproduce/env.sh
```

`env.sh` takes each setting from the environment, else from `paper_results_reproduce/local.env` (`KEY=VALUE` lines with absolute paths; the file is not tracked by git), else from its default:

| variable | default | holds |
|---|---|---|
| `OMEN_WORK` | `<repo>/work` | the workspace: everything the pipeline reads and writes (`results/`, `benchmark/`, `paper/`, `logs/`, `envs/`) |
| `OMEN_SCRATCH` | `$OMEN_WORK/scratch` | large files that can be regenerated: `corpora/`, `bcnp_work/`, `jax_cache/` |
| `OMEN_PY` | `$OMEN_WORK/envs/omen-jax/bin/python` if it exists, else `python3` | interpreter of the JAX environment |
| `OMEN_LOGS` | `$OMEN_WORK/logs` | Slurm job output (through `SBATCH_OUTPUT`) |
| `BCNP_PYTHON` | `$OMEN_WORK/envs/bcnp-torch/bin/python` | interpreter of the BCNP environment (levels B and C) |
| `BCNP_REPO` | `<repo>/external/CausalStructureNeuralProcess` | the BCNP checkout (levels B and C) |
| `BCNP_WORK` | `$OMEN_SCRATCH/bcnp_work` | BCNP data and models (level C) |

`env.sh` also sets `PYTHONPATH` to `$OMEN_REPO/src:$OMEN_REPO/paper_results_reproduce` and creates `$OMEN_LOGS`. `work/` is ignored by git. On a cluster, `OMEN_WORK` must be on a file system that the compute nodes see.

## 📊 Level A: Tables and Figures from the Stored Results

The stored results ship in this repository as [`results/omen-paper-results.tar.gz`](results/README.md) (3.5 MiB; 25 MB extracted): one file per benchmark replicate (the SynTReN replicates included), the index files that pin each of them by SHA-256, the hyperparameter-search replicates, the timing replicates, the enumerable benchmark and the summaries.

```bash
(cd paper_results_reproduce/results && sha256sum -c SHA256SUMS)       # 1. check the archive
source paper_results_reproduce/env.sh                                 # 2. paths (see Setup)
mkdir -p "$OMEN_WORK" && tar xzf paper_results_reproduce/results/omen-paper-results.tar.gz -C "$OMEN_WORK"   # 3. extract
(cd "$OMEN_WORK" && sha256sum -c --quiet SHA256SUMS-results.txt)      # 4. check every extracted file (prints nothing when all match)
bash paper_results_reproduce/scripts/make_paper_outputs.sh            # 5. summaries, tables, figures
```

Step 5 takes 20 to 45 seconds on 8 CPU cores. It runs no model and uses no number typed by hand:

1. `aggregate.py` reads the index files, checks the SHA-256 of every replicate file, and writes the summaries of the four final runs. A replicate that was run again takes its status from the latest run; the order of the runs is read from the index file names (first run, then `_retry` or `_infra`, then `_oom`), not from file modification times, which an archive or a copy does not keep.
2. `merge_summaries.py`, `analysis_paired_p25.py`, `cost_summary.py`, `empty_graph_reference.py` and `avici_raw_metrics.py` write the merged summary, the paired differences, the cost summary, the Sachs reference row and AVICI's metrics before its acyclicity conditioning.
3. `make_tables.py` writes 15 `.tex` files, `avici_marginals_table.py` one more, and `syntren_table.py` writes `syntren.tex` and the numbers the paper's text quotes with it.
4. `make_results_figure.sh` and `make_exact_figure.sh` write the three figures; `make_exact_figure.sh` also writes `avici_exact.tex`.

### What you should get

**Files.** 18 tables and 12 figure files:

```
$OMEN_WORK/paper/tables/    shift.tex  sachs.tex  syntren.tex  cost.tex  ablations.tex  bcnp_paired.tex
                            avici_marginals.tex  avici_exact.tex
                            full_lin_er_p25.tex  full_nl_er_p25.tex  full_lin_sf_p25.tex  full_nl_sf_p25.tex
                            full_lin_dense_p25.tex  full_nl_dense_p25.tex  full_gp_er_p25.tex
                            full_nl_on_lin_p25.tex  full_lin_gumbel_p25.tex  full_lin_er_p50_from25.tex
$OMEN_WORK/paper/figures/   exact_benchmark.{pdf,png,data.json,plot.py}
                            results_p25_linear.{pdf,png,data.json,plot.py}
                            results_p25_nonlinear.{pdf,png,data.json,plot.py}
```

Each figure comes with its data (`.data.json`) and the matplotlib script that drew it (`.plot.py`).

**Summaries** under `$OMEN_WORK/results/analysis/` (rewritten with the same bytes as the extracted ones, so the check of step 4 still passes afterwards):

| file | content | expected |
|---|---|---|
| `final_p25_summary.json` | OMEN and the five per-dataset baselines | 186 cells; 943 scored and 5 failed of 948 replicates |
| `final_p25bcnp_summary.json` | BCNP on the same datasets | 29 cells; 148 replicates scored |
| `final_p25avici_summary.json` | AVICI on the same datasets | 31 cells; 158 replicates scored |
| `final_abl_p25_summary.json` | the four ablations on `lin_er_p25` | 28 cells; 140 replicates scored |
| `final_p25_with_bcnp_avici.json` | the first three merged; the input of the tables and figures | 246 cells; 1,249 scored and 5 failed of 1,254 |
| `paired_p25.json` | BCNP and the ablations minus OMEN, dataset by dataset | — |
| `cost_summary.json` | wall time of the timing runs | 16 rows |
| `sachs_empty_graph.json` | scores of the empty graph on Sachs | — |
| `avici_raw_metrics.json` | AVICI's marginals before the acyclicity conditioning, and its rate of acyclic draws | 31 cells |
| `dibs_beta10_nl_er_p25_n10000.json` | the DiBS rerun | 5 replicates |
| `pl_chain_gap.json` | the [Plackett–Luce gap](#plackettluce-gap); stored only, step 5 does not rewrite it | DAG-level gap 0.2648 |
| `reference_rows.json` | scores of the empty graph (and of graphs drawn from the simulator's prior) on every final cell; stored only, [B8](#b8-reference-rows-and-computations-that-the-paper-does-not-print) recomputes it | 64 cells |
| `syntren_text_numbers.json` | mean number of edges of the SynTReN graphs and of each method's samples, and the number of datasets on which OMEN is better than BCNP; written by step 5, not in the archive | true graphs 23.5 edges; OMEN 39.2, AVICI 17.6 |

The 5 failed replicates are DiBS on nonlinear data at N = 10,000 (see [below](#the-dibs-row-at-n--10000)).

**Headline numbers.** Compare these with what you generated:

| Paper claim | Where to look | Expected |
|---|---|---|
| Total variation to the exact posterior over DAGs, m = 5 | `results/exact/final/summary.json` | OMEN 0.332 (N = 20) and 0.336 (N = 100); BCNP 0.515 and 0.568; AVICI 0.472 and 0.606 (raw input, `avici_raw`; the standardized-input model gives 0.635 and 0.740); Monte Carlo floor 0.091 and 0.044 |
| Total variation of the ablations at N = 100, m = 5 | `results/exact/final/summary.json`, keys `abl_marginal_n100`, `abl_oi_n100`, `abl_pl_n100`, `abl_k1_n100` | BCNP training loss 0.870; order-independent edges 0.434; Plackett–Luce order 0.400; one component 0.371 |
| Absolute error of the edge marginals and AVICI's mass on cyclic graphs, m = 5 | `paper/tables/avici_exact.tex` (`edge_mae` in the same summary) | error at N = 20 and 100: OMEN 0.038 and 0.043, BCNP 0.083 and 0.092, AVICI 0.049 and 0.067; cyclic mass of AVICI 0.187 and 0.243 |
| Brier score at N = 1000, OMEN row | `paper/tables/shift.tex` | linear ER 0.047, SF 0.053, dense 0.100, Gumbel 0.043, m = 50 0.034, nonlinear data 0.051; nonlinear ER 0.030, SF 0.038, dense 0.075, GP 0.041 |
| Brier score at N = 1000, AVICI row | `paper/tables/shift.tex` | linear ER 0.047, SF 0.054, dense 0.101, Gumbel 0.043, m = 50 0.031, nonlinear data 0.053; nonlinear ER 0.037, SF 0.049, dense 0.087, GP 0.045 |
| Brier score at N = 1000, "Empty graph" row | `paper/tables/shift.tex` | linear ER 0.077, SF 0.085, dense 0.130, Gumbel 0.067, m = 50 0.037, nonlinear data 0.067; nonlinear ER 0.067, SF 0.078, dense 0.125, GP 0.067 |
| SynTReN | `paper/tables/syntren.tex`, `results/analysis/syntren_text_numbers.json` | AUROC: OMEN 0.802, BCNP 0.705, AVICI 0.805, SVI-DAG 0.809; Brier: AVICI 0.0528, OMEN 0.0550; OMEN better than BCNP on all ten datasets in Brier score, AUROC, expected F1 and edge log-probability; edges per sample: AVICI 17.6, OMEN 39.2, true graphs 23.5 |
| Sachs, AUROC | `paper/tables/sachs.tex` | AVICI 0.719 ± 0.015, the highest; OMEN 0.639 ± 0.008; DiBS 0.551 ± 0.016 |
| Ablation "BCNP training loss", change in Brier score | `paper/tables/ablations.tex` | +0.0181 ± 0.0021 |
| Wall time for 1000 samples, m = 25, N = 1000 | `paper/tables/cost.tex` | OMEN 25 s on both data classes; AVICI 8 s on both; BCNP 13 s and 4 s; DiBS 22 s and 590 s; the others 248 s to 1,240 s |
| DiBS at N = 10,000, nonlinear ER | `paper/tables/full_nl_er_p25.tex` | Brier 0.0457 ± 0.0013, E-SHD 54.1 ± 2.0, E-F1 0.292 ± 0.013, AUROC 0.915 ± 0.011, edge log-probability −94.1 ± 4.1 |

Two quick looks:

```bash
grep -E "OMEN|BCNP|AVICI" "$OMEN_WORK/paper/tables/shift.tex"
"$OMEN_PY" -c "
import json, os
methods = json.load(open(os.path.join(os.environ['OMEN_WORK'], 'results/exact/final/summary.json')))['methods']
for key in ('omen_full_n20', 'omen_full_n100', 'bcnp_n20', 'bcnp_n100', 'avici_raw_n20', 'avici_raw_n100', 'floor_n20', 'floor_n100'):
    print(key, round(methods[key]['sampled']['tv_dag']['mean'], 4))
"
```

The second prints `0.3319`, `0.3358`, `0.5147`, `0.5679`, `0.472`, `0.6059`, `0.0911` and `0.044`.

The numbers of the paper's 15 result tables (`OMEN/main.tex` in the paper repository) and of its two AVICI tables were compared with the generated tables: 2,829 printed numbers, no difference. The ± in the tables is the standard error over the datasets of a cell.

**Figures against the paper.** The data of all three figures are those of the paper, and all three have the paper's size. The enumerable-benchmark figure shows the raw-input AVICI model (`avici_raw`), the one that receives the data as OMEN does. The paper's source directory also holds eight figures of the shift conditions that the paper does not include; this repository does not draw them.

### The DiBS row at N = 10,000

In the benchmark, DiBS returned no acyclic graph on any of the five nonlinear ER datasets with N = 10,000. The summaries therefore keep these five replicates as failed, and the nonlinear figure has no DiBS point at N = 10,000.

The paper's table prints a row for that cell. It comes from a rerun of the same five datasets with the same seeds and one changed setting: the slope of DiBS's acyclicity penalty, `beta_linear = 10` in place of 1 ([`config/dibs_beta10_nl_er_p25.json`](config/dibs_beta10_nl_er_p25.json); every other setting is that of the selected configuration). The five rerun files are in the results bundle under `results/pilot/dibs_beta_scaled/nl_er_p25_n10000/`. When they are present, `make_paper_outputs.sh` summarizes them (`rerun_cell_summary.py`), puts the row into `full_nl_er_p25.tex` (`make_tables.py --replace-cells`) and says so in the first line of the table file. To rerun the five replicates themselves (level B):

```bash
bash paper_results_reproduce/scripts/run_dibs_beta_rerun.sh
```

### Single-item commands

Each command of the map can be run alone once the summaries exist. They are the lines of [`scripts/make_paper_outputs_p25.sh`](scripts/make_paper_outputs_p25.sh):

```bash
cd "$OMEN_WORK"
S="$OMEN_REPO/paper_results_reproduce/scripts"
M=results/analysis/final_p25_with_bcnp_avici.json

"$OMEN_PY" "$S/make_tables.py" --summary "$M" --kind shift --conditions 1000 --out paper/tables/shift.tex
"$OMEN_PY" "$S/make_tables.py" --summary "$M" --kind sachs --extra-rows results/analysis/sachs_empty_graph.json --out paper/tables/sachs.tex
"$OMEN_PY" "$S/make_tables.py" --summary "$M" --kind condition --condition lin_er_p25 --out paper/tables/full_lin_er_p25.tex
"$OMEN_PY" "$S/make_tables.py" --summary "$M" --kind condition --condition nl_er_p25 --replace-cells results/analysis/dibs_beta10_nl_er_p25_n10000.json --out paper/tables/full_nl_er_p25.tex
"$OMEN_PY" "$S/make_tables.py" --summary results/analysis/paired_p25.json --kind ablation_paired --out paper/tables/ablations.tex
"$OMEN_PY" "$S/make_tables.py" --summary results/analysis/cost_summary.json --kind cost --conditions lin_er_p25:1000 nl_er_p25:1000 --out paper/tables/cost.tex
"$OMEN_PY" "$S/avici_marginals_table.py" --metrics results/analysis/avici_raw_metrics.json --out paper/tables/avici_marginals.tex
"$OMEN_PY" "$S/avici_exact_table.py" --stage final --out paper/tables/avici_exact.tex

bash "$S/make_results_figure.sh" "$M" p25_linear          # paper/figures/results_p25_linear.{pdf,png}
bash "$S/make_results_figure.sh" "$M" p25_nonlinear       # paper/figures/results_p25_nonlinear.{pdf,png}
bash "$S/make_exact_figure.sh" final                      # paper/figures/exact_benchmark.{pdf,png}
```

For the other eight `full_<condition>.tex` tables, change `--condition` and `--out` in the third command.

### Hyperparameter selection from the stored search results

The search replicates are in the bundle, so the selection can be recomputed without rerunning the search:

```bash
"$OMEN_PY" -I paper_results_reproduce/scripts/select_configs.py --out "$OMEN_WORK/benchmark/selected_configs.json"
```

Its `selected` block equals [`config/selected_configs_p25.json`](config/selected_configs_p25.json), the selection every final run used.

## 🚀 Level B: Rerun the Benchmark from the Released Checkpoints

Level B runs every method on every dataset again. The datasets are generated from seeds, the hyperparameters are the frozen selection, and the meta-learners are the released checkpoints, so nothing is retrained and nothing is tuned.

> [!IMPORTANT]
>
> **Use an empty workspace for level B.** The drivers skip every replicate whose result file exists. In a workspace that holds the results bundle they would run nothing. Point `OMEN_WORK` at a new directory, and compare its tables with those of your level-A workspace at the end. Do this in a **new shell**: `env.sh` keeps the paths it derived from the first `OMEN_WORK` (B1).

**Cost.** The final run of OMEN and the five per-dataset baselines took about 27 hours on a shared cluster, with many jobs in parallel. Per dataset at m = 25 and N = 1000, the methods need between 4 seconds and 21 minutes on one GPU (the cost table), with a limit of 12 hours per replicate. Level B submits many array jobs.

### B1. Environments and the BCNP code

BCNP is PyTorch code that is not in this repository. It runs in its own interpreter and needs its own environment.

Start in a new shell. If you stay in a shell that already sourced `env.sh` for another workspace, first run `unset OMEN_SCRATCH OMEN_LOGS BCNP_PYTHON BCNP_WORK SBATCH_OUTPUT`: `env.sh` derives these from `OMEN_WORK` only when they are not set.

```bash
export OMEN_WORK=/shared/path/omen-work-b            # an empty directory the compute nodes see
source paper_results_reproduce/env.sh

# 1. The BCNP code, at the commit the paper used.  It must exist before the build: the BCNP environment installs it.
git clone https://github.com/Anish144/CausalStructureNeuralProcess external/CausalStructureNeuralProcess
git -C external/CausalStructureNeuralProcess checkout 4dd32a905b0192d58a056a92ce5784882a868ff7

# 2. Both environments, under $OMEN_WORK/envs (omen-jax: Python 3.11, JAX 0.5.0; bcnp-torch: Python 3.9, PyTorch 2.4.0)
sbatch -p <partition> paper_results_reproduce/slurm/build_envs.sbatch all
# or, without Slurm, on a machine with conda and internet access:
bash paper_results_reproduce/slurm/build_envs.sbatch all

export OMEN_PY="$OMEN_WORK/envs/omen-jax/bin/python"   # the environment just built
sbatch -p <gpu partition> paper_results_reproduce/slurm/gpu_env_check.sbatch    # both environments see the GPU
```

If conda comes from an environment module on your cluster, set `OMEN_CONDA_MODULE` to its name before `build_envs.sbatch`. The exact package sets of the paper's two environments are [`envs/omen-jax.freeze.txt`](envs/omen-jax.freeze.txt) and [`envs/bcnp-torch.freeze.txt`](envs/bcnp-torch.freeze.txt). The BCNP build pins the direct dependencies only and lets pip resolve the others; it writes the package set it installed to `$OMEN_WORK/envs/bcnp-torch.freeze.txt`, which you can compare with the paper's record. You can use the conda environment `omen` of the repository README in place of `omen-jax`: set `OMEN_PY` to its interpreter. [`bcnp/ADAPTATIONS.md`](bcnp/ADAPTATIONS.md) lists every difference between our use of BCNP and its paper and code.

### B2. The checkpoints

Download `omen-paper-checkpoints.tar` (1,481,820,160 bytes) and `omen-paper-avici-checkpoints.tar` (68,782,080 bytes) from the release page of the repository, <https://github.com/shrenikvz/OMEN/releases>, and extract both into the workspace:

```bash
echo "efcd6c4d80702f35da91a921e033c26d94691a4544ef385648a2c95578a14650  omen-paper-checkpoints.tar" | sha256sum -c
echo "6dc70850de885aec41b09405f5490db1f1cb89685a58558b4ecd490da39852bc  omen-paper-avici-checkpoints.tar" | sha256sum -c
tar xf omen-paper-checkpoints.tar -C "$OMEN_WORK"
tar xf omen-paper-avici-checkpoints.tar -C "$OMEN_WORK"
(cd "$OMEN_WORK/results/meta_train" && sha256sum -c --quiet SHA256SUMS)
(cd "$OMEN_WORK/results/meta_train/avici" && sha256sum -c --quiet SHA256SUMS)
```

Together they hold every model the paper evaluates, under `$OMEN_WORK/results/meta_train/`:

| directory | models |
|---|---|
| `omen_linear_p25/`, `omen_nonlinear_p25/` | OMEN at m = 25 (the same weights as [`checkpoints/`](../checkpoints/README.md)) |
| `abl_p25/{abl_pl,abl_oi,abl_k1,abl_marginal}/` | the four ablations at m = 25 |
| `exact/{omen_full,abl_pl,abl_oi,abl_k1,abl_marginal,abl_bcnp_like}/` | the six models of the enumerable benchmark (m = 5) |
| `bcnp/bcnp_shared_linear_p25_nps200/`, `bcnp/bcnp_shared_nonlinear_p25_nps200/` | BCNP at m = 25, trained on OMEN's corpora |
| `bcnp/bcnp_exact_p5_nps200/` | BCNP for the enumerable benchmark |
| `bcnp/bcnp_probabilistic_linear_20var_ER20_repro_NH8_NE4_ND4_DM512_DF1024_BS32_NPS200/` | BCNP trained in the setting of its own paper (the [reproduction check](#bcnp-reproduction-check)) |
| `avici/avici_linear_p25/`, `avici/avici_nonlinear_p25/` | AVICI at m = 25, trained on OMEN's corpora (second archive) |
| `avici/avici_exact_p5/`, `avici/avici_exact_p5_raw/` | AVICI for the enumerable benchmark, on standardized and on raw data (second archive) |

An AVICI model is `checkpoint_0031250.pkl` (the parameters only, as numpy arrays; the training checkpoint also held the optimizer state) and `kwargs.json` (the network, the training settings and whether the input is standardized), read by [`avici_bench/avici_core.py`](avici_bench/avici_core.py).

[`fair/checkpoints.json`](fair/checkpoints.json) maps each meta-learner and model class to these paths.

### B3. Cluster settings

The `.sbatch` files name no partition and ask only for a generic GPU (`--gres=gpu:1`) where they need one. For a job you submit by hand, give your site's options on the command line (`sbatch -p <partition> ...`) or set `SBATCH_PARTITION`.

The drivers that submit many jobs take their `sbatch` options from variables. The defaults are the settings of the cluster the paper ran on, and **will not work elsewhere**: export your own values, or put them in `paper_results_reproduce/local.env`.

| variable | default (the paper's cluster) | used for |
|---|---|---|
| `OMEN_SBATCH_H100` | `-p mit_preemptable --gres=gpu:h100:1 -t 14:00:00` | BCD Nets cells |
| `OMEN_SBATCH_L40S` | `-p mit_normal_gpu,mit_preemptable --gres=gpu:l40s:1 -t 06:00:00` | SVI-DAG, DiBS, OMEN, BCNP, AVICI and ablation cells |
| `OMEN_SBATCH_L40S_LONG` | `-p mit_preemptable --gres=gpu:l40s:1 -t 14:00:00` | reruns of lost L40S cells |
| `OMEN_SBATCH_CPU` | `-p mit_normal -c 8 -t 12:00:00` | BayesDAG and DDS cells |
| `OMEN_SBATCH_TIMING` | `-p mit_preemptable --gres=gpu:l40s:1 -t 14:00:00` | the timing run |
| `OMEN_SBATCH_TIMING_RETRY` | `-p mit_preemptable,mit_normal_gpu --gres=gpu:l40s:1 -t 06:00:00` | reruns of timing replicates |
| `OMEN_SBATCH_EXACT` | `-p mit_normal` | the enumerable benchmark (CPU) |
| `OMEN_SBATCH_DIBS_RERUN` | `-p mit_normal_gpu --gres=gpu:l40s:1 -t 06:00:00` | the DiBS rerun |
| `OMEN_SBATCH_BCNP` | `-p mit_normal_gpu -t 06:00:00 --gres=gpu:h200:1` | BCNP training (level C) |
| `OMEN_SBATCH_BCNP_P5` | `-p mit_normal_gpu -t 06:00:00 --gres=gpu:l40s:1` | BCNP training, m = 5 (level C) |

For example, on a cluster with one GPU partition `gpu` and one CPU partition `cpu`:

```bash
cat > paper_results_reproduce/local.env <<'EOF'
OMEN_SBATCH_H100=-p gpu --gres=gpu:1 -t 14:00:00
OMEN_SBATCH_L40S=-p gpu --gres=gpu:1 -t 06:00:00
OMEN_SBATCH_L40S_LONG=-p gpu --gres=gpu:1 -t 14:00:00
OMEN_SBATCH_CPU=-p cpu -c 8 -t 12:00:00
OMEN_SBATCH_TIMING=-p gpu --gres=gpu:1 -t 14:00:00
OMEN_SBATCH_TIMING_RETRY=-p gpu --gres=gpu:1 -t 06:00:00
OMEN_SBATCH_EXACT=-p cpu
OMEN_SBATCH_DIBS_RERUN=-p gpu --gres=gpu:1 -t 06:00:00
OMEN_SBATCH_BCNP=-p gpu --gres=gpu:1 -t 12:00:00
OMEN_SBATCH_BCNP_P5=-p gpu --gres=gpu:1 -t 12:00:00
EOF
```

Keep one GPU type for all cells of a method, as the paper did. The drivers wait for their jobs (with `slurm/wait_job.sh`), so start each of them from a shell that stays alive: a terminal multiplexer, or a long CPU job.

### B4. The enumerable benchmark (m = 5)

```bash
bash paper_results_reproduce/scripts/run_exact_array.sh final 50 "$OMEN_WORK/results/meta_train/bcnp/bcnp_exact_p5_nps200"
sbatch -p <partition> paper_results_reproduce/slurm/avici_exact_eval.sbatch "$OMEN_WORK/results/meta_train/avici/avici_exact_p5" final avici
sbatch -p <partition> paper_results_reproduce/slurm/avici_exact_eval.sbatch "$OMEN_WORK/results/meta_train/avici/avici_exact_p5_raw" final avici_raw
bash paper_results_reproduce/scripts/make_exact_figure.sh final       # after the three jobs have finished
```

The first command submits a CPU array of 16 tasks: the six OMEN models, the Monte Carlo floor and BCNP, each at N = 20 and N = 100, with 50 datasets and 20,000 graph samples per dataset. The next two run the two AVICI models on the same datasets, on CPU (`avici_bench/exact_avici.py`): each draws from its factorized posterior over graphs, discards the cyclic draws until 20,000 DAGs remain, and also records the probability it puts on cyclic graphs. All three write `$OMEN_WORK/results/exact/final/`. This benchmark runs on CPU, so its numbers should match the stored ones.

### B5. The benchmark at m = 25, the shifts and Sachs

Four final runs use the same datasets: OMEN with the five per-dataset baselines, BCNP, AVICI, and the ablations.

```bash
cd "$OMEN_WORK"
S="$OMEN_REPO/paper_results_reproduce/scripts"
CONDS="gp_er_p25 lin_dense_p25 lin_er_p25 lin_er_p50_from25 lin_gumbel_p25 lin_sf_p25 nl_dense_p25 nl_er_p25 nl_on_lin_p25 nl_sf_p25 sachs"
CONDS_BCNP="gp_er_p25 lin_dense_p25 lin_er_p25 lin_gumbel_p25 lin_sf_p25 nl_dense_p25 nl_er_p25 nl_on_lin_p25 nl_sf_p25 sachs"

# 1. Cell lists from the frozen selection: benchmark/cell_lists/final_<method>.txt
"$OMEN_PY" -I "$S/make_cell_lists.py" final --selected "$OMEN_REPO/paper_results_reproduce/config/selected_configs_p25.json"

# 2. OMEN and the five per-dataset baselines
"$OMEN_PY" "$S/pack_cells.py" --lists "benchmark/cell_lists/final_*.txt" --conditions $CONDS \
    --methods omen bayesdag bcd dds dibs svidag --out-prefix benchmark/cell_lists/packed_final_p25
bash "$S/run_final_group.sh" p25 benchmark/cell_lists/packed_final_p25

# 3. BCNP (it cannot run the m = 50 condition)
"$OMEN_PY" "$S/pack_cells.py" --lists "benchmark/cell_lists/final_*.txt" --conditions $CONDS_BCNP \
    --methods bcnp --out-prefix benchmark/cell_lists/packed_final_p25bcnp
bash "$S/run_final_group.sh" p25bcnp benchmark/cell_lists/packed_final_p25bcnp

# 4. AVICI (it accepts any number of variables, so it runs the m = 50 condition with the m = 25 model)
"$OMEN_PY" "$S/pack_cells.py" --lists "benchmark/cell_lists/final_*.txt" --conditions $CONDS \
    --methods avici --out-prefix benchmark/cell_lists/packed_final_p25avici
bash "$S/run_final_group.sh" p25avici benchmark/cell_lists/packed_final_p25avici

# 5. The four ablations on lin_er_p25: writes benchmark/cell_lists/packed_final_abl_p25_amortized.txt
"$OMEN_PY" -I "$S/make_cell_lists.py" ablation
bash "$S/run_final_group.sh" abl_p25 benchmark/cell_lists/packed_final_abl_p25

# 6. SynTReN (D-030): fetch the ten datasets, then all eight methods with the nl_p25 selection
bash "$S/fetch_syntren.sh"
"$OMEN_PY" "$S/pack_cells.py" --lists "benchmark/cell_lists/final_*.txt" --conditions syntren \
    --amortized-per-line 1 --out-prefix benchmark/cell_lists/packed_final_syntren
bash "$S/run_final_group.sh" syntren benchmark/cell_lists/packed_final_syntren
"$OMEN_PY" -I "$S/syntren_table.py" --out paper/tables/syntren.tex --facts results/analysis/syntren_text_numbers.json
```

`make_paper_outputs.sh` (B6) runs the last line again whenever the SynTReN replicates are in the workspace.

The paper's SynTReN run placed one method per array line (`packed_final_syntren_{heavy,light,cpu,amortized}.txt`); `pack_cells.py` puts SVI-DAG and DiBS on one line, which shares a GPU between them and may need the out-of-memory rerun of step 3 of `run_final_group.sh` for more DiBS replicates.

`run_final_group.sh <tag> <packed_prefix>` submits the arrays of the tag, reruns once the replicates lost to the infrastructure (time limit of a partition, preemption, node failure) with the same 12 h limit, reruns once with more memory those killed by a memory limit, and writes the index files `results/bench/index/final_<tag>_*.json` and the summary `results/analysis/final_<tag>_summary.json`. One replicate writes `results/bench/final/<method>/<condition>/n<N>/cfg<k>/rep<r>.json`. [`fair/FAIRNESS.md`](fair/FAIRNESS.md) is the protocol: splits, selection rule, matched prior information, timing scope, failures and reruns.

To run a single replicate by hand, for a look at one method:

```bash
sbatch -p <gpu partition> paper_results_reproduce/slurm/fair_cell.sbatch omen final lin_er_p25 100 0 0
```

The arguments are method, stage, condition, N (`-` for Sachs), replicates and configuration index.

### B6. Timing, the DiBS rerun, tables and figures

```bash
cd "$OMEN_REPO"
bash paper_results_reproduce/scripts/run_timing.sh              # 16 replicates, each alone on one GPU
bash paper_results_reproduce/scripts/run_dibs_beta_rerun.sh     # the DiBS row at N = 10,000
bash paper_results_reproduce/scripts/make_paper_outputs.sh      # as in level A
```

`run_timing.sh` times each of the eight methods on one tuning dataset of `lin_er_p25` and of `nl_er_p25` at N = 1000. (The paper timed AVICI after the others, with the same settings and its own list, `timing_p25avici.txt`; `make_paper_outputs.sh` reads that list when it exists.) A timing replicate that failed because its node could not start CUDA is rerun with `bash paper_results_reproduce/scripts/run_timing_retry.sh [nodes-to-exclude]`. The cost table depends on the GPU: the paper's numbers are for an L40S.

### B7. Compare with the stored results

```bash
diff -r <level-A workspace>/paper/tables "$OMEN_WORK/paper/tables"
```

**What to expect.**

- **Same datasets, same seeds.** Every dataset and every per-replicate seed is a hash of fixed strings (`fair/cells.py`, `fair/run_cell.py`), so a rerun sees the data the paper saw. The simulator computes in float32 through the BLAS kernel of the CPU, so values can differ in the last bit between CPU types.
- **CPU parts match.** The enumerable benchmark, BayesDAG and DDS run on CPU.
- **GPU parts can differ in the last digits.** No job turns on deterministic GPU kernels, which would slow every method down. In a check of three stored replicates rerun on L40S nodes, two matched exactly, and so did repeated runs of the third on one node; on another node the third (OMEN, nonlinear, N = 1000) gave edge frequencies within 0.007 of the stored run and a Brier score of 0.03202 against 0.03205.
- **The cost table depends on the hardware** and on what else runs on the node.
- **The first header line of each table** names the summary file and the first digits of its SHA-256, so `diff` reports it whenever any replicate differs.

### B8. Reference rows, and computations that the paper does not print

The paper (`OMEN/main.tex` in the paper repository) prints an "Empty graph" row in `tab:shift` and in `tab:sachs`. The Sachs row is recomputed by level A (`empty_graph_reference.py`). The row of `tab:shift` is read from `results/analysis/reference_rows.json`, which is in the results archive and is recomputed by item 1 below.

Items 2 to 4, the "Prior samples" rows of item 1 and the tables of `paper/tables/revised/` belong to an earlier revision draft and are not printed in the paper. The scripts are kept; their stored results are not in the results archive, except `reference_rows.json`. `revise_tables_reference.py` edits the hand-formatted table files of the paper repository, not the generated ones.

```bash
cd "$OMEN_REPO"
S=paper_results_reproduce/scripts
SL=paper_results_reproduce/slurm
A="$OMEN_WORK/results/analysis"

# 1. Reference rows (the empty graph and 1000 graphs drawn from the prior): 12 CPU tasks
sbatch --array=0-11 "$SL/reference_rows_array.sbatch" "$OMEN_WORK/results/reference_rows"
"$OMEN_PY" "$S/reference_rows.py" --merge "$OMEN_WORK/results/reference_rows" --out "$A/reference_rows.json"
"$OMEN_PY" "$S/revise_tables_reference.py" --reference "$A/reference_rows.json" \
    --tables "$OMEN_WORK/paper/tables" --out "$OMEN_WORK/paper/tables/revised"

# 2. Importance reweighting and exact divergences at m = 5: 12 CPU tasks of up to 70 minutes
OUT="$OMEN_WORK/results/exact/reweight"
bash "$SL/exact_reweight_array.sbatch" "$OUT"
sbatch --array=0-11 -o "$OUT/logs/%A_%a.out" "$SL/exact_reweight_array.sbatch" "$OUT"
JAX_PLATFORMS=cpu "$OMEN_PY" "$S/exact_reweight.py" --summarize "$OUT" --out "$A/exact_reweight_summary.json"
"$OMEN_PY" "$S/exact_reweight_table.py" --summary "$A/exact_reweight_summary.json" \
    --out "$OMEN_WORK/paper/tables/revised/exact_reweight.tex"

# 3. Wall time per dataset as the median over four tuning datasets: 64 GPU tasks, each alone on one GPU
OMEN_TIMING_REPS="100 101 102 103" bash "$S/run_timing.sh"

# 4. Learning curves, from the training logs of level C
"$OMEN_PY" "$S/learning_curves.py" --root "$OMEN_WORK" --out "$OMEN_WORK/paper/figures/learning_curves.pdf"
```

Site options (partition, account, excluded nodes) go on the `sbatch` command lines.

| Item | In the paper | Output file | Result file |
|---|---|---|---|
| Row "Empty graph" of `tab:shift` | yes | `tables/shift.tex` (level A, `make_tables.py --kind shift --extra-rows`) | `results/analysis/reference_rows.json` (in the archive) |
| Rows "Empty graph" and "Prior samples" of the ten full tables and of `tab:syntren`, row "Prior samples" of `tab:shift` and `tab:sachs` | no | `tables/revised/*.tex` | `results/analysis/reference_rows.json` |
| Exact divergences and importance reweighting at m = 5 | no | `tables/revised/exact_reweight.tex` | `results/analysis/exact_reweight_summary.json` |
| Median wall time per dataset over four tuning datasets | no (the paper's `tab:cost` is the single-dataset run of B6) | `results/analysis/cost_medians.tex` | `results/analysis/cost_medians.json` |
| Learning curves | no | `figures/learning_curves.pdf` | the training logs (metrics.jsonl of OMEN, the AVICI run logs, the Slurm logs of the BCNP training jobs) |

## 🧱 Level C: Regenerate the Corpora and Retrain Everything

Level C replaces the checkpoint bundles by your own training. Do B1 and B3 first, in an empty workspace. All training corpora are generated from seeds; nothing is downloaded.

### C1. Training corpora (CPU)

```bash
sbatch -p <partition> paper_results_reproduce/slurm/omen_corpus.sbatch linear_p25 linear 25 25 50 500000 2000 20000
sbatch -p <partition> paper_results_reproduce/slurm/omen_corpus.sbatch nonlinear_p25 nonlinear 25 25 50 500000 2000 20000
sbatch -p <partition> paper_results_reproduce/slurm/omen_corpus_exact.sbatch
```

The arguments of `omen_corpus.sbatch` are: name, mechanism, m, minimum and maximum number of edges, number of training datasets, number of validation datasets, datasets per shard. Each job asks for 32 CPU cores and writes `$OMEN_SCRATCH/corpora/<name>/` and a copy of its manifest, `$OMEN_WORK/results/corpora/<name>.manifest.json`. The two corpora at m = 25 hold 500,000 datasets of 1,000 samples each; the third (`nig_p5_exact`) is the corpus of the enumerable benchmark.

To check a corpus, compare its manifest with the one in the results bundle (`results/corpora/<name>.manifest.json`): it records the specification, the seed namespace and the SHA-256 of every shard. The simulator computes in float32 and NumPy hands matrix products to a BLAS kernel chosen by CPU type, so shards made on another kind of CPU can differ in the last bit of some values, and then their hashes differ; the values still agree to about 5e-7.

### C2. Meta-training of OMEN (GPU)

```bash
sbatch -p <gpu partition> paper_results_reproduce/slurm/omen_train_long.sbatch linear_p25 "$OMEN_WORK/results/meta_train/omen_linear_p25" 31250 100000 --val-every 2000 --val-datasets 512 --config '{"attn_impl": "cudnn"}'
sbatch -p <gpu partition> paper_results_reproduce/slurm/omen_train_long.sbatch nonlinear_p25 "$OMEN_WORK/results/meta_train/omen_nonlinear_p25" 31250 100000 --val-every 2000 --val-datasets 512 --config '{"attn_impl": "cudnn"}'
sbatch -p <gpu partition> paper_results_reproduce/slurm/omen_train_abl_p25.sbatch        # array of 4: the ablations, after omen_linear_p25
sbatch -p <gpu partition> paper_results_reproduce/slurm/omen_train_exact_pack.sbatch     # the six models of the enumerable benchmark
```

The arguments of `omen_train_long.sbatch` are: corpus name, run directory, number of steps, wall-time budget in minutes, then any argument of `python -m omen.train`. The paper's two runs at m = 25 took 7.1 and 7.5 hours of training time. Training jobs write a checkpoint every 20 minutes and resume from it after a preemption; a finished run has a `DONE` file.

### C3. BCNP (GPU, PyTorch)

```bash
# The corpus of BCNP's own setting (linear, 20 variables), for the reproduction check
sbatch -p <partition> paper_results_reproduce/slurm/bcnp_data_array.sbatch train
sbatch -p <partition> --array=0 paper_results_reproduce/slurm/bcnp_data_array.sbatch val
sbatch -p <partition> --array=0 paper_results_reproduce/slurm/bcnp_data_array.sbatch test

# The four BCNP models (set OMEN_SBATCH_BCNP and OMEN_SBATCH_BCNP_P5 for your cluster)
bash paper_results_reproduce/slurm/bcnp_train_all.sh
```

`bcnp_train_all.sh` needs the three corpora of C1, because BCNP trains on the same files as OMEN: it links BCNP's data directories to them. It trains the two models at m = 25, the model of the enumerable benchmark and the reproduction model, all with BCNP's released setting `n_perm_samples = 200`, and copies each to `$OMEN_WORK/results/meta_train/bcnp/<run>/`. One training at m = 25 needs about 9 hours on an L40S, and BCNP's trainer cannot resume: give `OMEN_SBATCH_BCNP` a time limit that covers a whole run on your GPU (12 hours or more; the default of 6 hours fitted the paper's faster GPU), on a partition without preemption.

The training job of the 5-variable model (`bcnp_exact_p5_nps200`) is expected to end in the Slurm state `FAILED` although its model files are complete: BCNP's trainer raises an error in its last validation step, after it has written `model_0.pt` to `model_4.pt` ([`bcnp/ADAPTATIONS.md`](bcnp/ADAPTATIONS.md), F1). The driver checks for `model_4.pt` and continues.

### C4. AVICI (GPU)

```bash
MT="$OMEN_WORK/results/meta_train/avici"
sbatch -p <gpu partition> paper_results_reproduce/slurm/avici_train.sbatch linear_p25 "$MT/avici_linear_p25" 31250 2800 --dropout 0.0
sbatch -p <gpu partition> paper_results_reproduce/slurm/avici_train.sbatch nonlinear_p25 "$MT/avici_nonlinear_p25" 31250 2800 --dropout 0.1
sbatch -p <gpu partition> paper_results_reproduce/slurm/avici_train.sbatch nig_p5_exact "$MT/avici_exact_p5" 31250 1400 --dropout 0.0 --n-max 101 --val-every 5000 --val-datasets 256
sbatch -p <gpu partition> paper_results_reproduce/slurm/avici_train.sbatch nig_p5_exact "$MT/avici_exact_p5_raw" 31250 330 --dropout 0.0 --n-max 101 --val-every 5000 --val-datasets 256 --no-standardize
```

The arguments of `avici_train.sbatch` are: corpus name, run directory, number of steps, wall-time budget in minutes, then any argument of [`avici_bench/train_avici.py`](avici_bench/train_avici.py). AVICI trains on the corpora of C1, with the batch size (32), the number of steps (31,250) and the range of sample sizes of OMEN and BCNP; it keeps its own optimizer (LAMB) and acyclicity penalty, with the schedule of the penalty and the Polyak averaging scaled to that number of steps, and `kwargs.json` records every setting. Dropout is 0.1 on nonlinear data and 0 otherwise. On one H100, the two runs at m = 25 took about 15 hours each and the two of the enumerable benchmark under 30 minutes each. The jobs resume from their last checkpoint after a preemption; a finished run has a `DONE` file. [`fair/FAIRNESS.md`](fair/FAIRNESS.md), section 8, describes how AVICI is trained and sampled.

### C5. Evaluate

Continue with B4 to B7.

**What to expect.** Each meta-learner was trained **once**, without deterministic GPU kernels. A retrained model is a different draw: its numbers are close to the paper's, not equal, and the error bars of the paper cover the evaluation datasets only, not the training run. Comparisons that the paper decides by a small margin can change order.

### Hyperparameter search (optional)

The selection is frozen in [`config/selected_configs_p25.json`](config/selected_configs_p25.json), and level A recomputes it from the stored search results. To rerun the search itself:

```bash
cd "$OMEN_WORK"
S="$OMEN_REPO/paper_results_reproduce/scripts"
"$OMEN_PY" -I "$S/make_cell_lists.py" search         # benchmark/cell_lists/search_<method>.txt
"$OMEN_PY" "$S/pack_cells.py" --lists "benchmark/cell_lists/search_*.txt" --conditions lin_er_p25 nl_er_p25 sachs \
    --out-prefix benchmark/cell_lists/packed_search_p25
bash "$S/run_search_group.sh" p25 benchmark/cell_lists/packed_search_p25 benchmark/selected_configs.json
```

`pack_cells.py` writes four lists (`_heavy`, `_light`, `_cpu`, `_amortized`). `run_search_group.sh` submits every one of them that exists (and an optional `_alone` list), reruns lost replicates once, and calls `select_configs.py`, which applies the rule of `fair/FAIRNESS.md`, section 2. To build the final cell lists from your own selection, pass it to `make_cell_lists.py final --selected` in B5, or use `scripts/prepare_final_group.sh <tag> <condition>...`, which does the selection and both list steps.

## 🔬 Checks That the Paper Does Not Print

These were run with the paper's experiments and their results are in the bundle. The paper does not report them.

### BCNP reproduction check

Before BCNP was trained on OMEN's corpora, our BCNP training pipeline was checked against the BCNP paper's own setting (linear data, 20 variables, ER graphs with 20 edges): corpus and training as in C3, then

```bash
sbatch -p <gpu partition> paper_results_reproduce/slurm/bcnp_eval_full.sbatch \
    --ckpt-dir "$OMEN_WORK/results/meta_train/bcnp/bcnp_probabilistic_linear_20var_ER20_repro_NH8_NE4_ND4_DM512_DF1024_BS32_NPS200" \
    --out-dir "$OMEN_WORK/results/bcnp_repro_nps200"
```

Stored result (`results/bcnp_repro_nps200/`, and `results/bcnp_repro/` for a first run with `n_perm_samples = 100`): AUROC 0.875 and 0.873, just below the window [0.88, 0.92] that was fixed beforehand around the BCNP paper's value; the expected SHD is inside its window. `bcnp/ADAPTATIONS.md` has the details.

### Plackett–Luce gap

```bash
"$OMEN_PY" -I paper_results_reproduce/scripts/pl_chain_gap.py --out "$OMEN_WORK/results/analysis/pl_chain_gap.rerun.json" --restarts 200 --seed 0
```

A numerical example on a 3-node chain ([`config/pl_chain_gap.json`](config/pl_chain_gap.json)): the smallest total variation that a Plackett–Luce order model can reach to that posterior. Expected: a DAG-level gap of 0.2648. It runs in seconds on CPU. The minimum total variations are reproducible; the optimizer scores it also reports can differ in the 8th decimal between CPU types. The command therefore writes to a new file: compare its `min_dag_tv_plackett_luce` with that of the stored `results/analysis/pl_chain_gap.json`, and leave the stored file as it is so that the check of level A, step 4, still passes.

### Lean proofs

The three propositions of the paper's appendix (acyclicity, the product skeleton of order-independent edges, and the bound of the joint objective) are also proved in Lean 4 on finite spaces, in [`lean/OmenProofs/`](lean/README.md).

```bash
cd paper_results_reproduce/lean/OmenProofs && lake exe cache get && lake build        # needs elan
sbatch -p <partition> paper_results_reproduce/slurm/lean_check.sbatch                 # or as a Slurm job, from the repository root
```

The first build fetches the prebuilt Mathlib, which unpacks to several GB under `lean/OmenProofs/.lake/`; set `LEAN_PROJECT` to build a copy of the project elsewhere. [`lean/README.md`](lean/README.md) lists the theorems, the versions, the axioms each theorem depends on and the date of the last check.

## 🧪 Tests

```bash
pytest -q -m "not slow"                                                                       # on your machine
sbatch -p <partition> paper_results_reproduce/slurm/pytest_cpu.sbatch "$OMEN_WORK/logs/pytest.xml" -m "not slow"   # as a CPU job
```

Under Python 3.11 on 8 CPU cores this takes 11 to 20 minutes, depending on the node, and gives 490 passed, 14 skipped and 13 deselected in a workspace that holds only the results archive; tests that need the SynTReN data, the BCNP environment or a local corpus are skipped when these are absent. The repository README [describes the skipped and the slow tests](../README.md#-testing).

## 🚧 Known Limits

- **One meta-training run per model.** Error bars cover evaluation datasets only. Level C gives close but different numbers.
- **Last digits depend on the hardware.** The float32 matrix products of the data simulator go through the CPU's BLAS kernel, and no job pins GPU kernels to deterministic ones. See B7 for the size of the effect. Level A is affected in one place: on one of the cluster's CPU nodes, a single standard error of `results/analysis/avici_raw_metrics.json` came out different in its last digit, so the check of step 4 reported that file after step 5; on the other nodes tried every file matched. No table of the paper reads that file.
- **The paper's cluster is in the defaults.** The `OMEN_SBATCH_*` defaults name partitions and GPU types of one cluster. Set them (B3).
- **Float sums follow Python 3.12.** The paper's summaries were computed under Python 3.12, whose `sum()` adds floats with compensated summation; Python 3.11 gives different last bits. `aggregate.py` (and `rerun_cell_summary.py`, which reuses its mean) therefore sums through [`floatsum.psum`](floatsum.py), which gives Python 3.12's result under either version. This is why level A reproduces the stored summaries byte for byte in the Python 3.11 environment.
- **Hand-made parts of the paper.** The LaTeX styling of the tables, Table 1, the hyperparameter table and the schematics are not generated. The DiBS row at N = 10,000 was entered by hand in the paper; its numbers are regenerated as described above. The run times of ProDAG quoted in the appendix cannot be regenerated: ProDAG is not in this repository.
- **The BCD Nets smoke test is slow on CPU.** The `slow` test of the BCD Nets adapter did not finish within 60 minutes on 8 CPU cores; run it on a GPU node.
- **The scorer's computations must not change.** [`fair/score.py`](fair/score.py) and [`omen.metrics`](../src/omen/metrics.py) compute every metric of every method; a change to either makes new results incomparable with the stored ones.

## What was run for this guide

- **Level A** was run as written, steps 1 to 5, from a copy of the archive in this repository, in an empty workspace, on 8 CPU cores; the tables, figure data and PNG files were identical to those the archive was built from, and the 14 tables were compared with the paper's cell by cell. `select_configs.py` and `pl_chain_gap.py` were run on that workspace. After AVICI was added, the archive was rebuilt and steps 3 to 5 were run again from it in an empty workspace: every extracted file still matched its SHA-256 afterwards, and the 16 tables with numbers (the paper's 14 and the two AVICI tables) matched the paper's.
- After the SynTReN replicates and `reference_rows.json` were added to the archive (2026-12-17), level A was run again as written from the rebuilt archive, in an empty workspace: every file of the earlier archive is in the new one with the same bytes, every extracted file matched its SHA-256 before and after step 5, and the 17 generated tables with numbers (the 15 result tables of `OMEN/main.tex`, `tab:syntren` and the "Empty graph" row of `tab:shift` included, and the two AVICI tables) matched the paper's number by number.
- After the graph metrics and `simulate_sem` were gathered in `omen.metrics` and `omen.simulator` (2026-12-17), both were compared with the code before the change on the same inputs (identical output), level A was run again from the archive, and the tests were run: 490 passed, 14 skipped (the empty workspace had no SynTReN data, BCNP environment or pilot corpus) and 13 deselected.
- **Levels B and C** were not rerun for this guide. The released AVICI models were checked against the training checkpoints: the same parameters, bit for bit, and the same edge probabilities on a test dataset. Their commands are those that produced the stored results, with paths and names updated; every script was checked for syntax and its usage was read, and the Python scripts were run with `--help`. The slow tests ran the adapters of DiBS, DDS, BayesDAG and SVI-DAG with their real libraries on CPU.
