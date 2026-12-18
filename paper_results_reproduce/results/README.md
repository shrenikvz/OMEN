# Stored results of the paper

`omen-paper-results.tar.gz` holds the results the paper's tables and figures are computed from: one file per benchmark replicate, the index files that pin each of them by SHA-256, and the summaries. With it, every table and figure that the pipeline produces can be regenerated in under a minute on a CPU, without running any model.

| | |
|---|---|
| File | `omen-paper-results.tar.gz` |
| Size | 3,718,162 bytes (3.5 MiB); 25 MB extracted |
| Members | 4,556 files: 4,555 result files and `SHA256SUMS-results.txt`, which lists them |
| SHA-256 | `0f7582718c5e77f3b9a03489ac1204cdeaae0dbb427bb66b59f6b9446a8cb465` (also in `SHA256SUMS`) |

## Use

From the repository root:

```bash
(cd paper_results_reproduce/results && sha256sum -c SHA256SUMS)      # the archive itself
source paper_results_reproduce/env.sh                                # sets OMEN_WORK (default: <repo>/work)
mkdir -p "$OMEN_WORK" && tar xzf paper_results_reproduce/results/omen-paper-results.tar.gz -C "$OMEN_WORK"
(cd "$OMEN_WORK" && sha256sum -c --quiet SHA256SUMS-results.txt)     # every extracted file
bash paper_results_reproduce/scripts/make_paper_outputs.sh
```

The last command writes the tables to `$OMEN_WORK/paper/tables/` and the figures to `$OMEN_WORK/paper/figures/`. It needs the Python environment of the repository (`OMEN_PY`, see [`../README.md`](../README.md)) and no GPU. It recomputes the summaries under `results/analysis/` and `results/exact/final/summary.json` from the per-replicate files and overwrites the extracted ones with the same bytes, so the second `sha256sum` command still passes afterwards.

## Contents

Paths are relative to `$OMEN_WORK`.

| Path | Files | What |
|---|---|---|
| `results/bench/final/<method>/<condition>/n<N>/cfg<k>/` | 3,221 | The final runs at 25 variables, Sachs, the shift conditions and SynTReN: 1,469 scored replicates (`rep<r>.json`; 80 of them are SynTReN, ten datasets for each of the eight methods, under `<method>/syntren/nsplit/cfg<k>/`), 5 failed ones (`rep<r>.failed.json`, DiBS on nonlinear data at N = 10,000), the exit status of each (`rep<r>.exit`) and one `summary.json` per cell (none for SynTReN, whose table is computed from the replicates). Methods: `omen`, `bcnp`, `avici`, `svidag`, `bayesdag`, `dds`, `bcd`, `dibs`, and the ablations `omen_abl_pl`, `omen_abl_oi`, `omen_abl_k1`, `omen_abl_marginal`. |
| `results/bench/index/` | 11 | Index files of the final runs. Each lists its replicates with status and SHA-256; `aggregate.py` stops if a replicate file does not match. |
| `results/bench/timing/` | 48 | The 16 timing replicates of the cost table. AVICI's two were run after the others, with their own cell list (`timing_p25avici.txt`). |
| `results/bench/search/` | 1,185 | The hyperparameter search: 516 scored replicates. `select_configs.py` reads them and returns the selection stored in `config/selected_configs_p25.json`. |
| `results/exact/final/` | 21 | The 5-variable benchmark against the exact posterior: six OMEN runs, BCNP, the two AVICI models (`avici`, standardized input; `avici_raw`, raw input, the one in the paper's figure) and the Monte Carlo floor at N = 20 and 100, and `summary.json`. |
| `results/pilot/dibs_beta_scaled/nl_er_p25_n10000/` | 5 | The DiBS rerun at N = 10,000 on nonlinear data (see below). |
| `results/analysis/` | 12 | The summaries: `final_p25_summary.json` (186 cells; 943 of 948 replicates scored), `final_p25bcnp_summary.json` (29 cells), `final_p25avici_summary.json` (31 cells; 158 of 158 scored), `final_abl_p25_summary.json` (28 cells), `final_p25_with_bcnp_avici.json` (246 cells; 1,249 of 1,254 scored), `paired_p25.json`, `cost_summary.json` (16 rows), `sachs_empty_graph.json`, `avici_raw_metrics.json`, `dibs_beta10_nl_er_p25_n10000.json`, `pl_chain_gap.json` and `reference_rows.json` (the empty graph and 1000 graphs from the simulator's prior, scored on every final cell; the "Empty graph" row of the paper's shift table). |
| `results/bcnp_repro/`, `results/bcnp_repro_nps200/` | 6 | The check of our BCNP training against the numbers of its paper. |
| `results/corpora/` | 3 | Manifests of the three meta-training corpora (SHA-256 of every shard). |
| `benchmark/cell_lists/` | 43 | The cell lists of the final and timing runs. |

Not included: console logs, and the trained models. The models are in `omen-paper-checkpoints.tar` and, for AVICI, `omen-paper-avici-checkpoints.tar`, release assets of the repository.

## What the records contain

- **Seeds.** The recorded `seed` of each replicate is the one the run used. Seeds are hashes of fixed strings, kept in `fair/run_cell.py` (`SEED_KEYS`) and `omen.corpus.CORPUS_SEED_NAMESPACE`; the corpus manifests record the namespace of their seeds (`seed_namespace`, which holds the value of that constant under the method's former name).
- **Paths.** Checkpoint paths in the records are relative to `$OMEN_WORK` (for example `results/meta_train/omen_linear_p25`). The BCNP records name the directory BCNP trained into, `scratch/bcnp_work/experiments/causal_classification/models/<run>`; the models of the final and timing runs are in the checkpoint bundle under `results/meta_train/bcnp/<run>`. The eight BCNP search replicates used an earlier model (`bcnp_shared_linear_p25`) that is not released; BCNP has a single configuration, so they do not enter the selection. The AVICI records name `results/meta_train/avici/<run>`, where the AVICI checkpoint bundle puts the models; AVICI has a single configuration and no search replicates.
- **SynTReN.** The SynTReN run used its own workspace. Its records are stored as the run wrote them, except that the host name was removed and the checkpoint paths were made relative to `$OMEN_WORK`. It has no index file in the archive; `syntren_table.py` prints the SHA-256 of the replicate files it read in the first lines of `syntren.tex`.
- **Machine.** Host names were removed. `slurm_job_id` and the GPU model (`info.device_kind`) are kept.
- **Hashes.** The SHA-256 values in the index files and in the summaries (`index_sha256`, `merged_from`) were computed from the files as they are here. The summaries are the output of the scripts in this repository.
- **DiBS at N = 10,000, nonlinear data.** In the benchmark DiBS returned no acyclic graph on any of the five datasets, so `final_p25_summary.json` counts five failed replicates. The row in the paper's table comes from a rerun on the same datasets and seeds with a steeper acyclicity penalty (`config/dibs_beta10_nl_er_p25.json`), stored under `results/pilot/dibs_beta_scaled/`. `make_paper_outputs.sh` puts that row into `full_nl_er_p25.tex` and says so in the table's first line.

## How the archive was checked

- Every cell of `final_p25_summary.json`, `final_p25bcnp_summary.json`, `final_p25avici_summary.json`, `final_abl_p25_summary.json` and `final_p25_with_bcnp_avici.json` (mean, standard error, counts) equals the summaries the paper was written from; so do `paired_p25.json`, `cost_summary.json` and the summary of the 5-variable benchmark.
- The 15 result tables of the paper (`OMEN/main.tex`) and its two AVICI tables were compared with the generated ones number by number: 2,829 printed numbers, no difference.
- The archive was extracted into an empty directory, verified, and the commands above were run there; tables, figure data and PNG files came out identical to those of the workspace the archive was made from.

## Rebuilding the archive

```bash
python paper_results_reproduce/scripts/export_release.py --only results --out "$OMEN_WORK/dist"
```

writes `omen-paper-results.tar.gz` and `SHA256SUMS-results.txt` from the workspace. The archive is reproducible: members are sorted, carry no user name and have one fixed modification time, so the same workspace gives the same bytes. No script depends on the modification time of a result file.
