# Benchmark protocol

This is the protocol behind every benchmark number in the paper. It applies to every method in the same way. All paths are relative to `paper_results_reproduce/` unless they start with `src/` or `other_algorithms/`.

Notation: this document follows the code. `p` (or `d` for a dataset) is the number of variables and `n` the number of observations, which the paper writes m and N; here `m` is the number of edges of a meta-training graph.

Methods: SVI-DAG, BayesDAG, DDS, BCD Nets, DiBS (fitted per dataset), and AVICI, BCNP and OMEN (amortized meta-learners). AVICI was added after the original benchmark (decision D-029, 2026-12-05) under the same protocol; its rules are in Section 8 under AVICI. Four single-change ablations of OMEN run under the same protocol on the linear 25-variable conditions.

## 1. Splits

- Final cells (the reported numbers):
  - In-distribution conditions `lin_er_p25` and `nl_er_p25`: replicates 0-4 at n in {10, 32, 100, 316, 1000, 3162, 10000}.
  - Shift conditions (`lin_sf_p25`, `nl_sf_p25`, `lin_dense_p25`, `nl_dense_p25`, `gp_er_p25`, `nl_on_lin_p25`, `lin_gumbel_p25`, `lin_er_p50_from25`): replicates 0-4 at n in {100, 1000}.
  - Sachs: row partitions 2-9 of a seeded disjoint 10-way split.
  - SynTReN (added 2026-12-10, decision D-030): the ten datasets of Lachapelle et al. (2019) that BCNP reports, 20 genes and n = 500 each, ids 1-10, all final. Source: `data/syntren_p20.zip` of github.com/kurowasan/GraN-DAG at commit d86ab59 (zip sha256 ff866971…dc29fe51), fetched and checked by `scripts/fetch_syntren.sh` into `$OMEN_WORK/data/syntren/npy` (or `$OMEN_SYNTREN_DIR`). The files store the graph as A[i, j] = 1 for i -> j (checked on the Sachs graph of the same repository: Raf -> Mek, Mek -> Erk, PKA -> Raf), and `fair/cells.py` transposes it.
- Search cells (used only to choose configurations): replicates 100-103 at n in {100, 1000} for each in-distribution condition, and Sachs partitions 0-1. SynTReN has no search cells.
- Disjointness:
  - Dataset seeds hash (label, n, replicate), so the search and final splits are disjoint.
  - Shift datasets use the seed namespace `bench-shift`; the meta-training corpora use their own namespace (`src/omen/corpus.py`). No test graph or dataset is shared with meta-training.
- Manifests: `config/splits/{search,final}.json`, written by `scripts/make_cell_lists.py splits` from `fair/cells.py`. `config/splits/exact_{search,final}.json` list the (namespace, n, k) datasets of the 5-variable benchmark (namespaces `exact-search` and `exact-test`, as in `src/omen/exact_benchmark.py`); they are a record only, and no script reads them.

## 2. Hyperparameter selection

- Groups: linear p = 25 (`lin_p25`), nonlinear p = 25 (`nl_p25`) and Sachs (`sachs`).
- For each method and group, every configuration in the method's grid (at most 8 configurations, listed in Section 8) runs on all search cells of the group.
- The configuration with the lowest mean primary metric is selected. Ties go to the upstream default (grid index 0).
  - Primary metric: `cpdag_entry_Brier` for the linear group, `repo_dag_Brier` for the nonlinear group and Sachs.
  - A configuration is eligible only if all its search replicates scored on every search cell of the group. If no configuration is eligible, the one with the most scored replicates is selected.
- The selected configuration runs on every final cell of the group.
- Each shift condition uses the configuration selected for the group with the same meta-training mechanism class and dimension. Nothing is tuned on shift cells. `nl_on_lin_p25` and `lin_er_p50_from25` therefore use the `lin_p25` configuration and the linear model variants, and `gp_er_p25` uses `nl_p25`. SynTReN is a shift condition of `nl_p25` (`fair.methods.group_of`): it uses the `nl_p25` configuration and the nonlinear model variants, and nothing is tuned on it.
- AVICI, BCNP and OMEN have no per-dataset hyperparameters and run their single configuration.
- Code: `scripts/select_configs.py`; the selection is stored in `config/selected_configs_p25.json`.

## 3. Matched prior information

Every per-dataset method is told the meta-learners' prior expectation of the edge density, not the true edge count.

- The meta-training prior draws the number of edges m ~ U{p, ..., 2p}, so E[m] = 1.5 p and the expected edge probability is rho = 3 / (p - 1), which is 1.5 expected edges per node.
- rho uses the dataset's own p. For Sachs (d = 11), rho = 0.3; for SynTReN (d = 20), rho = 3/19 = 0.158.
- Per-dataset methods are also told the mechanism class (linear or nonlinear model variant) and that the noise is Gaussian. Sachs and SynTReN use the nonlinear variants.
- No method receives the true edge count or the true graph.

## 4. Meta-learners

- AVICI, BCNP and OMEN train on the same corpora: identical HDF5 files, one per mechanism class at p = 25 (and one for the 5-variable benchmark).
- They use the same batch size (32), the same number of gradient steps, the same per-batch sample-size rule (n ~ U{10, ..., 1000}; U{10, ..., 100} for the 5-variable benchmark). BCNP and OMEN use BCNP's optimizer protocol; AVICI keeps its own optimizer and acyclicity schedule (Section 8, AVICI).
- Meta-training GPU-hours are reported per run, separately from the per-dataset cost.
- BCNP's dimension D is fixed at training. A cell with d > D is infeasible for BCNP and is recorded as such (`lin_er_p50_from25`). A cell with d < D uses BCNP's padding path (Sachs, SynTReN).
- BCNP trains with `n_perm_samples = 200`, the value in its released configuration (its paper states 100). The reproduction check of our BCNP training pipeline against the BCNP paper (linear ER, 20 variables) matched the expected SHD and fell just below the AUROC window (0.873 and 0.875 with the two settings, window [0.88, 0.92]). Details are in `bcnp/ADAPTATIONS.md`.
- Sachs and SynTReN are evaluated with the nonlinear p = 25 checkpoints of the meta-learners.

## 5. Timing scope

- The time of a cell is the wall-clock time of the method call on one dataset: fit plus sampling of S = 1000 graphs, including JIT compilation.
- Every result file records the device. Reported wall-clock costs come from a separate timing run in which all methods use one GPU type (`scripts/run_timing.sh`).
- One-off meta-training cost is reported separately.

## 6. Metrics

- Every method returns S = 1000 binary graphs. Brier scores and AUROC use the edge frequencies of these samples. All methods are scored by the same function, `fair/score.py`.
- Linear-Gaussian conditions are scored at CPDAG level with the `cpdag_entry_*` family, which also scores compelled orientations.
- The `repo_cpdag_*` family of `omen.metrics` is also stored; its F1, Brier and AUROC are skeleton-only, which is why it is not the primary metric.
- Nonlinear conditions, `lin_gumbel_p25`, Sachs and SynTReN are scored at DAG level (`repo_dag_*`).

## 7. Failures, reruns and hardware

- A replicate that raises is recorded as failed (`rep<r>.failed.json`) and the cell continues. A missing meta-learner checkpoint is a failure, not a skip.
- Each replicate has a 12 h limit. Timeouts and method failures are final and are reported.
- Infrastructure losses are rerun once under the same limit: a job killed at a partition time limit, a preemption without requeue, a node failure, a host out-of-memory kill at the requested memory (rerun with more memory), and a GPU out-of-memory error on a GPU shared by several replicates (rerun alone on a GPU of the same type).
- In the final stage every cell of a method uses one hardware type: BayesDAG and DDS on 8-core CPU nodes; BCD Nets on H100; SVI-DAG, DiBS, AVICI, OMEN and BCNP on L40S. Search cells ran on L40S or H100.
- `slurm/fair_cell.sbatch` sets `XLA_PYTHON_CLIENT_PREALLOCATE=false`, so the recorded peak device memory is meaningful and BCNP's PyTorch process can allocate GPU memory.

## 8. Implementation

Code: `fair/methods.py` (registry), `fair/adapters/*.py` (one adapter per method), `fair/cells.py` (datasets), `fair/run_cell.py` (cell runner), `fair/score.py` (metrics), `fair/checkpoints.json` (meta-learner checkpoints), tests in `fair/tests/`.

Common to every method:

- Input: the raw data matrix of the cell. Each adapter z-scores it on the given data with the population standard deviation (ddof = 0).
- Output: binary uint8 samples [S, p, p] with a declared edge convention. `MethodSpec.run` rejects non-binary or wrongly shaped output and adds the wall-clock time and the device fields.
- Seeds: one seed per (method, condition, n, replicate), derived with SHA-256 and shared by every configuration of the grid.
- Results: `$OMEN_WORK/results/bench/<stage>/<method>/<condition>/n<n>/cfg<k>/rep<r>.json`, plus `summary.json` once every replicate of the cell has scored.

### SVI-DAG (`adapters/svidag_fair.py`)

- Runner and profile per group: `lin_p25` uses `case_2` with `case2.env`, `nl_p25` uses `case_3` with `case3.env`, Sachs uses the `case_2` runner with `case4.env` (profiles in `other_algorithms/codes_jax/svidag/profiles/`).
- Prior: `SVIDAG_PRIOR_P0 = rho`; `SVIDAG_PRIOR_NU` is removed so that the concentration follows the SVI-DAG paper's rule (`svidag.utils.compute_nu_matrix`).
- Grid: flow z_scale {0, 1} x particles {20, 40} x tempering {none, profile}: 8 configurations, and 4 for Sachs because its profile has no tempering. z_scale is a constant that replaces the profile's n-schedule. "none" removes every `SVIDAG_POSTERIOR_*` setting except z_scale. Index 0 is the profile's own setting at the search sample sizes.
- Training budget: the profile's `SVIDAG_NUM_ITERS` (1500 to 3000).
- The runner receives a zero matrix in place of the true graph; it is read only by informative-prior scenarios, which are not used.
- The runners read some settings at import and change the global `svidag.config`, so one `run_cell` process runs exactly one configuration.

### BayesDAG (`adapters/bayesdag_fair.py`)

- No oracle: lambda_s is a grid hyperparameter selected on the search split.
- The linear variant (`bayesdag_linear`) is used for the linear group and the nonlinear variant for the nonlinear group and Sachs.
- Settings come from the upstream configuration files, stored unchanged in `other_algorithms/codes_jax/bayesdag/upstream_configs/`: linear `bayesdag_linear_er_5_5.json` (500 epochs, 20 chains, Sinkhorn cap 3000; the only upstream linear synthetic configuration), nonlinear p = 25 `bayesdag_nonlinear_er_20_40.json`, Sachs `bayesdag_nonlinear_train_protein.json` (both 800 epochs, 10 chains, Sinkhorn cap 3000). Keys that no BayesDAG model reads (`alpha_sparse`, `eval_interventions`) are dropped because the JAX port's constructor rejects them; the dropped keys are recorded.
- SEM network: the upstream size, one hidden layer of max(4d, 64) LeakyReLU units. Remaining deviation of the JAX port: LayerNorm without affine parameters.
- lambda_s grid: the configuration's own value first, then the upstream sweep {1, 10, 50, 100, 500, 1000}: 6 configurations for the linear group, 7 for the nonlinear group and Sachs.
- Sinkhorn: the port runs a fixed number of iterations where upstream stops at tolerance 1e-3 with a cap of 3000. The adapter uses the cap, which is at least as converged as upstream, and records how many iterations the upstream rule needs on the trained chains (178 to 332 on a linear p = 25, n = 100 search cell).
- All rows train the model. `np.random`, which sets the port's minibatch order, is seeded.

### DDS (`adapters/dds_fair.py`)

- Samples come from the best-validation checkpoint saved during training, as in the upstream driver.
- Sparsity term: the Bernoulli KL divergence (`case_4/baselines/dds_runner._fast_model_class`).
- Grid (8): ordering {top-k, Sinkhorn} x regularization weight {0.01, 0.1} x prior edge probability {0.01, rho}. Index 0 is the authors' notebook setting (top-k, 0.01, 0.01). Training uses an 80/20 train/validation split and patience 20.
- Sampling is vectorized over the same per-sample keys as a sequential loop. Samples are thresholded at 0.5 to remove straight-through rounding; the largest deviation from binary is recorded.
- The JAX port has only the linear autoencoder, so DDS is misspecified on the nonlinear group.

### BCD Nets (`adapters/bcd_fair.py`)

- Binary samples by |W| > 0.3, the upstream threshold.
- Grid index 0 is the upstream configuration: 30000 steps, batch 256, fixed tau 0.2, P-network L2 weight 1.0, the n-dependent horseshoe scale and equal-variance noise.
- Matched prior: degree = 1.5 (expected edges per node from rho) in both horseshoe formulas.
- Grid (4): upstream; upstream with the alternative horseshoe scale; upstream with a tau schedule and no P-network L2; all three changes. The last three are convergence fixes and are admitted only as search-split candidates.
- Cost: the upstream configuration takes about 29 min per replicate at p = 25 on an L40S. Configurations 0 and 1 exceed the time limit at n = 1000, so by the rule of Section 2 configuration 2 is the selected one.

### DiBS (`adapters/dibs_fair.py`)

- Linear group: MarginalDiBS with the BGe score. Nonlinear group and Sachs: JointDiBS with nonlinear Gaussian conditionals.
- Erdos-Renyi graph prior with 1.5 expected edges per node (edge probability rho).
- Cyclic particles are discarded, as in the DiBS paper's evaluation, and S = 1000 graphs are resampled from the acyclic ones. With no acyclic particle the replicate is recorded as failed.
- Grid (2): empirical weights (DiBS) and mixture weights (DiBS+), both renormalized over the acyclic particles.
- Paper settings (Lorch et al. 2021): 30 particles, 3000 iterations, one hidden layer of 5 ReLU units for the nonlinear conditionals, observation noise variance 0.1, default BGe hyperparameters.
- The Monte Carlo gradient is evaluated in chunks to bound memory (`case_4/baselines/dibs_wrapper._grad_mc_chunk_for`); this does not change the estimator.

### Meta-learners (`adapters/amortized_fair.py`)

- Checkpoints come from `fair/checkpoints.json`, keyed `<train_class>_<train_p>` (`linear_25`, `nonlinear_25`) and `sachs`. Paths are relative to `$OMEN_WORK`. A null entry raises `PendingCheckpoint`, which is recorded as a failed replicate.
- OMEN and its ablations call `omen.infer.sample_posterior`, which draws graphs by ancestral sampling from the amortized posterior. The output is cropped to [p, p] in case the checkpoint pads to a wider dimension.
- BCNP calls `case_4/baselines/bcnp_wrapper.run`, which runs the PyTorch model in its own interpreter. A dataset wider than the trained dimension raises and is recorded as an infeasible cell.
- Ablations (`omen_abl_pl`, `omen_abl_oi`, `omen_abl_k1`, `omen_abl_marginal`) are trained on the linear p = 25 corpus only and are resolved by slug in `fair/run_cell.py`; they are not part of the method list of the main tables.

### AVICI (`adapters/avici_fair.py`, `avici_bench/`)

Added on 2026-12-05 (decision D-029).

- Code: the authors' repository, github.com/larslorch/avici at commit 40fb30d, vendored in `other_algorithms/codes_jax/avici/avici` with every Python file unchanged (the yeast and E. coli network assets are not copied). We use its network (`avici.model.BaseModel`), loss and acyclicity penalty (`InferenceModel.loss`, `acyclicity_spectral_log`) and update rule (`avici.backbone.Updater`).
- Two changes in `avici_bench/avici_core.py`, neither of which changes the function the network computes (checked against the upstream forward pass in `avici_bench/tests/`):
  - padded rows of the shared batch loader are excluded from the attention over observations and from the max-pool;
  - the attention over observations is computed for blocks of queries in turn, so N = 10,000 fits in GPU memory.
- Meta-training (`avici_bench/train_avici.py`): the shared corpora through `omen.data.BatchStream` (seed 0, batch 32, n ~ U{10, ..., 1000}, each dataset z-standardized, which is also AVICI's own input rule), 31,250 steps, observational data (intervention channel zero). Upstream architecture (8 layers, size 128, key size 32, 8 heads, feed-forward 512), dropout 0.0 for linear and 0.1 for nonlinear data (AVICI paper, App. B.2). Upstream optimizer: gradient clipping at 1, LAMB at the constant rate 3e-5 x sqrt(32) (`example-custom/train.py`). The acyclicity constraint is on, as in the AVICI paper for SCM data.
- Step budget: upstream trains 300,000 steps. The constants of the dual schedule that count steps are scaled by r = 31,250 / 300,000, so the dual schedule covers the same fraction of training: dual-rate warm-up 5,208 steps (upstream 50,000), a dual step every 52 steps (500), penalty moving-average rate 9.6e-4 (1e-4). The dual rate (1e-4) and the 10 power iterations are upstream values.
- Inference: the network's edge probabilities theta (from `state.params`, as `avici.load_pretrained` uses). AVICI's posterior q(G) = prod Bern(theta_ij) puts mass on cyclic graphs, and every metric here scores DAG samples. As for DiBS, cyclic graphs are discarded: the adapter draws from q until S = 1000 acyclic graphs are found, which samples q(G | G acyclic) exactly. With fewer than S acyclic graphs in 10^6 draws it resamples the acyclic ones uniformly; with none the replicate fails. The record keeps theta and the acyclic rate, so the metrics of the unconditioned marginals are also reported (`scripts/avici_raw_metrics.py`; marginal metrics only, since CPDAG metrics are undefined for cyclic graphs).
- 5-variable benchmark (`avici_bench/exact_avici.py`): trained on the same 5-variable corpus with n ~ U{10, ..., 100}; reported for q(G | acyclic) from 20,000 samples (as the other methods) and exactly, and for the unconditioned q with its cyclic mass counted in the total variation.
- Input scale on the 5-variable benchmark: OMEN's five-variable models are trained and evaluated on raw data (`--no-standardize`), because the posterior of the conjugate model depends on the scale of the data; BCNP standardizes inside its own code. AVICI is run both ways, as two separately trained models: standardized (`avici`, AVICI's own rule, as BCNP) and raw (`avici_raw`, `train_avici.py --no-standardize`, as OMEN). The inference code reads the flag from the run's kwargs.json. The paper's figure shows the raw model; `scripts/avici_exact_table.py` reports both.
- AVICI accepts any number of variables, so it runs at p = 50 with the p = 25 model, as OMEN does. Sachs uses the nonlinear p = 25 model.
- Final run (2026-12-06): 158 replicates. The 26 killed by the memory limit were rerun once with more memory (`run_final_group.sh` step 3), and one replicate lost to a GPU library failure on node4203 (`lin_sf_p25`, N = 1000, rep 3: "Failed to initialize BLAS support") was rerun once on L40S with that node excluded, as for the node3006 loss. All 158 scored.

### SynTReN (decision D-030)

- Added 2026-12-10 after a reviewer-facing question on dataset selection; the protocol above was fixed before any SynTReN result was seen, and every dataset is reported.
- Smoke check before the final run: one replicate of every method on dataset 1, plus OMEN and AVICI on Sachs partition 2 through this code path, which reproduced the stored paper replicates within sampling noise (OMEN Brier 0.1575 vs 0.1578, AUROC 0.6078 vs 0.6075; the stored replicate came from the pre-rename code with the full training checkpoint, the rerun from the released parameter-only checkpoint).
- Final run (2026-12-10, driver `run_final_group.sh syntren`, one method per array line): 80 replicates. Five DiBS replicates (datasets 3, 7, 8, 9, 10) ran out of GPU memory with ten replicates on one L40S and were rerun once, each alone on an L40S (Section 7). All 80 scored.
- Table: `scripts/syntren_table.py` (mean and standard error over the ten `rep<i>.json` of each method).
