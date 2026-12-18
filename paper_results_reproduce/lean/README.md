# Lean proofs

`OmenProofs/` is a Lean 4 project (with Mathlib) that states and proves three results of the
paper on finite spaces: every OMEN sample is acyclic, the skeleton of an order-masked
Bernoulli decoder has a product law, and the meta-training objective bounds the error of the
graph marginal. All declarations live in the namespace `OmenProofs`.

## Theorems

| Theorem | Statement in words | File |
|---|---|---|
| `OmenProofs.omen_sample_acyclic` | The acyclicity proposition (`prop:acyclic` in the paper source). If every edge `i → j` of a graph on `d` nodes has `i` placed before `j` in the sampled order, the graph has no directed cycle and the order is a topological order of it. OMEN's decoder draws the parents of a node only among the nodes already placed, so every sample satisfies the hypothesis. | `OmenProofs/OmenProofs/Acyclic.lean` |
| `OmenProofs.acyclic_of_forward` | A graph whose edges all go forward in a ranking of its nodes has no directed cycle. | `OmenProofs/OmenProofs/Acyclic.lean` |
| `OmenProofs.transGen_rank_lt` | Along any directed path of such a graph the rank strictly increases. | `OmenProofs/OmenProofs/Acyclic.lean` |
| `OmenProofs.skeleton_law` | The product-skeleton proposition (`prop:skeleton`), conditional form. A decoder samples independent Bernoulli entries with symmetric probabilities `p i j = p j i` and keeps entry `(i, j)` when `i` precedes `j` in an order. For every order and every target skeleton, the probability of that skeleton is the product over pairs `i < j` of the Bernoulli masses. This is the sampling scheme of BCNP's released decoder. | `OmenProofs/OmenProofs/ProductSkeleton.lean` |
| `OmenProofs.skeleton_indep_order` | The product-skeleton proposition, joint form. When the order is drawn independently of the Bernoulli matrix, the probability of (order, skeleton) is the probability of the order times the product law: the skeleton is independent of the order. | `OmenProofs/OmenProofs/ProductSkeleton.lean` |
| `OmenProofs.objective_gap` | The excess of the joint negative log-likelihood objective of a model over that of the simulator posterior equals the expected KL divergence between the two joint (order, graph) posteriors. | `OmenProofs/OmenProofs/Objective.lean` |
| `OmenProofs.kl_marginal_le_kl_joint` | Summing out the order cannot increase the KL divergence: KL between graph marginals is at most KL between the joints. | `OmenProofs/OmenProofs/Objective.lean` |
| `OmenProofs.marginal_kl_le_objective_gap` | The expected KL divergence between the graph marginals is at most the excess objective. | `OmenProofs/OmenProofs/Objective.lean` |
| `OmenProofs.minimizer_recovers_marginal` | The joint-training proposition (`prop:objective`). A model whose objective is no larger than the simulator posterior's has the simulator's graph marginal on every dataset of positive probability. | `OmenProofs/OmenProofs/Objective.lean` |
| `OmenProofs.gibbs`, `OmenProofs.gibbs_eq_zero_iff` | Gibbs' inequality on a finite type: KL is nonnegative, and zero exactly when the two distributions agree. | `OmenProofs/OmenProofs/Objective.lean` |
| `OmenProofs.log_sum_le`, `OmenProofs.log_sum_le'` | The log-sum inequality, for positive denominators and under support domination. | `OmenProofs/OmenProofs/Objective.lean` |

The results on the objective assume support domination (the model is positive wherever the
simulator posterior is), not full support, because OMEN gives probability zero to
order-graph pairs in which an edge points backward in the order. Distributions are
real-valued functions on finite types, with the convention `Real.log 0 = 0`.

## Versions

| Component | Version |
|---|---|
| Lean | `leanprover/lean4:v4.34.1` (`OmenProofs/lean-toolchain`) |
| Lake | 5.0.0 (shipped with the toolchain) |
| Mathlib | tag `v4.34.1`, commit `d13f23b723b8a846827a245b89c10fc7d3f11612` (`OmenProofs/lake-manifest.json`) |

## Build

Install [elan](https://github.com/leanprover/elan), which reads `lean-toolchain` and fetches
the right Lean. Then:

```bash
cd paper_results_reproduce/lean/OmenProofs
lake exe cache get    # prebuilt Mathlib, instead of compiling it
lake build
```

`paper_results_reproduce/slurm/lean_check.sbatch` runs the same build as a Slurm job. The
build writes its output to `OmenProofs/.lake/`, which git ignores.

To list the axioms a theorem depends on, put the following in a file next to `lakefile.lean`
and run `lake env lean <file>`:

```lean
import OmenProofs
#print axioms OmenProofs.omen_sample_acyclic
```

## Last check

Checked on 2026-12-03 with the versions above and the commands of the Build section:
`lake build` completed successfully (2257 jobs, of which the four `OmenProofs` modules were
compiled and the rest came from the prebuilt Mathlib), with 0 errors and 45 warnings. All 45
warnings are deprecation notices in `ProductSkeleton.lean` (`if_pos`, `if_neg`, `push_neg`,
and the import `Mathlib.Data.Real.Basic`). No proof uses `sorry`.

Axioms reported by `#print axioms`:

| Theorem | Axioms |
|---|---|
| `OmenProofs.transGen_rank_lt`, `OmenProofs.acyclic_of_forward` | none |
| `OmenProofs.omen_sample_acyclic` | `propext`, `Quot.sound` |
| `OmenProofs.skeleton_law`, `OmenProofs.skeleton_indep_order` | `propext`, `Classical.choice`, `Quot.sound` |
| `OmenProofs.log_sum_le'`, `OmenProofs.kl_marginal_le_kl_joint`, `OmenProofs.gibbs`, `OmenProofs.gibbs_eq_zero_iff`, `OmenProofs.objective_gap`, `OmenProofs.marginal_kl_le_objective_gap`, `OmenProofs.minimizer_recovers_marginal` | `propext`, `Classical.choice`, `Quot.sound` |

These three are the standard axioms of Lean and Mathlib; no other axiom appears.
