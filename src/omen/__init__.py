'''
OMEN: an order-modular approach to meta-learned Bayesian causal discovery.

A meta-learned posterior over DAGs whose density factorizes over node
placements: choose the next node of a topological order, then its parents
among the nodes already placed.  The factorization gives an exact joint
density q(pi, G | X), which allows exact maximum-likelihood meta-training on
simulator orders and exact ancestral sampling of acyclic graphs at test time.

Submodules:
- model: Set encoder, node-placement decoder, exact density and sampler
- train: Meta-training loop (``python -m omen.train``)
- data: HDF5 corpus reader, batching, padding, standardization
- corpus: Writer of meta-training corpora (``python -m omen.corpus``)
- simulator: Seeded SCM simulator with an explicit latent order
- infer: Checkpoint loading and posterior sampling for one dataset
- pretrained: Released models, user-facing ``sample`` and the command line
- scores: Closed-form local scores of the explicit order-modular model
- exact: Enumeration of all DAGs and exact posteriors for small d
- exact_benchmark: The 5-variable exact-posterior benchmark
- ablations: Marginal training objective (ablation of the joint objective)

Adjacency convention inside this package: G[i, j] = 1 means i -> j.

Author: Shrenik Zinage
'''

from .model import OMEN, OMENConfig

__all__ = ["OMEN", "OMENConfig"]
