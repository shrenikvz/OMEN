#!/usr/bin/env python
"""
Gap between Plackett-Luce orders and the 3-node chain posterior
===============================================================

The target is the uniform posterior over the Markov equivalence class of the
chain 0 - 1 - 2, that is the DAGs 0 -> 1 -> 2, 2 -> 1 -> 0 and 0 <- 1 -> 2.
For a Plackett-Luce distribution over orders with scores s, and the best
possible rule for the edges given the order, we compute the DAG-level total
variation to the target exactly and minimize it over s by multistart
Nelder-Mead.  Each order is compatible with at most one member of the class
(the orders with node 1 last, the collider orders, with none), so the best
edge rule maps each order to its unique compatible member.

We also report the order-level total variation between Plackett-Luce and the
order posterior obtained by spreading each DAG's mass uniformly over its
linear extensions.

Needs numpy and scipy only.

Usage
-----
    python pl_chain_gap.py --out results/analysis/pl_chain_gap.json \\
        --restarts 200 --seed 0

Outputs
-------
    <out>   -- {"min_dag_tv_plackett_luce", "argmin_scores",
               "min_order_tv_plackett_luce", "restarts", "seed",
               "autoregressive_dag_tv", "note"}

Author: Shrenik Zinage
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
Order = Tuple[int, ...]
Edges = List[Tuple[int, int]]

PERMS: List[Order] = list(itertools.permutations(range(3)))
# Members of the equivalence class, as lists of (parent, child) edges.
DAGS: Dict[str, Edges] = {"chain_fwd": [(0, 1), (1, 2)], "chain_bwd": [(2, 1), (1, 0)],
                          "fork": [(1, 0), (1, 2)]}
NELDER_MEAD = {"xatol": 1e-10, "fatol": 1e-12, "maxiter": 5000}


# ---------------------------------------------------------------------------
# Distributions
# ---------------------------------------------------------------------------
def compatible(order: Order, edges: Edges) -> bool:
    """Returns True when every edge points forward in the order."""
    position = {node: i for i, node in enumerate(order)}
    return all(position[a] < position[b] for a, b in edges)


def plackett_luce(scores: np.ndarray, order: Order) -> float:
    """
    Returns the Plackett-Luce probability of an order.

    Args:
        scores: Scores [3]
        order: A permutation of (0, 1, 2)

    Returns:
        Probability of drawing the nodes in this order
    """
    weights = np.exp(scores - scores.max())
    remaining = [0, 1, 2]
    prob = 1.0
    for node in order:
        prob *= weights[node] / sum(weights[u] for u in remaining)
        remaining.remove(node)
    return prob


def dag_tv(scores: np.ndarray) -> float:
    """
    Returns the DAG-level total variation to the uniform class posterior
    under the best edge rule.

    Args:
        scores: Plackett-Luce scores [3]

    Returns:
        Total variation distance
    """
    order_prob = {order: plackett_luce(scores, order) for order in PERMS}
    mass = {name: sum(order_prob[o] for o in PERMS if compatible(o, edges))
            for name, edges in DAGS.items()}
    # Orders with node 1 last are compatible with no member of the class
    outside = sum(order_prob[o] for o in PERMS if o[-1] == 1)
    return 0.5 * (sum(abs(mass[name] - 1 / 3) for name in DAGS) + outside)


def order_target() -> Dict[Order, float]:
    """
    Returns the order posterior induced by the uniform class posterior, with
    each DAG's mass spread uniformly over its linear extensions.
    """
    target = {order: 0.0 for order in PERMS}
    for edges in DAGS.values():
        extensions = [order for order in PERMS if compatible(order, edges)]
        for order in extensions:
            target[order] += (1 / 3) / len(extensions)
    return target


def order_tv(scores: np.ndarray, target: Dict[Order, float]) -> float:
    """Returns the order-level total variation between Plackett-Luce and the target."""
    return 0.5 * sum(abs(plackett_luce(scores, order) - target[order]) for order in PERMS)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    """Parses the command line and writes the Plackett-Luce gap."""
    parser = argparse.ArgumentParser(
        description="Gap between Plackett-Luce orders and the 3-node chain posterior.")
    parser.add_argument("--out", required=True)
    parser.add_argument("--restarts", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    # The DAG-level restarts draw from the generator first, then the
    # order-level ones.
    best_dag = min((minimize(dag_tv, rng.normal(size=3) * 2, method="Nelder-Mead",
                             options=NELDER_MEAD)
                    for _ in range(args.restarts)), key=lambda result: result.fun)
    target = order_target()

    def order_objective(scores: np.ndarray) -> float:
        return order_tv(scores, target)

    best_order = min((minimize(order_objective, rng.normal(size=3) * 2, method="Nelder-Mead",
                               options=NELDER_MEAD)
                      for _ in range(args.restarts)), key=lambda result: result.fun)

    out = {"min_dag_tv_plackett_luce": float(best_dag.fun),
           "argmin_scores": (best_dag.x - best_dag.x.min()).tolist(),
           "min_order_tv_plackett_luce": float(best_order.fun),
           "restarts": args.restarts, "seed": args.seed,
           "autoregressive_dag_tv": 0.0,
           "note": "The autoregressive order head represents the target exactly (TV 0) "
                   "by construction of the chain rule."}
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
