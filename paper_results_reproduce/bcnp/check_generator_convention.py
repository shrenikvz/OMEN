#!/usr/bin/env python
"""
Empirical checks of BCNP's adjacency convention
===============================================

Runs in the BCNP environment; no trained model is needed.

1. ``DataGenerator.generate_data`` on a hand-built v-structure label
   ``A[0,2] = A[1,2] = 1``: if ``A[i,j]=1`` means ``i -> j`` then x0 and x1
   are independent roots (corr ~ 0) and x2 depends on both; under the
   transposed reading (2 -> 0, 2 -> 1) x0 and x1 would be correlated.
2. ``ClassifyDatasetGenerator`` (ER20, with its random node permutation):
   for every dataset, nodes with no parents in the label (column sum 0 under
   ``i -> j``) must be mutually uncorrelated N(0,1) roots.
3. Eval extraction path: a real (tiny, untrained) ``CausalProbabilisticDecoder``
   whose ``forward`` is replaced by one returning the generator's label as
   edge probabilities; ``eval_bcnp.sample_posterior`` (with and without
   padding) must return exactly the label -- not its transpose -- and
   ``model_samples_to_adjacency`` must pick the right batch element.
4. The same tiny model unpatched: samples have the right shape, are 0/1 and
   acyclic (by construction of Q L Q^T) with padding.

Usage
-----
    $BCNP_PYTHON check_generator_convention.py

Outputs
-------
    One line ``BCNP_CONVENTION_REPORT <json>`` on stdout; exit code 0 iff all
    checks pass.

Author: Shrenik Zinage
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_bcnp as E  # noqa: E402
from make_bcnp_repro_data import _is_dag, seed_everything  # noqa: E402


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------
def check_vstructure(report: Dict) -> bool:
    """
    Check 1: data generated from the label 0 -> 2 <- 1 has independent x0, x1.

    Args:
        report: Report dict; the entry ``"vstructure"`` is added

    Returns:
        True if the check passes
    """
    from ml2_meta_causal_discovery.datasets.functions_generator import LinearFunctionGenerator

    A = np.zeros((3, 3))
    A[0, 2] = A[1, 2] = 1          # 0 -> 2 <- 1 in i->j reading
    c01, c02, c12 = [], [], []
    for s in range(20):
        seed_everything(1000 + s)
        g = LinearFunctionGenerator(num_variables=3, num_samples=5000, interventions=False)
        X = g.generate_data(causal_graph=A, num_int_samples=5000)
        C = np.corrcoef(X.T)
        c01.append(abs(C[0, 1]))
        c02.append(abs(C[0, 2]))
        c12.append(abs(C[1, 2]))
    ok = max(c01) < 0.06 and np.median(c02) > 0.2 and np.median(c12) > 0.2
    report["vstructure"] = {
        "max_abs_corr_x0_x1": float(max(c01)),
        "median_abs_corr_x0_x2": float(np.median(c02)),
        "median_abs_corr_x1_x2": float(np.median(c12)),
        "pass": bool(ok),
    }
    return ok


def check_generator_roots(report: Dict,
                          n_datasets: int = 20) -> Tuple[bool, np.ndarray, np.ndarray]:
    """
    Check 2: nodes without parents in the label are mutually uncorrelated.

    Args:
        report: Report dict; the entry ``"generator_roots"`` is added
        n_datasets: Number of ER20 datasets to generate

    Returns:
        ``(passed, data [B, N, D], graphs [B, D, D])``
    """
    import ml2_meta_causal_discovery.datasets.dataset_generators as dg

    dg.trange = range
    seed_everything(424242)
    gen = dg.ClassifyDatasetGenerator(
        num_variables=20, function_generator="linear", batch_size=n_datasets,
        num_samples=1000, graph_type=["ER"], graph_degrees=[20])
    data, graphs = next(gen.generate_next_dataset())
    worst_root, worst_sink_min, n_pairs = 0.0, [], 0
    for X, G in zip(data, graphs):
        assert G.sum() == 20 and _is_dag(G)
        C = np.abs(np.corrcoef(X.T))
        roots = np.where(G.sum(axis=0) == 0)[0]      # no parents under i->j
        sinks = np.where(G.sum(axis=1) == 0)[0]      # "roots" under j->i
        for a in range(len(roots)):
            for b in range(a + 1, len(roots)):
                worst_root = max(worst_root, C[roots[a], roots[b]])
                n_pairs += 1
        sc = [C[sinks[a], sinks[b]] for a in range(len(sinks)) for b in range(a + 1, len(sinks))]
        if sc:
            worst_sink_min.append(max(sc))
    ok = worst_root < 0.15 and n_pairs > 0
    report["generator_roots"] = {
        "n_datasets": n_datasets, "root_pairs": n_pairs,
        "max_abs_corr_between_label_roots": float(worst_root),
        "median_over_datasets_of_max_abs_corr_between_transposed_roots": float(
            np.median(worst_sink_min)),
        "pass": bool(ok),
    }
    return ok, data, graphs


def tiny_model(num_nodes: int) -> Any:
    """Returns a small untrained ``CausalProbabilisticDecoder`` on the CPU, in eval mode."""
    from ml2_meta_causal_discovery.models.causaltransformernp import CausalProbabilisticDecoder

    return CausalProbabilisticDecoder(
        d_model=16, emb_depth=1, dim_feedforward=32, nhead=2, dropout=0.0,
        num_layers_encoder=2, num_layers_decoder=2, num_nodes=num_nodes,
        n_perm_samples=4, sinkhorn_iter=50, use_positional_encoding=False,
        device="cpu", dtype=None).eval()


def check_extraction(report: Dict, data: np.ndarray, graphs: np.ndarray) -> bool:
    """
    Check 3: the eval extraction path returns the label, not its transpose.

    Args:
        report: Report dict; the entry ``"eval_extraction"`` is added
        data: Generated datasets [B, N, D]
        graphs: Their labels [B, D, D]

    Returns:
        True if the check passes
    """
    import torch

    torch.manual_seed(0)
    D = graphs.shape[-1]
    results = {}
    ok_all = True
    # (a) d == num_nodes, (b) padded: first 12 variables into a 20-wide model.
    for tag, d in (("full", D), ("padded_d12", 12)):
        X = data[0][:, :d]
        G = graphs[0][:d, :d].astype(np.uint8)
        if d < D:
            # A sub-DAG on the first d (permuted) variables is still a DAG.
            assert _is_dag(G)
        model = tiny_model(D)
        Gpad = np.zeros((D, D), dtype=np.float32)
        Gpad[:d, :d] = G

        seen = {}

        def fake_forward(target_data, graph=None, mask=None, is_training=True, _G=Gpad):
            seen["x_shape"] = tuple(target_data.shape)
            seen["mask_shape"] = None if mask is None else tuple(mask.shape)
            p = torch.from_numpy(_G)[None, None].expand(
                model.n_perm_samples, target_data.shape[0], D, D)
            return p.clone()

        model.forward = fake_forward
        A = E.sample_posterior(X, model=model, num_nodes=D, num_samples=7, seed=1)
        ok = (A.shape == (7, d, d) and A.dtype == np.uint8
              and all(np.array_equal(a, G) for a in A)
              and (d == D or seen["mask_shape"] == (1, X.shape[0] + 1, D)))
        # transpose must NOT match unless G is symmetric (never, for a non-empty DAG)
        if G.sum() > 0:
            ok = ok and not np.array_equal(A[0], G.T)
        results[tag] = {"shape": list(A.shape), "x_shape_seen": seen["x_shape"],
                        "mask_shape_seen": seen["mask_shape"], "equals_label": bool(ok)}
        ok_all &= bool(ok)

    # batch-axis selection in model_samples_to_adjacency: [S, B, D, D]
    S, B = 3, 4
    fake = np.zeros((S, B, D, D), dtype=np.float32)
    for b in range(B):
        fake[:, b] = graphs[b]
    sel_ok = all(np.array_equal(E.model_samples_to_adjacency(torch.from_numpy(fake), b, D)[0],
                                graphs[b].astype(np.uint8)) for b in range(B))
    results["batch_axis_selection"] = bool(sel_ok)
    ok_all &= bool(sel_ok)
    report["eval_extraction"] = dict(results, **{"pass": bool(ok_all)})
    return ok_all


def check_untrained_model(report: Dict, data: np.ndarray) -> bool:
    """
    Check 4: samples of an untrained model are binary, acyclic and well shaped.

    Args:
        report: Report dict; the entry ``"untrained_model"`` is added
        data: Generated datasets [B, N, D]

    Returns:
        True if the check passes
    """
    import torch

    torch.manual_seed(0)
    D = data.shape[-1]
    model = tiny_model(D)
    out = {}
    ok = True
    for tag, d in (("full", D), ("padded_d12", 12)):
        A = E.sample_posterior(data[1][:200, :d], model=model, num_nodes=D, num_samples=16, seed=3)
        acyc = all(_is_dag(a) for a in A)
        binary = set(np.unique(A).tolist()) <= {0, 1}
        out[tag] = {"shape": list(A.shape), "acyclic": bool(acyc), "binary": bool(binary),
                    "mean_edges": float(A.reshape(A.shape[0], -1).sum(1).mean())}
        ok &= A.shape == (16, d, d) and acyc and binary
    try:
        E.sample_posterior(np.random.randn(50, D + 1), model=model, num_nodes=D, num_samples=2)
        refused = False
    except ValueError:
        refused = True
    out["refuses_d_gt_num_nodes"] = refused
    ok &= refused
    report["untrained_model"] = dict(out, **{"pass": bool(ok)})
    return ok


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> int:
    """Runs the four checks and prints the report; returns the exit status."""
    report: Dict = {}
    ok1 = check_vstructure(report)
    ok2, data, graphs = check_generator_roots(report)
    ok3 = check_extraction(report, data, graphs)
    ok4 = check_untrained_model(report, data)
    report["all_pass"] = bool(ok1 and ok2 and ok3 and ok4)
    print("BCNP_CONVENTION_REPORT " + json.dumps(report))
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
