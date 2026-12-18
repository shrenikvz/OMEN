#!/usr/bin/env python
"""
AVICI on the enumerable benchmark (d = 5)
=========================================

Same datasets, exact posterior and divergences as ``omen.exact_benchmark``
(namespace "exact-test" for the final split, 50 datasets per N, 20,000
samples).  AVICI's q(G) = prod_ij Bern(theta_ij) has an exact density, so
three comparisons are reported per dataset:

  sampled   S samples of q(G | G acyclic) by rejection (the samples the
            benchmark scores for AVICI everywhere else)
  exact     q(G | G acyclic) computed exactly over all 29,281 DAGs
  raw       q(G) itself: its mass on cyclic graphs counts as error in the
            total variation (tv_dag, tv_mec); ``acyclic_mass`` is q's mass on
            DAGs

Usage:
    python exact_avici.py --run RUN_DIR --n 20 --out FILE [--split final]

Output schema: as ``omen.exact_benchmark`` ({"summary", "rows"}), with the
extra keys "raw" and "acyclic_mass".

Author: Shrenik Zinage
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from avici_bench import avici_core as ac  # noqa: E402

import jax  # noqa: E402

from omen.exact import all_dags, compare, empirical_dag_probs, exact_log_posterior, mec_ids  # noqa: E402
from omen.exact_benchmark import DIVERGENCES, SPEC, PRIOR, test_dataset  # noqa: E402


def dag_probs_under_q(theta: np.ndarray, d: int) -> np.ndarray:
    """q(G) = prod_ij theta_ij^G_ij (1 - theta_ij)^(1 - G_ij) for every DAG of all_dags(d)."""
    dags, _ = all_dags(d)
    off = ~np.eye(d, dtype=bool)
    t = np.clip(theta, 1e-12, 1 - 1e-12)
    lp1, lp0 = np.log(t)[off], np.log1p(-t)[off]
    G = dags.reshape(len(dags), d, d)[:, off].astype(float)
    return np.exp(G @ lp1 + (1 - G) @ lp0)


def raw_divergences(p: np.ndarray, q_dag: np.ndarray, d: int) -> dict:
    """Total variation between p (on DAGs) and q (on all graphs): cyclic mass is error."""
    cyc = max(0.0, 1.0 - float(q_dag.sum()))
    mec = mec_ids(d)
    p_mec = np.bincount(mec, weights=p)
    q_mec = np.bincount(mec, weights=q_dag)
    return {"tv_dag": 0.5 * (float(np.abs(p - q_dag).sum()) + cyc),
            "tv_mec": 0.5 * (float(np.abs(p_mec - q_mec).sum()) + cyc),
            "acyclic_mass": 1.0 - cyc}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="AVICI run directory (d = 5 model)")
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--num-datasets", type=int, default=50)
    ap.add_argument("--samples", type=int, default=20000)
    ap.add_argument("--split", choices=["search", "final"], default="final")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    d = SPEC["p"]
    params, kwargs = ac.load(args.run)
    rows = []
    for k in range(args.num_datasets):
        X, G_true, _ = test_dataset(args.n, k, args.split)
        p = np.exp(exact_log_posterior(X, SPEC["rho"], PRIOR))
        t0 = time.time()
        theta = ac.edge_probs(params, kwargs, np.asarray(X, np.float32))
        q_dag = dag_probs_under_q(theta, d)
        A, sinfo = ac.sample_dags(theta, args.samples, seed=k)
        row = {"dataset": k, "n": args.n, "true_edges": int(G_true.sum()),
               "sampled": compare(p, empirical_dag_probs(A.astype(bool), d), d),
               "exact": compare(p, q_dag / q_dag.sum(), d),
               "raw": raw_divergences(p, q_dag, d),
               "acyclic_mass": float(q_dag.sum()), "sampler": sinfo,
               "wall_s": time.time() - t0}
        rows.append(row)
        print(json.dumps({k2: row[k2] for k2 in ("dataset", "sampled", "raw")}), flush=True)

    def agg(key, field):
        v = [r[key][field] for r in rows if field in r.get(key, {})]
        if not v:
            return None
        return {"mean": float(np.mean(v)), "se": float(np.std(v, ddof=1) / np.sqrt(len(v)))}

    summary = {"method": "avici", "split": args.split, "n": args.n,
               "num_datasets": args.num_datasets, "samples": args.samples,
               "ckpt": args.run, "device": str(jax.devices()[0])}
    for key in ("exact", "sampled"):
        summary[key] = {f: agg(key, f) for f in DIVERGENCES}
    summary["raw"] = {f: agg("raw", f) for f in ("tv_dag", "tv_mec", "acyclic_mass")}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    os.replace(tmp, out)


if __name__ == "__main__":
    main()
