'''
Exact-posterior benchmark module for OMEN (d = 5): compares approximate
posteriors with enumeration.

Test datasets come from the meta-training simulator (NIG linear mechanisms,
Bernoulli(rho) edges along a uniform order, raw data) with the seed namespace
"exact-test" ("exact-search" for the model-selection split), which is disjoint
from the corpus namespace (``omen.corpus.CORPUS_SEED_NAMESPACE``).  For each
dataset:

  exact      log p_E(G | X) over all 29,281 DAGs
             (omen.exact.exact_log_posterior);
  omen       exact marginal log q(G | X) (sum over linear extensions) and an
             S-sample estimate;
  bcnp       S-sample estimate from BCNP's graph samples (via its wrapper);
  floor      TV between p and an S-sample empirical draw from p itself (the
             Monte Carlo floor of any S-sample estimate).

Usage:
    python -m omen.exact_benchmark --method omen --ckpt RUN_DIR --n 20 \\
        --num-datasets 50 --out FILE
    python -m omen.exact_benchmark --method bcnp --bcnp-run RUN_DIR ...
    python -m omen.exact_benchmark --method floor --n 20 --out FILE

Author: Shrenik Zinage
'''

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import jax

from .exact import (
    compare,
    empirical_dag_probs,
    exact_log_posterior,
    omen_log_marginal,
)
from .scores import NIGPrior
from .simulator import SimSpec, simulate, stable_seed

# =============================================================================
# Benchmark Configuration
# =============================================================================
# Simulator of the benchmark = the explicit model E whose posterior is exact
SPEC = dict(p=5, m_min=0, m_max=0, mechanism="nig", graph="er_bern", rho=0.3, standardize=False)
PRIOR = NIGPrior(tau2=1.0, a0=3.0, b0=2.0)

# Seed namespace of each split ("search" selects settings, "final" is reported)
NAMESPACE = {"search": "exact-search", "final": "exact-test"}

# Divergences reported per dataset (keys of omen.exact.compare)
DIVERGENCES = ("tv_dag", "tv_mec", "edge_mae", "kl_p_q")


def test_dataset(n, k, split="final"):
    """
    Simulates benchmark dataset number k.

    Args:
        n: Number of observations
        k: Dataset index
        split: "search" or "final"

    Returns:
        X [n, 5] float32, G [5, 5] int8 (i -> j), order [5] int32
    """
    return simulate(SimSpec(n=n, **SPEC), stable_seed(NAMESPACE[split], n, k))


# =============================================================================
# Command Line
# =============================================================================

def main():
    """Runs one method on the benchmark datasets and writes a JSON report."""
    parser = argparse.ArgumentParser(
        description="Exact-posterior benchmark on 5-variable datasets.")
    parser.add_argument("--method", choices=["omen", "bcnp", "floor"], required=True)
    parser.add_argument("--ckpt", help="OMEN checkpoint directory (--method omen)")
    parser.add_argument("--bcnp-run", help="BCNP run directory (--method bcnp)")
    parser.add_argument("--samples", type=int, default=20000,
                        help="graph samples S per dataset")
    parser.add_argument("--n", type=int, required=True, help="observations per dataset")
    parser.add_argument("--num-datasets", type=int, default=50)
    parser.add_argument("--out", required=True, help="output JSON file")
    parser.add_argument("--split", choices=["search", "final"], default="final")
    args = parser.parse_args()

    d = SPEC["p"]
    rows = []
    if args.method == "omen":
        from .infer import load, sample_posterior
        model, params = load(args.ckpt)

    for k in range(args.num_datasets):
        X, G_true, _ = test_dataset(args.n, k, args.split)
        # Exact posterior over all DAGs
        p = np.exp(exact_log_posterior(X, SPEC["rho"], PRIOR))
        row = {"dataset": k, "n": args.n, "true_edges": int(G_true.sum())}
        t0 = time.time()
        if args.method == "omen":
            # Exact model marginal, and the estimate from S samples
            logq = omen_log_marginal(model, params, X)
            row["exact"] = compare(p, np.exp(logq), d)
            graphs, _ = sample_posterior(X, args.ckpt, num_samples=args.samples, seed=k)
            row["sampled"] = compare(p, empirical_dag_probs(graphs, d), d)
        elif args.method == "bcnp":
            # BCNP runs in its own PyTorch environment through a wrapper that
            # lives in the benchmark harness, outside this package
            import sys
            sys.path.insert(
                0, str(Path(__file__).resolve().parents[2] / "paper_results_reproduce"))
            from case_4.baselines import bcnp_wrapper
            A, convention = bcnp_wrapper.run(
                X, num_nodes=d, num_posterior_samples=args.samples, seed=k,
                checkpoint_dir=args.bcnp_run)
            # Bring the samples to this package's convention (i -> j)
            graphs = A if convention == "i_to_j" else np.transpose(A, (0, 2, 1))
            row["sampled"] = compare(p, empirical_dag_probs(graphs.astype(bool), d), d)
        else:
            # Monte Carlo floor: S draws from the exact posterior itself
            rng = np.random.default_rng(k)
            idx = rng.choice(len(p), size=args.samples, p=p / p.sum())
            row["sampled"] = compare(
                p, np.bincount(idx, minlength=len(p)) / args.samples, d)
        row["wall_s"] = time.time() - t0
        rows.append(row)
        print(json.dumps(row), flush=True)

    def aggregate(key, field):
        """Mean and standard error of one divergence over the datasets."""
        values = [r[key][field] for r in rows if key in r]
        if not values:
            return None
        return {"mean": float(np.mean(values)),
                "se": float(np.std(values, ddof=1) / np.sqrt(len(values)))}

    summary = {
        "method": args.method,
        "split": args.split,
        "n": args.n,
        "num_datasets": args.num_datasets,
        "samples": args.samples,
        "ckpt": args.ckpt or args.bcnp_run,
        "device": str(jax.devices()[0]),
    }
    for key in ("exact", "sampled"):
        summary[key] = {field: aggregate(key, field) for field in DIVERGENCES}

    # Atomic write: a killed job never leaves a truncated report
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    os.replace(tmp, out)


if __name__ == "__main__":
    main()
