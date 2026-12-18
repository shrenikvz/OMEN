#!/usr/bin/env python
"""
Importance Reweighting and Exact Divergences on the Enumerable Benchmark
=======================================================================

Runs on the 5-variable benchmark of ``omen.exact_benchmark`` (final split,
seed namespace "exact-test", 50 datasets per N, raw data, exact posterior
p(G | X) over all 29,281 DAGs by enumeration) and answers two questions:

1. What do exact log-probabilities buy?  Self-normalized importance sampling
   (SNIS) of S = 20,000 samples toward the exact posterior.
2. How far is each model from p without Monte Carlo error?  Exact divergences
   by enumeration, and the slack of the training bound (Eq. 11 of the paper).

Methods (``--method``):

  omen    q(pi, G | X) is evaluated on all d! 2^C(d,2) = 122,880 compatible
          (order, graph) pairs.  This gives
            - the exact marginal q(G | X), a sum over the linear extensions of
              G, with its total variation to p and KL(p || q);
            - the slack of the bound,
                KL(p(pi, G | X) || q(pi, G | X)) - KL(p(G | X) || q(G | X))
                = E_p(G | X) [ KL(U(L(G)) || q(pi | G, X)) ],
              where p(pi | G, X) = p(pi | G) is uniform over the linear
              extensions L(G) under the benchmark prior;
            - SNIS: S pairs are drawn from q (from the enumerated categorical
              distribution, which is the distribution of the network's
              ancestral sampler) and weighted by
                w = p(pi) p(G | pi) p(X | G) / q(pi, G | X).
              Reported: the total variation of the unweighted and of the
              reweighted samples to p, the effective sample size
              1 / sum_s wbar_s^2, and log p(X) estimated by log mean w against
              its exact value.
          Every row also carries the reference "indep": the product of the
          exact edge marginals of p, restricted to DAGs and renormalized, i.e.
          a posterior with independent edges and exact marginals (AVICI's
          family with perfect marginals).  It needs no network.
  avici   SNIS on graphs: S acyclic draws of q(G | G acyclic) by rejection,
          exactly as in the benchmark (same seeds, so the same samples), with
          weights p(G) p(X | G) / q(G) and q(G) the product of AVICI's
          Bernoulli edges.  The normalizer of the conditioned law cancels in
          the self-normalized weights; the estimate of log p(X) also needs q's
          mass on DAGs, which is tractable here (d = 5) but not for larger
          graphs.

BCNP has no tractable density, so it cannot be reweighted.

The m = 5 OMEN checkpoint was written before the package was renamed, so its
config.json has the key "acorn".  ``--ckpt`` therefore takes a directory with
a config.json whose key is "omen" and a link to the original final.msgpack
(see slurm/exact_reweight_array.sbatch, which builds it).

Usage:
    python scripts/exact_reweight.py --method omen --ckpt DIR --n 20 \\
        --start 0 --stop 10 --out FILE
    python scripts/exact_reweight.py --method avici --run DIR --n 20 --out FILE
    python scripts/exact_reweight.py --summarize DIR --out FILE

Author: Shrenik Zinage
"""

from __future__ import annotations

import argparse
import glob
import itertools
import json
import math
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from omen.exact import all_dags, dag_index, exact_log_posterior, mec_ids, order_graph_pairs  # noqa: E402
from omen.exact_benchmark import PRIOR, SPEC, test_dataset  # noqa: E402
from omen.scores import linear_local_score  # noqa: E402
from omen.simulator import stable_seed  # noqa: E402


D = SPEC["p"]
RHO = SPEC["rho"]
SEED_NAMESPACE = "exact-reweight"


# =============================================================================
# Exact Posterior and Divergences
# =============================================================================

@lru_cache(maxsize=1)
def _structures():
    """
    Caches the DAGs, their linear-extension counts, flattened off-diagonal
    entries and Markov equivalence classes.

    Returns:
        dags [K, d, d] bool, n_ext [K], off [K, d(d-1)] float, mec [K] int
    """
    dags, n_ext = all_dags(D)
    mask = ~np.eye(D, dtype=bool)
    off = dags[:, mask].astype(np.float64)
    return dags, n_ext.astype(np.float64), off, mec_ids(D)


def exact_log_joint(X):
    """
    Computes the unnormalized log p(G, X) = log p(G) + log p(X | G) of every DAG.

    Same model and code path as ``omen.exact.exact_log_posterior``, which
    returns these values after normalization.

    Args:
        X: Raw data [n, d]

    Returns:
        log p(G, X) for every DAG of ``all_dags(d)``
    """
    d = X.shape[1]
    dags, n_ext, _, _ = _structures()
    C = jnp.asarray(X.T @ X, jnp.float32)
    n = float(X.shape[0])
    table = {}
    for j in range(d):
        others = [i for i in range(d) if i != j]
        for r in range(len(others) + 1):
            for pa in itertools.combinations(others, r):
                mask = np.zeros(d, bool)
                mask[list(pa)] = True
                table[(j, pa)] = float(linear_local_score(C, n, j, jnp.asarray(mask), PRIOR))
    npairs = d * (d - 1) // 2
    out = np.empty(len(dags))
    for g, G in enumerate(dags):
        k = int(G.sum())
        total = (math.log(n_ext[g]) - math.lgamma(d + 1) + k * math.log(RHO)
                 + (npairs - k) * math.log1p(-RHO))
        for j in range(d):
            total += table[(j, tuple(np.where(G[:, j])[0]))]
        out[g] = total
    return out


def divergences(p, q):
    """
    Computes the divergences of ``omen.exact.compare`` with cached classes.

    Args:
        p: Exact posterior over the DAGs of ``all_dags(d)``
        q: Approximation over the same DAGs (sums to one)

    Returns:
        Dict with tv_dag, tv_mec, edge_mae and kl_p_q (KL(p || q))
    """
    _, _, off, mec = _structures()
    p_mec = np.bincount(mec, weights=p)
    q_mec = np.bincount(mec, weights=q)
    with np.errstate(divide="ignore", invalid="ignore"):
        kl = np.where(p > 0, p * (np.log(p) - np.log(np.maximum(q, 1e-300))), 0.0).sum()
    return {
        "tv_dag": 0.5 * float(np.abs(p - q).sum()),
        "tv_mec": 0.5 * float(np.abs(p_mec - q_mec).sum()),
        "edge_mae": float(np.abs(p @ off - q @ off).mean()),
        "kl_p_q": float(kl),
    }


def indep_reference(p):
    """
    Builds the product of the exact edge marginals, restricted to DAGs.

    Args:
        p: Exact posterior over the DAGs

    Returns:
        Divergences of the renormalized product from p, and its mass on DAGs
    """
    _, _, off, _ = _structures()
    m = np.clip(p @ off, 1e-12, 1 - 1e-12)
    logq = off @ np.log(m) + (1 - off) @ np.log1p(-m)
    out = divergences(p, np.exp(logq - logsumexp(logq)))
    out["acyclic_mass"] = float(np.exp(logsumexp(logq)))
    return out


def snis(logw, g, p, S, log_Z, log_norm=0.0):
    """
    Summarizes self-normalized importance sampling over DAGs.

    Args:
        logw: Log importance weights of the S samples [S]
        g: DAG index of each sample [S]
        p: Exact posterior over the DAGs
        S: Number of samples
        log_Z: Exact log p(X)
        log_norm: Log normalizer to add to log mean w (0 when the proposal
            density is normalized)

    Returns:
        Divergences of the reweighted distribution from p, the effective
        sample size and the error of the estimated log p(X)
    """
    wbar = np.exp(logw - logsumexp(logw))
    p_hat = np.bincount(g, weights=wbar, minlength=len(p))
    out = divergences(p, p_hat)
    out.pop("kl_p_q")  # Infinite for an empirical distribution
    ess = float(1.0 / np.sum(wbar ** 2))
    out.update({
        "ess": ess,
        "ess_frac": ess / S,
        "log_evidence_error": float(logsumexp(logw) - math.log(S) + log_norm - log_Z),
    })
    return out


def unweighted(g, p, S):
    """Divergences of the empirical distribution of S samples from p."""
    out = divergences(p, np.bincount(g, minlength=len(p)) / S)
    out.pop("kl_p_q")
    return out


# =============================================================================
# OMEN
# =============================================================================

def make_pair_logprob(model):
    """
    Compiles log q(pi, G | X) for a batch of (order, graph) pairs.

    Args:
        model: OMEN module

    Returns:
        Jitted function (params, h, d_valid, orders, graphs) -> log q [B]
    """
    @jax.jit
    def log_prob(params, h_batch, d_valid_batch, order_batch, graph_batch):
        return model.apply(params, h_batch, d_valid_batch, order_batch, graph_batch,
                           method=type(model).log_prob_given_h)
    return log_prob


def omen_log_joint_pairs(model, params, log_prob, X, batch=4096):
    """
    Evaluates log q(pi, G | X) on every compatible (order, graph) pair.

    Same computation as ``omen.exact.omen_log_marginal`` before the sum over
    linear extensions; X is used as given (raw), as in meta-training.

    Args:
        model: OMEN module
        params: Model parameters
        log_prob: Output of ``make_pair_logprob``
        X: Raw data [n, d]
        batch: Pairs per forward pass

    Returns:
        log q of every pair [d! 2^C(d,2)], and the DAG index of every pair
    """
    from omen.data import pad_batch
    orders, graphs, dag_id, _ = order_graph_pairs(X.shape[1])
    x, n_valid, d_valid = pad_batch([X.astype(np.float32)])
    h = model.apply(params, x, n_valid, d_valid, method=type(model).encode)
    chunks = []
    for start in range(0, len(orders), batch):
        ob = orders[start:start + batch]
        gb = graphs[start:start + batch]
        hb = jnp.broadcast_to(h, (ob.shape[0],) + h.shape[1:])
        db = jnp.broadcast_to(d_valid, (ob.shape[0],))
        chunks.append(np.asarray(log_prob(params, hb, db, ob, gb), np.float64))
    return np.concatenate(chunks), dag_id


def analyze_omen(X, n, k, model, params, log_prob, S):
    """
    Computes the exact divergences, the bound slack and SNIS for one dataset.

    Args:
        X: Raw data [n, d]
        n: Number of observations
        k: Dataset index
        model, params, log_prob: OMEN module, parameters and compiled pair
            log-probability
        S: Number of samples

    Returns:
        Row of results
    """
    _, n_ext, _, _ = _structures()
    log_n_ext = np.log(n_ext)
    log_joint = exact_log_joint(X)
    log_Z = float(logsumexp(log_joint))
    logp = log_joint - log_Z
    p = np.exp(logp)
    # Check against the benchmark's own exact posterior
    max_dev = float(np.abs(logp - exact_log_posterior(X, RHO, PRIOR)).max())

    logq_pairs, dag_id = omen_log_joint_pairs(model, params, log_prob, X)
    log_mass = float(logsumexp(logq_pairs))   # Should be ~0: q is normalized over pairs
    logq_pairs = logq_pairs - log_mass
    logq = np.full(len(p), -np.inf)
    np.logaddexp.at(logq, dag_id, logq_pairs)
    exact = divergences(p, np.exp(logq))

    # Slack of the bound: joint KL minus graph KL, and its direct form
    logp_pairs = logp[dag_id] - log_n_ext[dag_id]
    kl_joint = float(np.sum(np.exp(logp_pairs) * (logp_pairs - logq_pairs)))
    kl_graph = float(np.sum(p * (logp - logq)))
    mean_logq_cond = np.bincount(dag_id, weights=logq_pairs - logq[dag_id],
                                 minlength=len(p)) / n_ext
    slack_direct = float(np.sum(p * (-log_n_ext - mean_logq_cond)))

    # SNIS on (order, graph) pairs
    rng = np.random.default_rng(stable_seed(SEED_NAMESPACE, "omen", n, k))
    probs = np.exp(logq_pairs)
    idx = rng.choice(len(probs), size=S, p=probs / probs.sum())
    g = dag_id[idx]
    logw = (log_joint[g] - log_n_ext[g]) - logq_pairs[idx]

    return {
        "dataset": k, "n": n, "log_evidence": log_Z, "exact_check_max_dev": max_dev,
        "q_log_mass": log_mass,
        "exact": exact,
        "kl_joint": kl_joint, "kl_graph": kl_graph,
        "slack": kl_joint - kl_graph, "slack_direct": slack_direct,
        "sampled": unweighted(g, p, S),
        "reweighted": snis(logw, g, p, S, log_Z),
        "indep": indep_reference(p),
    }


# =============================================================================
# AVICI
# =============================================================================

def analyze_avici(X, n, k, params, kwargs, ac, S):
    """
    Computes the exact divergences and SNIS of AVICI for one dataset.

    Args:
        X: Raw data [n, d]
        n: Number of observations
        k: Dataset index (also the seed of the rejection sampler, as in the
            benchmark)
        params, kwargs: AVICI parameters and run settings
        ac: The ``avici_bench.avici_core`` module
        S: Number of acyclic samples

    Returns:
        Row of results
    """
    _, _, off, _ = _structures()
    log_joint = exact_log_joint(X)
    log_Z = float(logsumexp(log_joint))
    p = np.exp(log_joint - log_Z)

    theta = ac.edge_probs(params, kwargs, np.asarray(X, np.float32))
    t = np.clip(theta, 1e-12, 1 - 1e-12)[~np.eye(D, dtype=bool)]
    logq_dag = off @ np.log(t) + (1 - off) @ np.log1p(-t)   # log q(G), unnormalized on DAGs
    log_acyc = float(logsumexp(logq_dag))
    exact = divergences(p, np.exp(logq_dag - log_acyc))

    A, sinfo = ac.sample_dags(theta, S, seed=k)
    index = dag_index(D)
    g = np.array([index[np.packbits(G.astype(bool).reshape(-1)).tobytes()] for G in A])
    logw = log_joint[g] - logq_dag[g]
    return {
        "dataset": k, "n": n, "log_evidence": log_Z,
        "acyclic_mass": float(np.exp(log_acyc)), "sampler": sinfo,
        "exact": exact,
        "sampled": unweighted(g, p, S),
        "reweighted": snis(logw, g, p, S, log_Z, log_norm=log_acyc),
    }


# =============================================================================
# Summary
# =============================================================================

def _flatten(row, prefix=""):
    """Flattens the numeric leaves of a nested row into "a.b" keys."""
    out = {}
    for key, val in row.items():
        name = f"{prefix}{key}"
        if isinstance(val, dict):
            out.update(_flatten(val, name + "."))
        elif isinstance(val, (int, float)) and not isinstance(val, bool) and key not in ("dataset", "n"):
            out[name] = float(val)
    return out


def summarize(rows):
    """Mean and standard error (ddof = 1) of every numeric field over the datasets."""
    flat = [_flatten(r) for r in rows]
    keys = sorted(set().union(*flat))
    out = {}
    for key in keys:
        v = np.array([f[key] for f in flat if key in f])
        out[key] = {"mean": float(v.mean()),
                    "se": float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else float("nan"),
                    "count": int(len(v))}
    return out


def merge(directory, out):
    """
    Merges chunk files <method>_n<N>_<start>_<stop>.json into one summary.

    Args:
        directory: Directory of the chunk files
        out: Output JSON file
    """
    groups = {}
    for path in sorted(glob.glob(os.path.join(directory, "*_n*_*.json"))):
        rec = json.loads(Path(path).read_text())
        groups.setdefault((rec["method"], rec["n"]), []).extend(rec["rows"])
    result = {}
    for (method, n), rows in sorted(groups.items()):
        rows = sorted(rows, key=lambda r: r["dataset"])
        ids = [r["dataset"] for r in rows]
        if len(set(ids)) != len(ids):
            raise ValueError(f"{method} n={n}: duplicate datasets")
        result[f"{method}_n{n}"] = {"num_datasets": len(rows), "summary": summarize(rows)}
        print(f"{method} n={n}: {len(rows)} datasets")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(out).with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2))
    os.replace(tmp, out)


# =============================================================================
# Command Line
# =============================================================================

def main():
    """Runs one method on a range of benchmark datasets, or merges the results."""
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", choices=["omen", "avici"])
    ap.add_argument("--ckpt", help="OMEN checkpoint directory (config key 'omen')")
    ap.add_argument("--run", help="AVICI run directory")
    ap.add_argument("--n", type=int)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=50)
    ap.add_argument("--samples", type=int, default=20000)
    ap.add_argument("--summarize", help="merge the chunk files of this directory")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.summarize:
        merge(args.summarize, args.out)
        return

    S = args.samples
    if args.method == "omen":
        from omen.infer import load
        model, params = load(args.ckpt)
        log_prob = make_pair_logprob(model)
    else:
        from avici_bench import avici_core as ac
        params, kwargs = ac.load(args.run)

    rows = []
    for k in range(args.start, args.stop):
        X, _, _ = test_dataset(args.n, k, "final")
        t0 = time.time()
        if args.method == "omen":
            row = analyze_omen(X, args.n, k, model, params, log_prob, S)
        else:
            row = analyze_avici(X, args.n, k, params, kwargs, ac, S)
        row["wall_s"] = time.time() - t0
        rows.append(row)
        print(json.dumps({"dataset": k, "exact_tv": row["exact"]["tv_dag"],
                          "reweighted_tv": row["reweighted"]["tv_dag"],
                          "ess_frac": row["reweighted"]["ess_frac"],
                          "wall_s": row["wall_s"]}), flush=True)

    rec = {"method": args.method, "n": args.n, "start": args.start, "stop": args.stop,
           "samples": S, "ckpt": args.ckpt or args.run, "device": str(jax.devices()[0]),
           "rows": rows}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=2))
    os.replace(tmp, out)


if __name__ == "__main__":
    main()
