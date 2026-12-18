#!/usr/bin/env python
"""
Meta-train AVICI on a shared corpus under the benchmark's matched budget
=======================================================================

AVICI is trained with the authors' code (``avici.model``, ``avici.backbone``,
commit 40fb30d) on the corpus files that OMEN and BCNP train on, with the
data budget they get (FAIRNESS.md, section 4): batches of 32 datasets drawn by
``omen.data.BatchStream`` (same shards, same seed, same per-batch sample size
N ~ U{n_min, ..., n_max - 1}, same row subsampling), and the same number of
gradient steps.  Each dataset is z-standardized, which is AVICI's own input
rule and the rule of the shared loader; ``--no-standardize`` feeds raw data
instead, as OMEN gets on the five-variable exact benchmark, and the inference
code reads the flag from kwargs.json.  The data are observational, so the
intervention channel is zero.

From upstream, unchanged:

* network: ``avici.model.BaseModel`` sizes (L = 8, 128, key 32, 8 heads,
  feed-forward 512), run through ``avici_core.MaskedBaseModel`` (padding mask
  and chunked attention, same function);
* loss: the forward-KL Bernoulli likelihood of ``InferenceModel.loss`` with
  the diagonal masked, plus dual-weighted spectral acyclicity penalty
  (``InferenceModel.acyclicity_spectral_log``, 10 power iterations);
* update: ``avici.backbone.Updater`` (primal LAMB step, Polyak averages,
  dual ascent on the penalty);
* optimizer: gradient clipping at global norm 1, LAMB at the constant rate
  3e-5 * sqrt(batch size) (``example-custom/train.py``).

Scaled to the step budget: upstream trains 300,000 steps.  The schedule
constants that count steps are multiplied by r = steps / 300,000, so the dual
schedule covers the same fraction of training: dual warm-up 50,000 r steps,
a dual step every 500 r steps, and the moving-average rate of the penalty
1e-4 / r.  Dropout is 0.0 for linear and 0.1 for nonlinear data (paper,
App. B.2).

Usage:
    python train_avici.py --corpus DIR/linear_p25 --out RUN_DIR --steps 31250 \\
        --dropout 0.0

Files written to RUN_DIR (upstream checkpoint format, loadable by
``avici.load_pretrained(checkpoint_dir=RUN_DIR, expects_counts=False)``):
    kwargs.json                  network, inference-model, updater and script kwargs
    checkpoint_<step>.pkl        ModelState after <step> steps (latest only)
    metrics.jsonl                training records every 100 steps, validation every 2000
    DONE                         {"steps", "wall_s"}, written last

Author: Shrenik Zinage
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from avici_bench import avici_core as ac  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import jax.random as random  # noqa: E402
import optax  # noqa: E402

from avici.model import InferenceModel, set_diagonal  # noqa: E402  (upstream)
from avici.backbone import Updater  # noqa: E402  (upstream)
from omen.data import BatchStream  # noqa: E402
from omen.train import make_val_batches  # noqa: E402

UPSTREAM_STEPS = 300_000      # Primal steps of the upstream models
UPSTREAM_BURNIN = 50_000      # Dual-rate warm-up (acyc_burnin)
UPSTREAM_INNER = 500          # Primal steps between dual steps (acyc_inner_step)
UPSTREAM_POLYAK = 1e-4        # Moving-average rate of the penalty (acyc_polyak)
UPSTREAM_DUAL_LR = 1e-4       # Dual learning rate eta
UPSTREAM_BASE_LR = 3e-5       # Base rate, scaled by sqrt(effective batch size)
LOG_EVERY = 100


def to_batch(b):
    """BatchStream batch -> AVICI training batch: x [B, N, d, 2], n_valid, g."""
    x = np.asarray(b["x"], np.float32)
    x = np.stack([x, np.zeros_like(x)], axis=-1)
    return {"x": jnp.asarray(x), "n_valid": jnp.asarray(b["n_valid"], jnp.int32),
            "g": jnp.asarray(b["graph"], jnp.float32)}


def make_loss(net, inference_model, chunk):
    """
    Returns the upstream loss with the masked network.

    Same computation as ``avici.model.InferenceModel.loss`` with
    ``mask_diag=True`` and ``acyclicity = penalty * dual``; the only change is
    that the network receives the number of valid rows of each dataset.
    """
    def loss(params, dual, key, data, t, is_training):
        x, n_valid, g = data["x"], data["n_valid"], data["g"]
        n_vars = g.shape[-1]
        key, subk = random.split(key)
        logits = net.apply(params, subk, x, is_training, n_valid, chunk)
        logp1 = jax.nn.log_sigmoid(logits)
        logp0 = jax.nn.log_sigmoid(-logits)
        loss_eltwise = -(g * logp1 + (1 - g) * logp0)
        batch_loss = set_diagonal(loss_eltwise, 0.0).sum((-1, -2)) / (n_vars * (n_vars - 1))
        loss_raw = batch_loss.mean()

        key, subk = random.split(key)
        logp_edges = set_diagonal(logp1, -jnp.inf)
        radii = inference_model.acyclicity_spectral_log(
            logp_edges, subk, power_iterations=ac.ACYC_POWER_ITERS)
        ave_acyc_penalty = radii.mean()
        wgt_acyc_penalty = ave_acyc_penalty * dual
        aux = {"loss_raw": loss_raw, "acyc": ave_acyc_penalty, "wgt_acyc": wgt_acyc_penalty,
               "mean_z_norm": jnp.abs(logits).mean()}
        return loss_raw + wgt_acyc_penalty, aux
    return loss


def save_state(out: Path, state, step: int) -> None:
    """Writes checkpoint_<step>.pkl atomically and removes older checkpoints."""
    path = out / f"checkpoint_{step:07d}.pkl"
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(jax.device_get(state), f)
    os.replace(tmp, path)
    for old in out.glob("checkpoint_*.pkl"):
        if old != path:
            old.unlink()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=31250)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--n-min", type=int, default=10)
    ap.add_argument("--n-max", type=int, default=1001)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dropout", type=float, required=True)
    ap.add_argument("--chunk", type=int, default=128,
                    help="queries per block of the observation-axis attention (memory only)")
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--val-datasets", type=int, default=512)
    ap.add_argument("--save-every-min", type=float, default=20.0)
    ap.add_argument("--max-minutes", type=float, default=1e9)
    ap.add_argument("--no-standardize", action="store_true",
                    help="feed raw data (the d = 5 exact benchmark, where OMEN is trained on raw data)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    r = args.steps / UPSTREAM_STEPS
    burnin = max(1, round(UPSTREAM_BURNIN * r))
    inner = max(1, round(UPSTREAM_INNER * r))
    polyak = min(1.0, UPSTREAM_POLYAK / r)
    lr = math.sqrt(args.batch) * UPSTREAM_BASE_LR

    net, net_kwargs = ac.make_net(args.dropout)
    # Upstream InferenceModel, used for its acyclicity penalty
    im = InferenceModel(model_class=ac.BaseModel, model_kwargs=dict(net_kwargs),
                        acyclicity=lambda pen, t, dual: pen * dual,
                        acyclicity_pow_iters=ac.ACYC_POWER_ITERS, mask_diag=True)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.lamb(lambda _: jnp.array(lr)))
    updater_kwargs = dict(acyclicity_dual_lr=UPSTREAM_DUAL_LR, acyclicity_inner_step=inner,
                          acyclicity_burnin=burnin, acyclicity_warmup=True, polyak_rate=polyak)
    updater = Updater(net_init=net.init, loss_fn=make_loss(net, im, args.chunk), opt=opt,
                      **updater_kwargs)

    kwargs_record = {
        "neural_net_kwargs": net_kwargs,
        "inference_model_kwargs": {"train_p_obs_only": 1.0, "acyclicity": "penalty_times_dual",
                                   "acyclicity_pow_iters": ac.ACYC_POWER_ITERS, "mask_diag": True},
        "updater": updater_kwargs,
        "optimizer": {"name": "lamb", "lr": lr, "grad_clip": 1.0},
        "train_script_kwargs": vars(args),
        "schedule_scale": {"r": r, "upstream_steps": UPSTREAM_STEPS,
                           "burnin": burnin, "inner_step": inner, "polyak": polyak},
        "upstream_commit": ac.UPSTREAM_COMMIT,
    }
    (out / "kwargs.json").write_text(json.dumps(kwargs_record, indent=2))

    stream = BatchStream(Path(args.corpus) / "train", args.batch, args.n_min, args.n_max,
                         seed=args.seed, standardize_data=not args.no_standardize)
    it = iter(stream)
    first = to_batch(next(it))

    state = updater.init(random.PRNGKey(args.seed), first["x"][:2])
    ckpts = sorted(out.glob("checkpoint_*.pkl"))
    if ckpts:
        with open(ckpts[-1], "rb") as f:
            state = jax.device_put(pickle.load(f))
        print(f"resumed from {ckpts[-1].name} at step {int(state.step)}", flush=True)
    n_params = sum(x.size for x in jax.tree_util.tree_leaves(state.params))
    print(f"parameters: {n_params}  lr={lr:.3e}  burnin={burnin} inner={inner} "
          f"polyak={polyak:.2e}", flush=True)

    @jax.jit
    def val_logits(params, x, n_valid):
        return net.apply(params, random.PRNGKey(0), x, False, n_valid, args.chunk)

    val = [(n, to_batch(b)) for n, b in make_val_batches(args.corpus, args.batch,
                                                          args.val_datasets,
                                                          args.no_standardize)]

    t0, last_save = time.time(), time.time()
    batch = first
    with open(out / "metrics.jsonl", "a") as log:
        while int(state.step) < args.steps:
            t = int(state.step)
            state, logs = updater.update(state, batch, t)
            step = t + 1
            if step % LOG_EVERY == 0:
                rec = {"step": step, **{k: float(v) for k, v in logs.items()},
                       "elapsed_s": time.time() - t0}
                log.write(json.dumps(rec) + "\n"); log.flush(); print(rec, flush=True)
            if step % args.val_every == 0 or step == args.steps:
                res = {}
                for n, vb in val:
                    lg = val_logits(state.params, vb["x"], vb["n_valid"])
                    g = vb["g"]
                    d = g.shape[-1]
                    nll = -(g * jax.nn.log_sigmoid(lg) + (1 - g) * jax.nn.log_sigmoid(-lg))
                    nll = set_diagonal(nll, 0.0).sum((-1, -2)) / (d * (d - 1))
                    res.setdefault(n, []).extend(np.asarray(nll).tolist())
                rec = {"step": step, **{f"val_edge_nll_n{n}": float(np.mean(v))
                                        for n, v in res.items()}}
                log.write(json.dumps(rec) + "\n"); log.flush(); print(rec, flush=True)
            if time.time() - last_save > 60 * args.save_every_min or step == args.steps:
                save_state(out, state, step)
                last_save = time.time()
            if (time.time() - t0) / 60 > args.max_minutes:
                save_state(out, state, step)
                print("max-minutes reached; exiting for resume", flush=True)
                return
            batch = to_batch(next(it))

    (out / "DONE").write_text(json.dumps({"steps": args.steps, "wall_s": time.time() - t0}))


if __name__ == "__main__":
    main()
