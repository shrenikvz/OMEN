'''
Training module for OMEN: meta-training by exact joint maximum likelihood on
simulator orders.

The loss is the mean over the batch of -log q(pi, G | X) / D (teacher forced;
no sampling, Sinkhorn, or straight-through estimator).  Optimizer settings
follow BCNP's protocol (App. B.3 and the released trainer): Adam(W) at 1e-4
with a linear warmup over 10% of the steps and no decay, gradient clipping at
1.0, batch 32, bf16 activations.  Checkpoints are written atomically every
``--save-every-min`` minutes and the run resumes from the latest one, so the
job survives preemption.

Ablations of the decoder and objective live in omen.ablations and reuse this
loop.

Usage:
    python -m omen.train --corpus DIR/linear_p25 --out RUN_DIR \\
        --steps 31250 --batch 32

Files written to RUN_DIR:
    config.json     {"omen": OMENConfig fields, "train": command-line values}
    ckpt.msgpack    resumable state (parameters, optimizer state, step)
    metrics.jsonl   one JSON record per 100 steps and per validation pass
    final.msgpack   state after the last step
    DONE            {"steps", "wall_s"}, written last

Author: Shrenik Zinage
'''

import argparse
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
import jax.random as jrand
from flax import serialization
import optax

from .data import (
    BatchStream,
    Corpus,
    pad_batch,
    standardize,
)
from .model import OMEN, OMENConfig

# =============================================================================
# Constants
# =============================================================================
LOG_EVERY = 100                 # Steps between training records in metrics.jsonl
VAL_SAMPLE_SIZES = (100, 1000)  # Rows per dataset of the two validation sets
VAL_SEED = 12345                # Seed of the validation row subsampling


# =============================================================================
# Model, Optimizer and Loss
# =============================================================================

def build(cfg_kwargs):
    """
    Builds the configuration and the module.

    Args:
        cfg_kwargs: Overrides of the OMENConfig defaults

    Returns:
        cfg: OMENConfig
        model: OMEN module
    """
    cfg = OMENConfig(**cfg_kwargs)
    return cfg, OMEN(cfg)


def make_optimizer(lr, steps, warmup_frac, weight_decay, clip):
    """
    Creates AdamW with a linear warmup, a constant rate afterwards, and
    gradient clipping by global norm.

    Args:
        lr: Learning rate after the warmup
        steps: Total number of training steps
        warmup_frac: Fraction of the steps spent on the linear warmup
        weight_decay: AdamW weight decay
        clip: Maximum global gradient norm

    Returns:
        optax.GradientTransformation
    """
    warmup_steps = max(1, int(warmup_frac * steps))
    schedule = optax.join_schedules(
        [optax.linear_schedule(0.0, lr, warmup_steps), optax.constant_schedule(lr)],
        [warmup_steps],
    )
    return optax.chain(
        optax.clip_by_global_norm(clip),
        optax.adamw(schedule, weight_decay=weight_decay),
    )


def joint_loss(params, model, batch):
    """
    Exact negative log-likelihood of the simulator's (order, graph) pairs,
    per node.

    Args:
        params: Model parameters
        model: OMEN module
        batch: Dict with ``x`` [B, N, D], ``n_valid`` [B], ``d_valid`` [B],
            ``order`` [B, D] and ``graph`` [B, D, D]

    Returns:
        Mean over the batch of -log q(pi, G | X) / D (scalar)
    """
    log_prob = model.apply(params, batch["x"], batch["n_valid"], batch["d_valid"],
                           batch["order"], batch["graph"])
    return -jnp.mean(log_prob / batch["d_valid"])


def save_ckpt(path: Path, state):
    """
    Writes a training state atomically (temporary file, then rename), so a
    job killed while saving never leaves a truncated checkpoint.

    Args:
        path: Destination file
        state: Dict with ``params``, ``opt`` and ``step``
    """
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(serialization.to_bytes(state))
    os.replace(tmp, path)


def make_val_batches(corpus_dir, batch_size, num_datasets, no_standardize):
    """
    Builds the fixed validation batches, once, at two sample sizes.

    Args:
        corpus_dir: Corpus directory (its ``val`` split is read)
        batch_size: Datasets per batch
        num_datasets: Number of validation datasets to use
        no_standardize: Feed raw data instead of standardized data

    Returns:
        List of (sample size, batch dict) pairs
    """
    val_corpus = Corpus(Path(corpus_dir) / "val")
    val_rng = np.random.default_rng(VAL_SEED)
    val_batches = []
    for n in VAL_SAMPLE_SIZES:
        for start in range(0, min(num_datasets, val_corpus.total), batch_size):
            Xs, Gs, Os = [], [], []
            for i in range(start, min(start + batch_size, val_corpus.total)):
                X, G, O = val_corpus.get(i)
                rows = val_rng.choice(X.shape[0], size=min(n, X.shape[0]), replace=False)
                Xs.append(X[rows] if no_standardize else standardize(X[rows]))
                Gs.append(G)
                Os.append(O)
            x, n_valid, d_valid = pad_batch(Xs)
            batch = dict(x=x, n_valid=n_valid, d_valid=d_valid,
                         graph=np.stack(Gs).astype(bool), order=np.stack(Os))
            val_batches.append((n, batch))
    return val_batches


# =============================================================================
# Command Line
# =============================================================================

def main(prog=None):
    """
    Runs (or resumes) one meta-training job.

    Args:
        prog: Program name shown in the help text
    """
    # NOTE: the namespace of parsed arguments is stored as the "train" entry
    # of config.json and read back by omen.infer (``no_standardize``), so the
    # flag names below are a file format.  Do not rename them.
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Meta-train OMEN by exact joint maximum likelihood.")
    parser.add_argument("--corpus", required=True, help="corpus directory (omen.corpus)")
    parser.add_argument("--out", required=True, help="run directory")
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--warmup-frac", type=float, default=0.1)
    parser.add_argument("--clip", type=float, default=1.0)
    parser.add_argument("--n-min", type=int, default=10)
    parser.add_argument("--n-max", type=int, default=1001)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-every-min", type=float, default=20.0)
    parser.add_argument("--val-every", type=int, default=2000)
    parser.add_argument("--val-datasets", type=int, default=512)
    parser.add_argument("--config", default="{}", help="JSON overrides for OMENConfig")
    parser.add_argument("--no-standardize", action="store_true",
                        help="feed raw data (exact-posterior benchmark only)")
    parser.add_argument("--loss", choices=["joint", "marginal"], default="joint",
                        help="joint: exact NLL on simulator orders (OMEN); "
                             "marginal: ablation of the joint objective (omen.ablations)")
    parser.add_argument("--perm-samples", type=int, default=8,
                        help="orders per dataset for --loss marginal")
    parser.add_argument("--max-minutes", type=float, default=1e9,
                        help="exit cleanly (resumable) after this wall time")
    args = parser.parse_args()

    # === Run directory and configuration ===
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg, model = build(json.loads(args.config))
    config_record = {"omen": asdict(cfg), "train": vars(args)}
    (out / "config.json").write_text(json.dumps(config_record, indent=2))

    # === Data stream, parameters and optimizer ===
    stream = BatchStream(Path(args.corpus) / "train", args.batch, args.n_min, args.n_max,
                         seed=args.seed, standardize_data=not args.no_standardize)
    batch_iter = iter(stream)
    first = next(batch_iter)
    key = jrand.PRNGKey(args.seed)
    # Flax needs a forward pass to create the parameters; two datasets suffice
    params = model.init(key, first["x"][:2], first["n_valid"][:2], first["d_valid"][:2],
                        first["order"][:2], first["graph"][:2])
    opt = make_optimizer(args.lr, args.steps, args.warmup_frac, args.weight_decay, args.clip)
    state = {"params": params, "opt": opt.init(params), "step": 0}

    # === Resume from the latest checkpoint, if any ===
    ckpt_path = out / "ckpt.msgpack"
    if ckpt_path.exists():
        state = serialization.from_bytes(state, ckpt_path.read_bytes())
        print(f"resumed at step {int(state['step'])}", flush=True)
    n_params = sum(x.size for x in jax.tree_util.tree_leaves(state["params"]))
    print(f"parameters: {n_params}", flush=True)

    # === Loss and jitted steps ===
    if args.loss == "joint":
        def loss_fn(params, batch, key):
            return joint_loss(params, model, batch)
    else:
        from .ablations import marginal_loss

        def loss_fn(params, batch, key):
            return marginal_loss(params, model, batch, key, args.perm_samples)[0]

    @jax.jit
    def train_step(params, opt_state, batch, key):
        """One optimizer step; returns (params, opt_state, loss, grad norm)."""
        loss, grads = jax.value_and_grad(loss_fn)(params, batch, key)
        updates, opt_state = opt.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), opt_state, loss, optax.global_norm(grads)

    @jax.jit
    def eval_log_prob(params, batch):
        """Teacher-forced log q(pi, G | X) of a validation batch [B]."""
        return model.apply(params, batch["x"], batch["n_valid"], batch["d_valid"],
                           batch["order"], batch["graph"])

    # Fixed validation batches at two sample sizes, built once from the val split.
    val_batches = make_val_batches(args.corpus, args.batch, args.val_datasets,
                                   args.no_standardize)

    # === Training loop ===
    # metrics.jsonl is opened in append mode and flushed after every record,
    # so a resumed run continues the same log and a killed run loses nothing.
    with open(out / "metrics.jsonl", "a") as log:
        t0 = time.time()
        last_save = time.time()
        batch = first
        while int(state["step"]) < args.steps:
            # The step key is derived from the step index, so a resumed run
            # uses the same keys as an uninterrupted one.
            step_key = jrand.fold_in(key, int(state["step"]))
            params, opt_state, loss, grad_norm = train_step(
                state["params"], state["opt"], batch, step_key)
            state = {"params": params, "opt": opt_state, "step": int(state["step"]) + 1}
            step = state["step"]

            # Training record
            if step % LOG_EVERY == 0:
                record = {"step": step, "loss": float(loss), "grad_norm": float(grad_norm),
                          "elapsed_s": time.time() - t0}
                log.write(json.dumps(record) + "\n")
                log.flush()
                print(record, flush=True)

            # Validation: per-node NLL at each validation sample size
            if step % args.val_every == 0 or step == args.steps:
                nll_by_size = {}
                for n, val_batch in val_batches:
                    log_prob = np.asarray(eval_log_prob(state["params"], val_batch))
                    nll_by_size.setdefault(n, []).extend(list(-log_prob / val_batch["d_valid"]))
                record = {"step": step,
                          **{f"val_nll_per_node_n{n}": float(np.mean(v))
                             for n, v in nll_by_size.items()}}
                log.write(json.dumps(record) + "\n")
                log.flush()
                print(record, flush=True)

            # Periodic checkpoint, and a clean exit before the wall-time limit
            if time.time() - last_save > 60 * args.save_every_min or step == args.steps:
                save_ckpt(ckpt_path, state)
                last_save = time.time()
            if (time.time() - t0) / 60 > args.max_minutes:
                save_ckpt(ckpt_path, state)
                print("max-minutes reached; exiting for resume", flush=True)
                return
            batch = next(batch_iter)

    save_ckpt(out / "final.msgpack", state)
    (out / "DONE").write_text(json.dumps({"steps": args.steps, "wall_s": time.time() - t0}))


if __name__ == "__main__":
    main(prog="python -m omen.train")
