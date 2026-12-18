#!/usr/bin/env python
"""
Train BCNP with its released training script
============================================

We invoke the released
``ml2_meta_causal_discovery/experiments/causal_classification/train_causal_classify.py``
UNCHANGED in a subprocess (BCNP interpreter, ``PYTHONPATH`` = BCNP checkout,
``WANDB_MODE=disabled``).

Hyper-parameters (BCNP paper App. B.3, ``main.tex:977-1000``, and the released
``hx1_large_model.pbs``) -- every one is passed explicitly so nothing silently
falls back to an ``utils/args.py`` default that differs from the paper:

    --decoder probabilistic --num_nodes 20
    --dim_model 512 --dim_feedforward 1024 --nhead 8
    --num_layers_encoder 4 --num_layers_decoder 4
    --batch_size 32 --learning_rate 1e-4 --lr_warmup_ratio 0.1
    --n_perm_samples 100 --sinkhorn_iter 1000
    --max_epochs 2 --optimizer AdamW --weight_decay 1e-5 --seed 0
    --sample_size_min 1000 --sample_size_max 1001

Notes (see ADAPTATIONS.md for line references):
  * ``sample_size_{min,max}`` feed ``np.random.randint(min, max)``
    (``datautils.py:79``), which EXCLUDES max; the args.py default 1000/1000
    would raise.  1000/1001 gives exactly N=1000 every batch (the collate then
    takes a random permutation of the 1000 rows -- order-invariant model).
  * The released code's optimiser default is AdamW (args.py:37-43) with
    weight_decay 1e-5 (args.py:30-36); the paper text says Adam.  We keep the
    released default (AdamW, wd 1e-5) because that is what produced the
    released configs; ``--optimizer Adam`` is available.
  * The released Linear-ER20 config.json has n_perm_samples=200; the paper
    says 100.  Default here: 100 (paper), overridable.
  * The trainer hard-codes CUDA (train_classifier_model.py:135,249,296) and
    bf16 (train_causal_classify.py:59,121): a GPU node is required.
  * No mid-epoch checkpoint / resume exists: a job killed inside epoch e
    loses all of epoch e.

Usage
-----
    $BCNP_PYTHON train_bcnp.py [--data-file NAME] [--run-name NAME] \\
        [--num-nodes D] [--n-perm-samples K] [--max-epochs E] [--dry-run]

Outputs
-------
    <work_dir>/experiments/causal_classification/models/<run_name>/
        config.json                -- written by the trainer before training
        model_<epoch>.pt           -- after EVERY epoch (0-indexed, so
                                      max_epochs=2 gives model_0.pt, model_1.pt)
        train_bcnp_manifest.json   -- command, environment, wall time, checkpoints
    <work_dir>/experiments/causal_classification/results/<run_name>.json
                                   -- the trainer's 500-sample metrics on the
                                      VAL split

Author: Shrenik Zinage
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bcnp_paths as P  # noqa: E402


# ---------------------------------------------------------------------------
# Trainer command
# ---------------------------------------------------------------------------
def build_cmd(args: argparse.Namespace) -> List[str]:
    """
    Builds the command line of BCNP's ``train_causal_classify.py``.

    Args:
        args: Parsed arguments of this script

    Returns:
        The command as a list of strings, every hyper-parameter explicit
    """
    py = str(args.python)
    return [
        py, str(P.BCNP_TRAIN_SCRIPT),
        f"--work_dir={args.work_dir}",
        f"--data_file={args.data_file}",
        f"--run_name={args.run_name}",
        "--decoder=probabilistic",
        f"--num_nodes={args.num_nodes}",
        f"--dim_model={args.dim_model}",
        f"--dim_feedforward={args.dim_feedforward}",
        f"--nhead={args.nhead}",
        f"--num_layers_encoder={args.num_layers_encoder}",
        f"--num_layers_decoder={args.num_layers_decoder}",
        f"--batch_size={args.batch_size}",
        f"--learning_rate={args.learning_rate}",
        f"--lr_warmup_ratio={args.lr_warmup_ratio}",
        f"--optimizer={args.optimizer}",
        f"--weight_decay={args.weight_decay}",
        f"--n_perm_samples={args.n_perm_samples}",
        f"--sinkhorn_iter={args.sinkhorn_iter}",
        f"--max_epochs={args.max_epochs}",
        f"--num_workers={args.num_workers}",
        f"--seed={args.seed}",
        f"--sample_size_min={args.sample_size_min}",
        f"--sample_size_max={args.sample_size_max}",
    ]


# ---------------------------------------------------------------------------
# Checks before training
# ---------------------------------------------------------------------------
def preflight(args: argparse.Namespace) -> Dict:
    """
    Runs the checks the trainer itself does not do (it fails late or silently).

    Args:
        args: Parsed arguments of this script

    Returns:
        Per-split shard counts and shapes, the steps per epoch, the total
        steps and the warm-up steps

    Raises:
        SystemExit: If a split has no shards, unequal shard sizes,
            inconsistent shapes, more variables than ``--num-nodes``, or an
            invalid sample-size range
    """
    import h5py  # BCNP env has h5py 3.7

    info = {}
    ddir = P.data_dir(args.work_dir, args.data_file)
    for split in ("train", "val"):
        files = sorted(p for p in (ddir / split).iterdir() if p.suffix == ".hdf5")
        if not files:
            raise SystemExit(f"no .hdf5 shards in {ddir / split}")
        sizes, shapes = [], set()
        for fp in files:
            with h5py.File(fp, "r") as f:
                sizes.append(f["data"].shape[0])
                shapes.add(tuple(f["data"].shape[1:]))
                if f["label"].shape != (f["data"].shape[0],) + (f["data"].shape[2],) * 2:
                    raise SystemExit(f"{fp}: label shape {f['label'].shape} inconsistent")
        if len(set(sizes)) != 1:
            # MultipleFileDataset indexes with idx // size_of_first_file
            # (datautils.py:175,186-187): unequal shards silently mis-index.
            raise SystemExit(f"{split}: unequal shard sizes {sorted(set(sizes))}")
        if len(shapes) != 1:
            raise SystemExit(f"{split}: inconsistent [N, D] {shapes}")
        (n, d), = shapes
        if d > args.num_nodes:
            raise SystemExit(f"{split}: D={d} > num_nodes={args.num_nodes}")
        if not (1 <= args.sample_size_min < args.sample_size_max <= n + 1):
            raise SystemExit(
                f"sample_size_min/max={args.sample_size_min}/{args.sample_size_max} invalid "
                f"for N={n} (np.random.randint(min, max) excludes max)")
        info[split] = {"num_files": len(files), "datasets": int(sum(sizes)), "N": n, "D": d}
    # Ceiling division: the DataLoader keeps the last partial batch
    steps_per_epoch = -(-info["train"]["datasets"] // args.batch_size)
    info["steps_per_epoch"] = steps_per_epoch
    info["total_steps"] = steps_per_epoch * args.max_epochs
    info["lr_warmup_steps"] = int(args.lr_warmup_ratio * steps_per_epoch * args.max_epochs)
    return info


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    """Parses the command line, runs the trainer and writes the manifest."""
    parser = argparse.ArgumentParser(description="Run BCNP's train_causal_classify.py unchanged.")
    parser.add_argument("--python", type=Path, default=P.BCNP_PYTHON)
    parser.add_argument("--work-dir", type=Path, default=P.BCNP_WORK)
    parser.add_argument("--data-file", default=P.REPRO_DATA_FILE)
    parser.add_argument("--run-name", default=P.REPRO_RUN_NAME)
    parser.add_argument("--num-nodes", type=int, default=20)
    parser.add_argument("--dim-model", type=int, default=512)
    parser.add_argument("--dim-feedforward", type=int, default=1024)
    parser.add_argument("--nhead", type=int, default=8)
    parser.add_argument("--num-layers-encoder", type=int, default=4)
    parser.add_argument("--num-layers-decoder", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--lr-warmup-ratio", type=float, default=0.1)
    parser.add_argument("--optimizer", default="AdamW",
                        help="torch.optim class name (released default AdamW)")
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--n-perm-samples", type=int, default=100)
    parser.add_argument("--sinkhorn-iter", type=int, default=1000)
    parser.add_argument("--max-epochs", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sample-size-min", type=int, default=1000)
    parser.add_argument("--sample-size-max", type=int, default=1001)
    parser.add_argument("--dry-run", action="store_true", help="print the command and exit")
    parser.add_argument("--skip-preflight", action="store_true")
    args = parser.parse_args(argv)

    cmd = build_cmd(args)
    env = P.bcnp_subprocess_env()
    print("[train_bcnp] cmd:", " ".join(shlex.quote(c) for c in cmd), flush=True)
    if args.dry_run:
        return 0
    info = {} if args.skip_preflight else preflight(args)
    print("[train_bcnp] preflight:", json.dumps(info), flush=True)

    mdir = P.model_dir(args.work_dir, args.run_name)
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(P.BCNP_EXP_DIR), env=env)
    wall = time.time() - t0
    ckpts = sorted(p.name for p in mdir.glob("model_*.pt")) if mdir.exists() else []
    manifest = {
        "cmd": cmd,
        "cwd": str(P.BCNP_EXP_DIR),
        "env": {k: env[k] for k in ("PYTHONPATH", "WANDB_MODE")},
        "returncode": proc.returncode,
        "wall_seconds": round(wall, 1),
        "preflight": info,
        "model_dir": str(mdir),
        "checkpoints": ckpts,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }
    if mdir.exists():
        (mdir / "train_bcnp_manifest.json").write_text(json.dumps(manifest, indent=2))
    print("[train_bcnp] manifest:", json.dumps(manifest), flush=True)
    if proc.returncode != 0:
        return proc.returncode
    if not ckpts:
        print("[train_bcnp] ERROR: trainer exited 0 but wrote no model_*.pt", flush=True)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
