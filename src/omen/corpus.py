'''
Corpus module for OMEN: writes a meta-training corpus shared by OMEN and BCNP.

Layout (BCNP's MultipleFileDataset reads ``data`` and ``label``; OMEN also
reads ``order``):

    <out>/<name>/train/shard_0000.hdf5   data  [S, N, D] float32
                                         label [S, D, D] float32 (i -> j)
                                         order [S, D] int16 (simulator order)
    <out>/<name>/val/shard_0000.hdf5
    <out>/<name>/manifest.json           spec, seed namespace, per-shard sha256

The seed of dataset ``index`` of a shard is
``stable_seed(CORPUS_SEED_NAMESPACE, name, split, shard, index)``, which is
disjoint by construction from the benchmark's test seeds.  Each shard is
written to a temporary file and renamed, so an interrupted job resumes by
skipping completed shards.

Usage:
    python -m omen.corpus --out DIR --name linear_p25 --mechanism linear \\
        --p 25 --m-min 25 --m-max 50 --train-datasets 500000 \\
        --val-datasets 2000 --shard-size 20000 --workers 32

Author: Shrenik Zinage
'''

import argparse
import hashlib
import json
import os
from dataclasses import asdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import h5py

from .simulator import (
    SimSpec,
    simulate,
    stable_seed,
    is_compatible,
)

# =============================================================================
# Seed Namespace
# =============================================================================
# First component of the string that is hashed into the seed of every corpus
# dataset.  It is the paper's seed namespace and carries the method's former
# name: it is FROZEN.  Changing this string changes every dataset of every
# meta-training corpus, so regenerated corpora (and models trained on them)
# would no longer be the paper's.  It is also recorded in each manifest.json.
CORPUS_SEED_NAMESPACE = "acorn-corpus"


# =============================================================================
# Shard Writing
# =============================================================================

def _one(args):
    """
    Simulates one corpus dataset (worker function of the process pool).

    Args:
        args: Tuple (spec, name, split, shard, index)

    Returns:
        data [N, D] float32, label [D, D] float32 (i -> j), order [D] int16
    """
    spec, name, split, shard, i = args
    X, G, order = simulate(spec, stable_seed(CORPUS_SEED_NAMESPACE, name, split, shard, i))
    assert is_compatible(G, order), "simulated order is not a topological order of the graph"
    return X, G.astype(np.float32), order.astype(np.int16)


def write_shard(path: Path, spec: SimSpec, name, split, shard, size, workers):
    """
    Simulates one shard in parallel and writes it atomically.

    Args:
        path: Destination ``shard_NNNN.hdf5``
        spec: Simulator specification
        name: Corpus name (part of the seed)
        split: "train" or "val" (part of the seed)
        shard: Shard index (part of the seed)
        size: Number of datasets in the shard
        workers: Number of simulator processes
    """
    tmp = path.with_suffix(".tmp")
    with Pool(workers) as pool:
        rows = pool.map(_one, [(spec, name, split, shard, i) for i in range(size)], chunksize=64)
    with h5py.File(tmp, "w") as f:
        # One dataset per HDF5 chunk, so random access reads one chunk
        f.create_dataset("data", data=np.stack([r[0] for r in rows]),
                         chunks=(1, spec.n, spec.p))
        f.create_dataset("label", data=np.stack([r[1] for r in rows]),
                         chunks=(1, spec.p, spec.p))
        f.create_dataset("order", data=np.stack([r[2] for r in rows]), chunks=(1, spec.p))
        f.attrs["spec"] = json.dumps(asdict(spec))
    os.replace(tmp, path)


def sha256(path: Path) -> str:
    """Returns the SHA-256 hex digest of a file, read in 16 MB blocks."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


# =============================================================================
# Command Line
# =============================================================================

def main(prog=None):
    """
    Writes the train and val splits of one corpus and its manifest.

    Args:
        prog: Program name shown in the help text
    """
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Write a meta-training corpus (HDF5 shards and a manifest).")
    parser.add_argument("--out", required=True, help="directory that holds the corpora")
    parser.add_argument("--name", required=True, help="corpus name (part of every seed)")
    parser.add_argument("--mechanism", default="linear", help="linear | nonlinear | mim | gp | nig")
    parser.add_argument("--graph", default="er", help="er | sf | er_bern")
    parser.add_argument("--p", type=int, required=True, help="number of variables")
    parser.add_argument("--m-min", type=int, required=True, help="minimum number of edges")
    parser.add_argument("--m-max", type=int, required=True, help="maximum number of edges")
    parser.add_argument("--n", type=int, default=1000, help="observations per dataset")
    parser.add_argument("--train-datasets", type=int, default=500000)
    parser.add_argument("--val-datasets", type=int, default=2000)
    parser.add_argument("--shard-size", type=int, default=20000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--rho", type=float, default=0.3, help="edge probability of er_bern")
    parser.add_argument("--no-standardize", action="store_true", help="store raw data")
    args = parser.parse_args()

    spec = SimSpec(p=args.p, m_min=args.m_min, m_max=args.m_max, mechanism=args.mechanism,
                   graph=args.graph, n=args.n, rho=args.rho,
                   standardize=not args.no_standardize)
    root = Path(args.out) / args.name
    manifest = {
        "name": args.name,
        "spec": asdict(spec),
        "seed_namespace": CORPUS_SEED_NAMESPACE,
        "shards": {},
    }
    for split, total in (("train", args.train_datasets), ("val", args.val_datasets)):
        split_dir = root / split
        split_dir.mkdir(parents=True, exist_ok=True)
        size = min(args.shard_size, total)
        assert total % size == 0, \
            "shards must be equal-sized (BCNP MultipleFileDataset assumption)"
        for shard in range(total // size):
            path = split_dir / f"shard_{shard:04d}.hdf5"
            # Resume: a shard that exists is complete (it was renamed into place)
            if not path.exists():
                write_shard(path, spec, args.name, split, shard, size, args.workers)
            manifest["shards"][f"{split}/{path.name}"] = sha256(path)
            print(f"{split} shard {shard} done", flush=True)
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main(prog="python -m omen.corpus")
