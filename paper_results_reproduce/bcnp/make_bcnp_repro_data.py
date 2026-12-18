#!/usr/bin/env python
"""
Generate the BCNP reproduction corpus with BCNP's own generator
===============================================================

We generate the BCNP Table-7 reproduction corpus (Linear, d=20, ER with
exactly 20 edges, N=1000 samples per dataset) with BCNP's OWN generator.

Run with the BCNP interpreter (``$BCNP_PYTHON``) and ``PYTHONPATH=$BCNP_REPO``.
Never on a login node: importing BCNP's ``functions_generator`` pulls in
tensorflow + gpflow.

Generator
---------
``ml2_meta_causal_discovery.datasets.dataset_generators.ClassifyDatasetGenerator``
configured from the shipped
``datasets/data/synth_training_data/linear_20var_ER20/train/graph_args.json``:
function_generator="linear", graph_type=["ER"],
graph_degrees=list(range(lower, upper+1)) = [20] (== exact edge count s0 for
ER, ``causal_graph_generator.py:31``: ``ig.Graph.Erdos_Renyi(n=d, m=s0)``),
num_variables=20, num_samples=1000.

``generate_next_dataset()`` is a Python *generator* that yields one tuple
``(target_data [B, N, D] float64, causal_graphs [B, D, D] float64)`` for
``B = self.batch_size``; the linear path is pure numpy at run time (no TF
call), but the module import needs TF/gpflow (``functions_generator.py:34-37``).

Layout (readable by ``train_causal_classify.py:36-46`` unchanged)
-----------------------------------------------------------------
``<WORK>/datasets/data/synth_training_data/<data_file>/{train,val,test}/
<data_file>_<split>_<k>.hdf5`` with datasets ``data`` [S, N, D] and
``label`` [S, D, D] (same names/dtypes as ``create_save_synth_data.py:48-50``),
contiguous, uncompressed.  All shards of a split have the same size
(``MultipleFileDataset`` assumes it, ``datautils.py:174-175``).

Seeding (adaptation -- upstream seeds only numpy, with the shard index, see
``create_save_synth_data.py:39``)
-----------------------------------------------------------------------
Per shard, ``seed = 10_000_000 * base_seed + 1_000_000 * SPLIT_CODE[split] +
shard_index`` (train=1, val=2, test=3, so namespaces are disjoint for
shard_index < 10^6), and the SAME integer seeds numpy's legacy global RNG,
python ``random`` (python-igraph draws its ER graphs from ``random`` by
default -- we set that explicitly) and torch.  Generation is done in chunks of
``--chunk`` datasets through one generator instance; the generator makes no
per-batch RNG draws (``dataset_generators.py:208-251``), so the chunked
output is identical to a single ``batch_size = shard_size`` call.

Atomicity: each shard is written to ``<name>.hdf5.part`` (suffix != .hdf5, so
the trainer never picks it up) and ``os.replace``d into place after a
validation pass; existing complete shards are skipped.

Usage
-----
    One Slurm array task per train shard:

    $BCNP_PYTHON make_bcnp_repro_data.py --split train --num-shards 25 \\
        --shard-size 20000 --start $SLURM_ARRAY_TASK_ID --shards 1

Outputs
-------
    <work_dir>/datasets/data/synth_training_data/<data_file>/<split>/
        <data_file>_<split>_<k>.hdf5   -- one shard: ``data`` and ``label``
        graph_args.json                -- generator config and seed rule

Author: Shrenik Zinage
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bcnp_paths as P  # noqa: E402

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
#: Split code inside the shard seed.
SPLIT_CODE = {"train": 1, "val": 2, "test": 3}

#: Paper / Table-7 defaults per split: (num_shards, shard_size).
SPLIT_DEFAULTS = {
    "train": (25, 20_000),   # 500,000 datasets (App. B.2, main.tex:861)
    "val": (1, 1_000),
    "test": (1, 25),         # "Each test set contains 25 datasets" (main.tex:862)
}


# ---------------------------------------------------------------------------
# Seeding
# ---------------------------------------------------------------------------
def shard_seed(base_seed: int, split: str, shard_idx: int) -> int:
    """
    Returns the seed of one shard.

    Args:
        base_seed: Base seed of the corpus
        split: ``"train"``, ``"val"`` or ``"test"``
        shard_idx: Shard index within the split

    Returns:
        10^7 * base_seed + 10^6 * SPLIT_CODE[split] + shard_idx
    """
    if not (0 <= shard_idx < 1_000_000):
        raise ValueError("Shard index must be in [0, 10^6) to keep seed namespaces disjoint.")
    s = 10_000_000 * int(base_seed) + 1_000_000 * SPLIT_CODE[split] + int(shard_idx)
    if s >= 2 ** 32:
        raise ValueError("Seed overflow for numpy legacy RNG; use a smaller --base-seed.")
    return s


def seed_everything(seed: int) -> None:
    """Seeds numpy's legacy global RNG, Python ``random`` (used by igraph) and torch."""
    import igraph as ig
    import torch

    np.random.seed(seed)
    random.seed(seed)
    # python-igraph's default RNG *is* the `random` module; make it explicit so
    # the ER edge draws (causal_graph_generator.py:31) follow `seed`.
    ig.set_random_number_generator(random)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# Generator configuration and checks
# ---------------------------------------------------------------------------
def load_graph_args(path: Path) -> Dict:
    """
    Reads a BCNP ``graph_args.json`` and adds the list forms the generator takes.

    Args:
        path: The JSON file

    Returns:
        The file's content plus ``graph_type_list`` and ``graph_degrees_list``
    """
    with open(path) as f:
        ga = json.load(f)
    gt = ga["graph_type"]
    ga["graph_type_list"] = list(gt) if isinstance(gt, (list, tuple)) else [gt]
    ga["graph_degrees_list"] = list(
        range(int(ga["graph_degrees_lower"]), int(ga["graph_degrees_upper"]) + 1)
    )
    return ga


def _is_dag(adj: np.ndarray) -> bool:
    """Kahn's algorithm on a 0/1 matrix (A[i,j]=1 means i->j)."""
    a = adj.astype(bool).copy()
    indeg = a.sum(axis=0)
    remaining = np.ones(a.shape[0], dtype=bool)
    while remaining.any():
        src = np.where(remaining & (indeg == 0))[0]
        if src.size == 0:
            return False
        for s in src:
            remaining[s] = False
            indeg = indeg - a[s]
            a[s] = False
    return True


def shard_is_complete(path: Path, size: int, n: int, d: int) -> bool:
    """
    Tells whether a shard file exists, has the expected shapes and was closed
    with the ``complete`` attribute.

    Args:
        path: Shard file
        size: Expected number of datasets
        n: Expected samples per dataset
        d: Expected number of variables

    Returns:
        True if the shard can be skipped
    """
    if not path.exists():
        return False
    import h5py

    try:
        with h5py.File(path, "r") as f:
            ok = (
                f["data"].shape == (size, n, d)
                and f["label"].shape == (size, d, d)
                and bool(f.attrs.get("complete", False))
            )
        return ok
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Shard writer
# ---------------------------------------------------------------------------
def write_shard(
    out_path: Path,
    *,
    split: str,
    shard_idx: int,
    size: int,
    seed: int,
    ga: Dict,
    chunk: int,
    dtype: str,
    expect_edges: Optional[int],
) -> Dict:
    """
    Generates one shard and writes it atomically.

    Args:
        out_path: Target ``.hdf5`` file
        split: ``"train"``, ``"val"`` or ``"test"``
        shard_idx: Shard index within the split
        size: Number of datasets in the shard
        seed: Seed of the shard (``shard_seed``)
        ga: Generator configuration (``load_graph_args``)
        chunk: Datasets generated per generator call (memory bound only)
        dtype: On-disk dtype
        expect_edges: Required edge count of every graph, or None

    Returns:
        The metadata written as HDF5 attributes, plus ``seconds``
    """
    import h5py
    import ml2_meta_causal_discovery.datasets.dataset_generators as dg

    # Cosmetic only: the generator wraps its per-dataset loop in tqdm.trange
    # (dataset_generators.py:208); that floods SLURM logs.  range() iterates
    # identically and tqdm draws no random numbers.
    dg.trange = range

    d = int(ga["num_variables"])
    n = int(ga["num_samples"])
    seed_everything(seed)
    gen = dg.ClassifyDatasetGenerator(
        num_variables=d,
        function_generator=ga["function_generator"],
        batch_size=min(chunk, size),
        num_samples=n,
        graph_type=ga["graph_type_list"],
        graph_degrees=ga["graph_degrees_list"],
    )

    tmp = out_path.with_name(out_path.name + ".part")
    if tmp.exists():
        tmp.unlink()
    t0 = time.time()
    h = hashlib.sha256()
    with h5py.File(tmp, "w") as f:
        dset = f.create_dataset("data", shape=(size, n, d), dtype=dtype)
        lset = f.create_dataset("label", shape=(size, d, d), dtype=dtype)
        done = 0
        while done < size:
            b = min(chunk, size - done)
            gen.batch_size = b
            data, graphs = next(gen.generate_next_dataset())
            assert data.shape == (b, n, d) and graphs.shape == (b, d, d)
            assert np.isfinite(data).all()
            edges = graphs.reshape(b, -1).sum(axis=1)
            if expect_edges is not None and not np.all(edges == expect_edges):
                raise RuntimeError(f"edge counts {np.unique(edges)} != {expect_edges}")
            if not all(_is_dag(g) for g in graphs):
                raise RuntimeError("generator returned a cyclic graph")
            dset[done:done + b] = data.astype(dtype, copy=False)
            lset[done:done + b] = graphs.astype(dtype, copy=False)
            h.update(np.ascontiguousarray(graphs.astype(np.uint8)).tobytes())
            h.update(np.ascontiguousarray(data[:, :8, :]).tobytes())
            done += b
        meta = {
            "split": split,
            "shard_index": shard_idx,
            "seed": seed,
            "seeded": "numpy legacy global + python random (igraph) + torch",
            "generator": ("ml2_meta_causal_discovery.datasets.dataset_generators."
                          "ClassifyDatasetGenerator"),
            "function_generator": ga["function_generator"],
            "graph_type": ga["graph_type_list"],
            "graph_degrees": ga["graph_degrees_list"],
            "num_variables": d,
            "num_samples": n,
            "chunk": chunk,
            "label_convention": "A[i,j]=1 means i->j (functions_generator.py:298,307)",
            "fingerprint_sha256": h.hexdigest(),
        }
        for k, v in meta.items():
            f.attrs[k] = json.dumps(v) if isinstance(v, (list, dict)) else v
        f.attrs["complete"] = True
    os.replace(tmp, out_path)
    meta["seconds"] = round(time.time() - t0, 2)
    return meta


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    """Parses the command line and writes the requested shards."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--work-dir", type=Path, default=P.BCNP_WORK)
    parser.add_argument("--data-file", default=P.REPRO_DATA_FILE)
    parser.add_argument("--graph-args", type=Path, default=P.SHIPPED_GRAPH_ARGS)
    parser.add_argument("--split", choices=sorted(SPLIT_CODE), required=True)
    parser.add_argument("--num-shards", type=int, default=None,
                        help="total shards in this split (default: paper value)")
    parser.add_argument("--shard-size", type=int, default=None,
                        help="datasets per shard (default: paper value)")
    parser.add_argument("--start", type=int, default=None,
                        help="first shard index to write (default: $SLURM_ARRAY_TASK_ID or 0)")
    parser.add_argument("--shards", type=int, default=None,
                        help="how many shards to write from --start (default: all remaining)")
    parser.add_argument("--base-seed", type=int, default=0)
    parser.add_argument("--chunk", type=int, default=500,
                        help="datasets generated per generator call (memory bound only)")
    parser.add_argument("--dtype", default="float64", choices=["float64", "float32"],
                        help="on-disk dtype; upstream wrote float64")
    parser.add_argument("--expect-edges", type=int, default=None,
                        help="assert every graph has exactly this many edges "
                             "(default: graph_degrees if it is a single ER value)")
    parser.add_argument("--force", action="store_true", help="regenerate existing shards")
    args = parser.parse_args(argv)

    ga = load_graph_args(args.graph_args)
    nsh_def, size_def = SPLIT_DEFAULTS[args.split]
    num_shards = args.num_shards or nsh_def
    size = args.shard_size or size_def
    start = args.start
    if start is None:
        start = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
    count = args.shards if args.shards is not None else num_shards - start
    stop = min(num_shards, start + count)
    if start >= num_shards:
        print(f"start={start} >= num_shards={num_shards}; nothing to do")
        return 0

    expect = args.expect_edges
    if expect is None and ga["graph_type_list"] == ["ER"] and len(ga["graph_degrees_list"]) == 1:
        expect = ga["graph_degrees_list"][0]

    out_dir = P.data_dir(args.work_dir, args.data_file) / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    ga_out = out_dir / "graph_args.json"
    if not ga_out.exists():
        rec = {k: v for k, v in ga.items() if not k.endswith("_list")}
        rec.update({
            "source_graph_args": str(args.graph_args),
            "num_shards": num_shards,
            "shard_size": size,
            "base_seed": args.base_seed,
            "seed_rule": ("10_000_000*base_seed + 1_000_000*{train:1,val:2,test:3}[split] "
                          "+ shard_index"),
            "dtype": args.dtype,
        })
        tmp = ga_out.with_suffix(".json.part")
        tmp.write_text(json.dumps(rec, indent=2))
        os.replace(tmp, ga_out)

    print(f"[bcnp-data] split={args.split} shards {start}..{stop - 1} of {num_shards} "
          f"x {size} datasets -> {out_dir}", flush=True)
    for k in range(start, stop):
        out = out_dir / f"{args.data_file}_{args.split}_{k}.hdf5"
        if not args.force and shard_is_complete(out, size, int(ga["num_samples"]),
                                                int(ga["num_variables"])):
            print(f"[bcnp-data] skip existing {out.name}", flush=True)
            continue
        seed = shard_seed(args.base_seed, args.split, k)
        meta = write_shard(
            out, split=args.split, shard_idx=k, size=size, seed=seed, ga=ga,
            chunk=args.chunk, dtype=args.dtype, expect_edges=expect,
        )
        print(f"[bcnp-data] wrote {out.name} seed={seed} {meta['seconds']}s "
              f"({size / max(meta['seconds'], 1e-9):.1f} datasets/s) "
              f"fingerprint={meta['fingerprint_sha256'][:16]}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
