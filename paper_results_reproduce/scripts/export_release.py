#!/usr/bin/env python
"""
Write the release bundles from the workspace
============================================

Two archives hold what a reader needs to reproduce the paper without
recomputing everything.  Both extract into the workspace ($OMEN_WORK).

``omen-paper-results.tar.gz`` -- the stored results (a few megabytes; kept in
the repository at ``paper_results_reproduce/results/``).  With it, every
table and figure can be regenerated without a GPU:

    * results/analysis/      the summaries the tables and figures read
    * results/bench/index/   index files of the final runs (SHA-256 of every
                             replicate file)
    * results/bench/final/   per-replicate results of the eight methods and
                             the four ablations, the SynTReN cells included
    * results/bench/timing/  the timing replicates of the cost table
    * results/bench/search/  per-replicate results of the hyperparameter
                             search (read by select_configs.py)
    * results/exact/final/   the enumerable benchmark
    * results/pilot/dibs_beta_scaled/   the DiBS rerun at N = 10,000
    * results/bcnp_repro*/   the check of our BCNP training against its paper
    * results/corpora/       manifests of the meta-training corpora
    * benchmark/cell_lists/  the cell lists of the final and timing runs
    * SHA256SUMS-results.txt at the top level, listing every other member

  Per-replicate console logs (``*.log``) are left out: they are not read by
  any script and contain machine paths.

Both archives are written reproducibly: members sorted by name, owner and
group zeroed, and (results bundle) one fixed modification time, so the same
workspace always gives the same bytes.  No script depends on the
modification time of a result file.

``omen-paper-checkpoints.tar`` -- every trained model the paper evaluates
(about 1.5 GB; a release asset, too large for git), under
``results/meta_train/`` with a ``SHA256SUMS`` file:

    * omen_linear_p25, omen_nonlinear_p25    the two OMEN models
    * abl_p25/abl_{pl,oi,k1,marginal}        the four ablations at m = 25
    * exact/{omen_full,abl_*}                the six models of the enumerable
                                             benchmark
    * bcnp/<run>                             the four BCNP models (PyTorch)

  A training checkpoint holds the parameters, the optimizer state and the
  step; inference reads only the parameters (``omen.infer.load``), so each
  exported ``final.msgpack`` keeps ``{"params": ...}`` and is a third of the
  size.  The parameter values are copied unchanged.  Paths of the training
  run in ``config.json`` are reduced to their last component.

``omen-paper-avici-checkpoints.tar`` -- the four AVICI models (a second
release asset, added with the AVICI baseline), under
``results/meta_train/avici/`` with a ``SHA256SUMS`` file:

    * avici_linear_p25, avici_nonlinear_p25   AVICI at m = 25
    * avici_exact_p5, avici_exact_p5_raw      the enumerable benchmark,
                                              standardized and raw input

  Each keeps the upstream layout (``checkpoint_<step>.pkl`` and
  ``kwargs.json``, read by ``avici_bench.avici_core.load``).  The training
  pickle holds upstream AVICI objects and the optimizer state; the exported
  pickle is ``{"params": ...}`` with numpy arrays, so it loads without the
  ``avici`` package and is a third of the size.  The parameter values are
  copied unchanged.  Paths in ``kwargs.json`` are reduced to their last
  component.

Usage
-----
    python export_release.py [--out $OMEN_WORK/dist]
        [--only results|checkpoints|avici-checkpoints]

Outputs
-------
    <out>/omen-paper-results.tar.gz, <out>/SHA256SUMS-results.txt
    <out>/omen-paper-checkpoints.tar
    <out>/omen-paper-avici-checkpoints.tar

Author: Shrenik Zinage
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import shutil
import sys
import tarfile
from pathlib import Path
from typing import List

# ---------------------------------------------------------------------------
# Path plumbing: paper_results_reproduce/ holds paths.py and the fair package;
# src/ holds omen and other_algorithms/codes_jax/svidag holds the SVI-DAG
# baseline; the fair package imports both.
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paths import REPO, RESULTS, WORK  # noqa: E402

sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "other_algorithms" / "codes_jax" / "svidag"))

# ---------------------------------------------------------------------------
# Configuration: checkpoints bundle
# ---------------------------------------------------------------------------
META_TRAIN = RESULTS / "meta_train"
OMEN_RUNS = (["omen_linear_p25", "omen_nonlinear_p25"]
             + [f"abl_p25/{name}" for name in ("abl_pl", "abl_oi", "abl_k1", "abl_marginal")]
             + [f"exact/{name}" for name in ("omen_full", "abl_pl", "abl_oi", "abl_k1",
                                             "abl_marginal", "abl_bcnp_like")])
BCNP_RUNS = ["bcnp_shared_linear_p25_nps200", "bcnp_shared_nonlinear_p25_nps200",
             "bcnp_exact_p5_nps200",
             "bcnp_probabilistic_linear_20var_ER20_repro_NH8_NE4_ND4_DM512_DF1024_BS32_NPS200"]
AVICI_RUNS = ["avici_linear_p25", "avici_nonlinear_p25", "avici_exact_p5", "avici_exact_p5_raw"]

# ---------------------------------------------------------------------------
# Configuration: results bundle (paths relative to the workspace)
# ---------------------------------------------------------------------------
ANALYSIS_FILES = ["final_p25_summary.json", "final_p25bcnp_summary.json",
                  "final_p25avici_summary.json", "final_abl_p25_summary.json",
                  "final_p25_with_bcnp_avici.json", "paired_p25.json", "cost_summary.json",
                  "sachs_empty_graph.json", "avici_raw_metrics.json", "pl_chain_gap.json",
                  "dibs_beta10_nl_er_p25_n10000.json", "reference_rows.json"]
INDEX_PATTERNS = ["final_p25_*.json", "final_p25bcnp_*.json", "final_p25avici_*.json",
                  "final_abl_p25_*.json"]
# Whole directories, filtered by RESULT_SUFFIXES.
RESULT_DIRS = ["results/exact/final", "results/pilot/dibs_beta_scaled",
               "results/bcnp_repro", "results/bcnp_repro_nps200"]
CORPORA = ["linear_p25", "nonlinear_p25", "nig_p5_exact"]
CELL_LISTS = ["final_*.txt", "packed_final_p25_*.txt", "packed_final_p25bcnp_*.txt",
              "packed_final_p25avici_*.txt", "packed_final_abl_p25_*.txt", "timing_p25*.txt"]
# Stages whose per-replicate results are bundled.
BENCH_STAGES = ("final", "timing", "search")
# File types that are bundled; console logs are not.
RESULT_SUFFIXES = (".json", ".exit", ".npz")
# Modification time of every member of the results bundle
# (2026-01-01T00:00:00Z), so that the archive bytes do not depend on when
# the workspace was written.
ARCHIVE_MTIME = 1767225600


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def sha256_of(path: Path) -> str:
    """Returns the SHA-256 of a file, read in 1 MiB blocks."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def anonymous(info: tarfile.TarInfo) -> tarfile.TarInfo:
    """
    Removes the owner from an archive member.

    Args:
        info: Archive member

    Returns:
        The member with numeric owner and group 0, no user or group name and
        permissions 644 (files) or 755 (directories)
    """
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    info.mode = 0o755 if info.isdir() else 0o644
    return info


def bundled_files(directory: Path) -> List[Path]:
    """
    Lists the files of a result directory that go into the results bundle.

    Args:
        directory: Directory under the workspace

    Returns:
        Sorted files with a suffix in ``RESULT_SUFFIXES``
    """
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.rglob("*")
                  if p.is_file() and p.name.endswith(RESULT_SUFFIXES))


# ---------------------------------------------------------------------------
# Checkpoints bundle
# ---------------------------------------------------------------------------
def export_omen(src: Path, dst: Path) -> None:
    """
    Copies one OMEN run in its exported form.

    Args:
        src: Training run directory (``config.json``, ``final.msgpack``, ...)
        dst: Output directory; receives ``config.json`` with the run paths
            reduced to their last component, ``final.msgpack`` with the
            parameters only, and ``metrics.jsonl`` / ``DONE`` when present
    """
    from flax import serialization

    dst.mkdir(parents=True, exist_ok=True)
    config = json.loads((src / "config.json").read_text())
    for key in ("corpus", "out"):
        if isinstance(config.get("train", {}).get(key), str):
            config["train"][key] = Path(config["train"][key]).name
    (dst / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    state = serialization.msgpack_restore((src / "final.msgpack").read_bytes())
    (dst / "final.msgpack").write_bytes(
        serialization.msgpack_serialize({"params": state["params"]}))
    for name in ("metrics.jsonl", "DONE"):
        if (src / name).exists():
            shutil.copy2(src / name, dst / name)


def bundle_checkpoints(out_dir: Path) -> None:
    """
    Writes ``omen-paper-checkpoints.tar``.

    Args:
        out_dir: Output directory; a staging directory ``stage_checkpoints``
            is (re)created inside it
    """
    stage = out_dir / "stage_checkpoints"
    shutil.rmtree(stage, ignore_errors=True)
    top = stage / "results/meta_train"
    for run in OMEN_RUNS:
        export_omen(META_TRAIN / run, top / run)
    for run in BCNP_RUNS:
        src, dst = META_TRAIN / "bcnp" / run, top / "bcnp" / run
        dst.mkdir(parents=True)
        for path in sorted(src.iterdir()):
            shutil.copy2(path, dst / path.name)

    # SHA256SUMS lists every file relative to results/meta_train
    files = sorted(p for p in top.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (top / "SHA256SUMS").write_text(
        "".join(f"{sha256_of(p)}  {p.relative_to(top)}\n" for p in files))
    tar_path = out_dir / "omen-paper-checkpoints.tar"
    with tarfile.open(tar_path, "w") as tar:
        tar.add(stage / "results", arcname="results", filter=anonymous)
    print(f"{tar_path}  {tar_path.stat().st_size / 2**20:.0f} MiB  {sha256_of(tar_path)}")


def export_avici(src: Path, dst: Path) -> None:
    """
    Copies one AVICI run in its exported form.

    Args:
        src: Training run directory (``checkpoint_<step>.pkl``,
            ``kwargs.json``, ``metrics.jsonl``, ``DONE``)
        dst: Output directory; receives the last checkpoint as
            ``{"params": ...}`` with numpy arrays under the same file name,
            ``kwargs.json`` with the run paths reduced to their last
            component, and ``metrics.jsonl`` / ``DONE`` when present
    """
    import pickle

    import jax
    import numpy as np

    from avici_bench import avici_core  # noqa: F401  (registers the avici package for unpickling)

    dst.mkdir(parents=True, exist_ok=True)
    ckpt = sorted(p for p in src.iterdir()
                  if p.name.startswith("checkpoint_") and p.suffix == ".pkl")[-1]
    with open(ckpt, "rb") as fh:
        state = pickle.load(fh)
    params = state["params"] if isinstance(state, dict) else state.params
    params = jax.tree_util.tree_map(np.asarray, params)
    with open(dst / ckpt.name, "wb") as fh:
        pickle.dump({"params": _plain_dict(params)}, fh, protocol=4)
    kwargs = json.loads((src / "kwargs.json").read_text())
    for key in ("corpus", "out"):
        if isinstance(kwargs.get("train_script_kwargs", {}).get(key), str):
            kwargs["train_script_kwargs"][key] = Path(kwargs["train_script_kwargs"][key]).name
    (dst / "kwargs.json").write_text(json.dumps(kwargs, indent=2) + "\n")
    for name in ("metrics.jsonl", "DONE"):
        if (src / name).exists():
            shutil.copy2(src / name, dst / name)


def _plain_dict(tree):
    """Turns nested mappings (haiku's included) into plain dicts."""
    if hasattr(tree, "items"):
        return {k: _plain_dict(v) for k, v in tree.items()}
    return tree


def bundle_avici_checkpoints(out_dir: Path) -> None:
    """
    Writes ``omen-paper-avici-checkpoints.tar``.

    Args:
        out_dir: Output directory; a staging directory
            ``stage_avici_checkpoints`` is (re)created inside it
    """
    stage = out_dir / "stage_avici_checkpoints"
    shutil.rmtree(stage, ignore_errors=True)
    top = stage / "results/meta_train/avici"
    for run in AVICI_RUNS:
        export_avici(META_TRAIN / "avici" / run, top / run)
    files = sorted(p for p in top.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (top / "SHA256SUMS").write_text(
        "".join(f"{sha256_of(p)}  {p.relative_to(top)}\n" for p in files))
    tar_path = out_dir / "omen-paper-avici-checkpoints.tar"
    with tarfile.open(tar_path, "w") as tar:
        tar.add(stage / "results", arcname="results", filter=anonymous)
    print(f"{tar_path}  {tar_path.stat().st_size / 2**20:.0f} MiB  {sha256_of(tar_path)}")


# ---------------------------------------------------------------------------
# Results bundle
# ---------------------------------------------------------------------------
def result_files() -> List[Path]:
    """
    Lists every file of the results bundle.

    The per-replicate results are restricted to the methods of
    ``fair.methods`` (the eight benchmarked methods and the four ablations).

    Returns:
        Absolute paths under the workspace, sorted by their path relative
        to it (the archive order)
    """
    from fair.methods import ABLATIONS, METHODS

    slugs = [spec.slug for spec in METHODS.values()] + list(ABLATIONS)
    files: List[Path] = []
    files += [RESULTS / "analysis" / name for name in ANALYSIS_FILES
              if (RESULTS / "analysis" / name).exists()]
    for pattern in INDEX_PATTERNS:
        files += sorted((RESULTS / "bench/index").glob(pattern))
    for stage in BENCH_STAGES:
        for slug in sorted(slugs):
            files += bundled_files(RESULTS / "bench" / stage / slug)
    for directory in RESULT_DIRS:
        files += bundled_files(WORK / directory)
    files += [RESULTS / "corpora" / f"{name}.manifest.json" for name in CORPORA
              if (RESULTS / "corpora" / f"{name}.manifest.json").exists()]
    for pattern in CELL_LISTS:
        files += sorted((WORK / "benchmark/cell_lists").glob(pattern))
    # A cell list can match two patterns: keep each file once
    return sorted(set(files), key=lambda path: path.relative_to(WORK).as_posix())


def bundle_results(out_dir: Path) -> None:
    """
    Writes ``omen-paper-results.tar.gz`` and ``SHA256SUMS-results.txt``.

    Args:
        out_dir: Output directory
    """
    files = result_files()
    sums = out_dir / "SHA256SUMS-results.txt"
    sums.write_text("".join(f"{sha256_of(p)}  {p.relative_to(WORK).as_posix()}\n"
                            for p in files))
    tar_path = out_dir / "omen-paper-results.tar.gz"
    members = [(sums, sums.name)] + [(p, p.relative_to(WORK).as_posix()) for p in files]
    # mtime=0 and an empty file name keep the gzip header free of the time
    # and place of the export
    with open(tar_path, "wb") as raw, \
            gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as zipped, \
            tarfile.open(fileobj=zipped, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for path, name in members:
            data = path.read_bytes()
            info = anonymous(tarfile.TarInfo(name))
            info.size, info.mtime = len(data), ARCHIVE_MTIME
            tar.addfile(info, io.BytesIO(data))
    print(f"{tar_path}  {len(files)} files  {tar_path.stat().st_size / 2**20:.1f} MiB  "
          f"{sha256_of(tar_path)}")

    # Result records carry the checkpoint path of the run that wrote them;
    # say so when that would publish a path of this machine.
    private = (str(Path.home()), str(WORK.resolve()))
    hits = sum(1 for p in files if p.suffix in (".json", ".md", ".txt")
               and any(s in p.read_text(errors="replace") for s in private))
    if hits:
        print(f"note: {hits} bundled files mention {private[0]} or the workspace path")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    """Parses the command line and writes the release bundles."""
    parser = argparse.ArgumentParser(description="Write the release bundles.")
    parser.add_argument("--out", default=str(WORK / "dist"))
    parser.add_argument("--only", choices=["results", "checkpoints", "avici-checkpoints"],
                        default=None)
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.only in (None, "checkpoints"):
        bundle_checkpoints(out_dir)
    if args.only in (None, "avici-checkpoints"):
        bundle_avici_checkpoints(out_dir)
    if args.only in (None, "results"):
        bundle_results(out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
