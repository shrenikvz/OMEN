#!/usr/bin/env python
"""
Evaluate a trained BCNP checkpoint and expose a posterior sampler
=================================================================

Runs in the BCNP interpreter (``$BCNP_PYTHON``, PYTHONPATH = BCNP checkout).

Two sub-commands
----------------
``test``   -- the Table-7 protocol of ``test_causal_classify.py:67-139``:
              ``MultipleFileDataset`` on ``<data_file>/test/*.hdf5`` (numpy
              per-variable standardisation, ``datautils.py:182-185``), batch
              16, fp32 model, ``model.sample(x, num_samples=500)``, then
              BCNP's own ``auc_graph_scores`` / ``log_prob_graph_scores`` /
              ``expected_shd`` / ``expected_f1_score`` (``utils/metrics.py``)
              called exactly as in ``test_causal_classify.py:120-123``.
              Writes ``per_dataset_metrics.json``, ``summary.json`` and
              ``samples.npz`` (uint8 samples [n_datasets, S, D, D] + uint8
              labels [n_datasets, D, D]).
``sample`` -- X [n, d] (.npy) -> samples [S, d, d] uint8 in BCNP's
              convention (.npz).  Used by ``case_4/baselines/bcnp_wrapper.py``.

Differences from ``test_causal_classify.py`` (all deliberate, see
ADAPTATIONS.md): the checkpoint file is selectable (upstream hard-codes
``model_1.pt``, line 101); the device is chosen at run time instead of the
``"device": "cuda"`` stored in config.json (line 102); ``torch`` / ``numpy``
are seeded before sampling (upstream is unseeded); test files are sorted
(upstream ``iterdir`` order, line 82); ``num_workers=0`` (25 datasets).

Convention
----------
BCNP's label is ``A[i, j] = 1  <=>  i -> j``: ``DataGenerator.generate_data``
takes the parents of node ``i`` from COLUMN ``i`` (``parents_of_i =
causal_graph[:, i]``, ``functions_generator.py:298,307``), and the dataset
permutation is applied to rows+columns of the label and to data columns
alike (``dataset_generators.py:229-244``).  The model is trained with an
element-wise Bernoulli loss against that label
(``causaltransformernp.py:461-485``), and ``model.sample`` returns
``[S, B, D, D]`` in the same index layout, so samples are ``i -> j`` too.
``check_generator_convention.py`` tests this empirically.

Usage
-----
    $BCNP_PYTHON eval_bcnp.py test [--ckpt-dir DIR] [--out-dir DIR] [--num-samples 500]
    $BCNP_PYTHON eval_bcnp.py sample --x X.npy --ckpt-dir DIR --out samples.npz

Outputs
-------
    test:    <out-dir>/per_dataset_metrics.json, summary.json, samples.npz
             (default <out-dir>: <ckpt-dir>/eval_<data_file>_model_<epoch>)
    sample:  the ``--out`` file with ``samples`` [S, d, d] uint8 and the
             convention string

Author: Shrenik Zinage
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bcnp_paths as P  # noqa: E402

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CONVENTION = "i_to_j"   # BCNP: A[i, j] = 1 means i -> j.


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
def resolve_device(device: Optional[str] = None) -> str:
    """Returns ``device``, or cuda / cpu by availability when it is "auto" or empty."""
    import torch

    if device in (None, "", "auto"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def latest_epoch(ckpt_dir: Path) -> int:
    """Returns the largest k with a ``model_<k>.pt`` in the checkpoint directory."""
    eps = []
    for p in Path(ckpt_dir).glob("model_*.pt"):
        m = re.fullmatch(r"model_(\d+)\.pt", p.name)
        if m:
            eps.append(int(m.group(1)))
    if not eps:
        raise FileNotFoundError(f"No model_<k>.pt in {ckpt_dir}.")
    return max(eps)


def read_config(ckpt_dir: Path) -> Dict:
    """Reads the ``config.json`` the BCNP trainer wrote next to the checkpoints."""
    with open(Path(ckpt_dir) / "config.json") as f:
        return json.load(f)


def load_model(ckpt_dir: Path, epoch: Optional[int] = None,
               device: Optional[str] = None) -> Tuple[Any, Dict, Path, str]:
    """
    Loads a trained BCNP model.

    Builds ``CausalProbabilisticDecoder(**config)`` as
    ``test_causal_classify.py:88-102`` does, but with a selectable checkpoint
    and device.

    Args:
        ckpt_dir: Checkpoint directory (``config.json`` and ``model_<k>.pt``)
        epoch: Checkpoint index k; the latest when None
        device: ``"cuda"``, ``"cpu"`` or ``"auto"``

    Returns:
        ``(model, config, ckpt_path, device)`` with the model in eval mode
        and fp32
    """
    import torch
    from ml2_meta_causal_discovery.models.causaltransformernp import CausalProbabilisticDecoder

    ckpt_dir = Path(ckpt_dir)
    config = read_config(ckpt_dir)
    if config.get("module", "probabilistic") != "probabilistic":
        raise ValueError(
            f"Only the probabilistic (BCNP) decoder is supported, got {config.get('module')}.")
    dev = resolve_device(device)
    cfg = dict(config)
    cfg["device"] = dev
    # config.json stores dtype=null (torch.bfloat16 is not JSON-serialisable,
    # train_causal_classify.py:96-104) -> fp32 parameters, as upstream eval.
    cfg["dtype"] = None
    model = CausalProbabilisticDecoder(**cfg)
    ep = latest_epoch(ckpt_dir) if epoch is None else int(epoch)
    ckpt = ckpt_dir / f"model_{ep}.pt"
    state = torch.load(ckpt, map_location=dev)
    model.load_state_dict(state)          # strict; bf16 tensors are cast on copy
    model = model.eval().to(dev).to(torch.float32)
    return model, config, ckpt, dev


# ---------------------------------------------------------------------------
# Sampler used by the wrapper
# ---------------------------------------------------------------------------
def _standardise(X: np.ndarray) -> np.ndarray:
    """
    Z-scores each variable with numpy's biased std, as ``MultipleFileDataset``
    does (datautils.py:182-185).  Idempotent on already-standardised data.

    Args:
        X: Data [n, d]

    Returns:
        Standardised data [n, d], float64
    """
    X = np.asarray(X, dtype=np.float64)
    sd = X.std(axis=0)
    if np.any(sd == 0):
        raise ValueError("constant column in X; BCNP's standardisation would produce NaN")
    return (X - X.mean(axis=0)[None, :]) / sd[None, :]


def padding_mask(n: int, d: int, num_nodes: int) -> Optional[np.ndarray]:
    """
    Builds the mask of ``MultipleFileDatasetWithPadding.load_data``
    (datautils.py:209-226).

    Args:
        n: Number of samples
        d: Number of real variables
        num_nodes: Node width the model was trained for

    Returns:
        Mask [n + 1, num_nodes]: 0 for real variables, -1e30 for padded ones
        (the extra row is the query-token mask); None when ``d == num_nodes``
    """
    if d == num_nodes:
        return None
    m = np.zeros((n + 1, num_nodes), dtype=np.float64)
    m[:, d:] = -1e30
    return m


def pad_data(X: np.ndarray, num_nodes: int) -> np.ndarray:
    """Zero-pads the columns of X [n, d] to [n, num_nodes]."""
    n, d = X.shape
    return np.pad(X, ((0, 0), (0, num_nodes - d)), mode="constant", constant_values=0)


def model_samples_to_adjacency(samples: Any, batch_index: int, d: int) -> np.ndarray:
    """
    Extracts the graph samples of one dataset from the model output.

    Args:
        samples: Output of ``model.sample`` [S, B, D, D]
            (causaltransformernp.py:578-596), a tensor or an array
        batch_index: Dataset to select
        d: Number of real variables (padding is cropped)

    Returns:
        Samples [S, d, d] uint8, not transposed (BCNP's i -> j convention)
    """
    s = samples[:, batch_index, :d, :d]
    if hasattr(s, "detach"):
        s = s.detach().cpu().numpy()
    return np.rint(np.asarray(s)).astype(np.uint8)


def sample_posterior(
    X: np.ndarray,
    ckpt_dir: Optional[Path] = None,
    num_samples: int = 500,
    seed: int = 0,
    epoch: Optional[int] = None,
    device: Optional[str] = None,
    model: Any = None,
    num_nodes: Optional[int] = None,
) -> np.ndarray:
    """
    Draws posterior DAG samples for one dataset.

    ``d < num_nodes`` (trained width) is handled by zero-padding + the
    ``MultipleFileDatasetWithPadding`` attention mask; ``d > num_nodes``
    raises (``CausalProbabilisticDecoder.forward`` requires exactly
    ``num_nodes`` inputs, causaltransformernp.py:502-503).

    Args:
        X: Data [n, d]
        ckpt_dir: Checkpoint directory (used when ``model`` is None)
        num_samples: Number of graph samples S
        seed: Seed for torch and numpy
        epoch: Checkpoint index (used when ``model`` is None)
        device: Device (used when ``model`` is None)
        model: An already loaded model
        num_nodes: Trained node width of ``model``

    Returns:
        Samples [S, d, d] uint8, ``A[i, j] = 1`` means ``i -> j``
    """
    import torch

    if model is None:
        model, config, _, device = load_model(ckpt_dir, epoch=epoch, device=device)
        num_nodes = int(config["num_nodes"])
    else:
        device = next(model.parameters()).device
        num_nodes = int(num_nodes if num_nodes is not None else model.num_nodes)
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError(f"X must be [n, d], got {X.shape}")
    n, d = X.shape
    if d > num_nodes:
        raise ValueError(
            f"BCNP checkpoint was trained for num_nodes={num_nodes}; cannot score d={d} > "
            f"{num_nodes} variables (the model has a fixed node width; only padding to a "
            "larger width is supported)")
    Xs = _standardise(X)
    mask = padding_mask(n, d, num_nodes)
    if d < num_nodes:
        Xs = pad_data(Xs, num_nodes)
    torch.manual_seed(int(seed))
    np.random.seed(int(seed) % (2 ** 32))
    x = torch.from_numpy(Xs[None]).float().to(device)
    m = None if mask is None else torch.from_numpy(mask[None]).float().to(device)
    with torch.no_grad():
        samples, _ = model.sample(x, num_samples=int(num_samples), mask=m)
    return model_samples_to_adjacency(samples, 0, d)


# ---------------------------------------------------------------------------
# Table-7 test protocol
# ---------------------------------------------------------------------------
def run_test(args: argparse.Namespace) -> Dict:
    """
    Runs the Table-7 evaluation on ``<data_file>/test`` and writes its files.

    Args:
        args: Parsed arguments of the ``test`` sub-command

    Returns:
        The summary dict that is also written to ``summary.json``
    """
    import torch
    from ml2_meta_causal_discovery.utils.datautils import (
        MultipleFileDataset, transformer_classifier_split)
    from ml2_meta_causal_discovery.utils.metrics import (
        auc_graph_scores, expected_f1_score, expected_shd, log_prob_graph_scores)

    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else P.model_dir(args.work_dir, args.run_name)
    model, config, ckpt, dev = load_model(ckpt_dir, epoch=args.epoch, device=args.device)
    test_dir = P.data_dir(args.work_dir, args.data_file) / "test"
    files = sorted(p for p in test_dir.iterdir() if p.suffix == ".hdf5")
    dataset = MultipleFileDataset(files)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, num_workers=0,
        collate_fn=transformer_classifier_split(),
    )
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    per, all_samples, all_targets = [], [], []
    t0 = time.time()
    idx = 0
    for x, y in loader:
        x = x.to(dev)
        targets = y.to(dev)
        if x.shape[-1] != int(config["num_nodes"]):
            raise ValueError("test D != trained num_nodes; use the padded `sample` path instead")
        with torch.no_grad():
            pred_samples, _ = model.sample(x, num_samples=args.num_samples)
            # --- exactly test_causal_classify.py:120-123 ---
            auc = auc_graph_scores(targets, pred_samples)
            log_prob = log_prob_graph_scores(targets, pred_samples.to(targets.device))
            e_shd = expected_shd(targets.cpu().detach().numpy(),
                                 pred_samples.cpu().detach().numpy())
            e_f1 = expected_f1_score(targets.cpu().detach().numpy(),
                                     pred_samples.cpu().detach().numpy())
        for b in range(x.shape[0]):
            fi, di = divmod(idx, dataset.size_each_dataset)
            per.append({
                "index": idx, "file": files[fi].name, "row": di,
                "auc": float(auc[b]), "log_prob": float(log_prob[b]),
                "e_shd": float(e_shd[b]), "e_f1": float(e_f1[b]),
                "n_true_edges": int(y[b].sum().item()),
                "mean_sampled_edges": float(
                    pred_samples[:, b].sum(dim=(-1, -2)).float().mean().item()),
            })
            all_samples.append(model_samples_to_adjacency(pred_samples, b, x.shape[-1]))
            all_targets.append(np.rint(y[b].numpy()).astype(np.uint8))
            idx += 1
    wall = time.time() - t0

    def agg(key: str) -> Dict:
        """Mean and standard error (ddof = 1) of one metric over the datasets."""
        v = np.array([r[key] for r in per], dtype=np.float64)
        fin = v[np.isfinite(v)]
        sem = float(np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan")
        out = {"mean": float(np.mean(v)), "sem_ddof1": sem,
               "n": int(len(v)), "n_finite": int(len(fin))}
        return out

    summary = {
        "checkpoint": str(ckpt), "config": config, "device": dev,
        "data_file": args.data_file, "test_files": [f.name for f in files],
        "num_samples": args.num_samples, "seed": args.seed, "wall_seconds": round(wall, 2),
        "convention": CONVENTION,
        "metrics": {k: agg(k) for k in ("auc", "log_prob", "e_shd", "e_f1")},
        "paper_table7_bcnp_er20": {"auc": [0.90, 0.01], "log_prob": [-52.11, 2.77],
                                   "e_shd": [21.53, 0.75], "e_f1": [0.44, 0.02]},
    }
    out_dir = (Path(args.out_dir) if args.out_dir
               else ckpt_dir / f"eval_{args.data_file}_{ckpt.stem}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "per_dataset_metrics.json").write_text(json.dumps(per, indent=1))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    np.savez_compressed(
        out_dir / "samples.npz",
        samples=np.stack(all_samples).astype(np.uint8),   # [n, S, D, D]
        labels=np.stack(all_targets).astype(np.uint8),    # [n, D, D]
        convention=np.array(CONVENTION),
    )
    print(json.dumps(summary["metrics"], indent=2))
    print(f"[eval_bcnp] wrote {out_dir}")
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    """Parses the command line and runs the ``test`` or ``sample`` sub-command."""
    parser = argparse.ArgumentParser(
        description="Evaluate or sample from a trained BCNP checkpoint.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    test = sub.add_parser("test", help="Table-7 style evaluation on <data_file>/test")
    test.add_argument("--work-dir", type=Path, default=P.BCNP_WORK)
    test.add_argument("--data-file", default=P.REPRO_DATA_FILE)
    test.add_argument("--run-name", default=P.REPRO_RUN_NAME)
    test.add_argument("--ckpt-dir", default=None, help="overrides --work-dir/--run-name")
    test.add_argument("--epoch", type=int, default=None,
                      help="model_<epoch>.pt (default: latest)")
    test.add_argument("--num-samples", type=int, default=500)
    test.add_argument("--batch-size", type=int, default=16)
    test.add_argument("--seed", type=int, default=0)
    test.add_argument("--device", default="auto")
    test.add_argument("--out-dir", default=None)

    sample = sub.add_parser("sample", help="X.npy -> samples.npz (BCNP convention i->j)")
    sample.add_argument("--x", type=Path, required=True)
    sample.add_argument("--ckpt-dir", type=Path, required=True)
    sample.add_argument("--out", type=Path, required=True)
    sample.add_argument("--epoch", type=int, default=None)
    sample.add_argument("--num-samples", type=int, default=500)
    sample.add_argument("--seed", type=int, default=0)
    sample.add_argument("--device", default="auto")

    args = parser.parse_args(argv)
    if args.cmd == "test":
        run_test(args)
        return 0
    # sample: X.npy -> samples.npz, written through a temporary file
    X = np.load(args.x)
    t0 = time.time()
    model, config, ckpt, dev = load_model(args.ckpt_dir, epoch=args.epoch, device=args.device)
    A = sample_posterior(X, model=model, num_nodes=int(config["num_nodes"]),
                         num_samples=args.num_samples, seed=args.seed)
    tmp = args.out.with_name(args.out.name + ".part.npz")
    np.savez(tmp, samples=A, convention=np.array(CONVENTION),
             num_nodes_trained=np.array(int(config["num_nodes"])),
             checkpoint=np.array(str(ckpt)), device=np.array(str(dev)),
             seconds=np.array(time.time() - t0))
    tmp.replace(args.out)
    print(f"[eval_bcnp] sample: X{tuple(X.shape)} -> {tuple(A.shape)} ({ckpt.name}, {dev})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
