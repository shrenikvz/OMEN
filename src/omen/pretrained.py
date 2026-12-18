'''
Pretrained module for OMEN: posterior samples over DAGs for your own data
from the trained models.

From Python:

    from omen.pretrained import sample, edge_probabilities

    graphs, info = sample(X, model="nonlinear_p25", num_samples=1000, seed=0)
    P = edge_probabilities(graphs)            # P[i, j] = Pr(i -> j)

From the command line (``python main.py`` in the repository root is the same
program):

    python -m omen.pretrained --data my_data.csv --model nonlinear_p25 \\
        --num-samples 1000 --seed 0 --out results_dir

X is one dataset [n, d] (rows are observations).  It is standardized per
column inside, as in meta-training.  ``graphs`` is uint8 [num_samples, d, d]
with graphs[s, i, j] = 1 meaning i -> j; every sample is acyclic.

``model`` is the name of a released model (see MODELS) or the path of any
checkpoint directory (config.json plus final.msgpack).  Names resolve under
$OMEN_CHECKPOINTS if set, else under <repository>/checkpoints/.

Author: Shrenik Zinage
'''

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .infer import sample_posterior

# =============================================================================
# Released Models
# =============================================================================
# Released models: name -> description of the meta-training distribution
MODELS: Dict[str, str] = {
    "linear_p25": (
        "meta-trained on 25-variable linear-Gaussian SCMs (ER graphs, 25-50 edges)"
    ),
    "nonlinear_p25": (
        "meta-trained on 25-variable nonlinear SCMs with Gaussian noise "
        "(ER graphs, 25-50 edges)"
    ),
}
DEFAULT_MODEL = "nonlinear_p25"

# Meta-training range of the released models (used only for a printed note)
TRAINED_NUM_VARIABLES = 25
TRAINED_ROWS = (10, 1000)

# Repository root: src/omen/pretrained.py -> two levels above the package
_REPO = Path(__file__).resolve().parents[2]

# Output file names of the command line
GRAPHS_FILE = "graphs.npy"
EDGE_PROBS_FILE = "edge_probabilities.csv"
SUMMARY_FILE = "summary.json"
NUM_TOP_EDGES = 10              # Edges listed in the printed summary


def checkpoint_dir(model: str) -> Path:
    """
    Resolves a model name or a checkpoint path to a checkpoint directory.

    Args:
        model: Name of a released model, or the path of a directory that
            holds ``config.json``

    Returns:
        The checkpoint directory
    """
    # A directory with a config.json is a checkpoint, whatever its name
    path = Path(model).expanduser()
    if (path / "config.json").exists():
        return path
    if model not in MODELS:
        raise ValueError(
            f"Unknown model: {model!r}. Options: {sorted(MODELS)}, or the path of a "
            f"checkpoint directory (one that holds config.json)."
        )
    root = Path(os.environ.get("OMEN_CHECKPOINTS", _REPO / "checkpoints")).expanduser()
    directory = root / model
    if not (directory / "final.msgpack").exists():
        raise FileNotFoundError(
            f"{directory / 'final.msgpack'} not found. The released weights are part of "
            f"the repository (checkpoints/); set $OMEN_CHECKPOINTS to the directory that "
            f"holds {sorted(MODELS)} if they are stored elsewhere."
        )
    return directory


# =============================================================================
# Input Validation
# =============================================================================

def validate_data(X) -> np.ndarray:
    """
    Checks that X is a usable dataset and returns it as float32.

    Args:
        X: Data, rows are observations [n, d]

    Returns:
        X as a float32 array [n, d]
    """
    try:
        X = np.asarray(X, np.float32)
    except (TypeError, ValueError) as err:
        raise ValueError(f"Data must be numeric: {err}.") from err
    if X.ndim != 2:
        raise ValueError(
            f"Data must be a 2-D table [n, d] (rows are observations, columns are "
            f"variables), got shape {X.shape}."
        )
    n, d = X.shape
    if d < 2:
        raise ValueError(f"Data must have at least 2 variables (columns), got {d}.")
    if n < 2:
        raise ValueError(f"Data must have at least 2 observations (rows), got {n}.")
    finite = np.isfinite(X)
    if not np.all(finite):
        row, col = np.argwhere(~finite)[0]
        raise ValueError(
            f"Data contains {int((~finite).sum())} NaN or infinite value(s); the first is "
            f"at row {int(row)}, column {int(col)} (0-based). Remove or impute them first."
        )
    return X


def _split_line(line: str, delimiter: Optional[str]) -> List[str]:
    """Splits one text line into stripped cells (None = any whitespace)."""
    if delimiter is None:
        return line.split()
    return [cell.strip() for cell in next(csv.reader([line], delimiter=delimiter))]


def _is_number(cell: str) -> bool:
    """True if the cell reads as a float."""
    try:
        float(cell)
    except ValueError:
        return False
    return True


def _read_table(path: Path, header: str) -> Tuple[np.ndarray, Optional[List[str]]]:
    """
    Reads a delimited text table of numbers with an optional header line.

    The delimiter is detected from the first line (comma, tab, semicolon,
    else whitespace).  Blank lines and lines that start with "#" are skipped.

    Args:
        path: Text file
        header: "auto" (the first line is a header if any of its cells is not
            a number), "yes" or "no"

    Returns:
        X: Table [n, d] float64
        names: Column names from the header, or None
    """
    with open(path, newline="", encoding="utf-8-sig") as f:
        numbered = [(number, line) for number, line in enumerate(f.read().splitlines(), 1)
                    if line.strip() and not line.lstrip().startswith("#")]
    if not numbered:
        raise ValueError(f"{path} contains no data.")

    # Detect the delimiter from the first line
    first_line = numbered[0][1]
    delimiter = next((sep for sep in (",", "\t", ";") if sep in first_line), None)
    first_cells = _split_line(first_line, delimiter)

    # Detect the header: a line of names cannot be read as numbers
    has_header = header == "yes" or (
        header == "auto" and not all(_is_number(cell) for cell in first_cells))
    names = None
    if has_header:
        names = [cell if cell else f"x{j}" for j, cell in enumerate(first_cells)]
        numbered = numbered[1:]
    num_columns = len(first_cells)

    rows = []
    for number, line in numbered:
        cells = _split_line(line, delimiter)
        if len(cells) != num_columns:
            raise ValueError(
                f"{path}, line {number}: {len(cells)} fields, expected {num_columns} "
                f"(as in the first line)."
            )
        for j, cell in enumerate(cells):
            if not _is_number(cell):
                column = f"column {j + 1}" + (f" ({names[j]})" if names else "")
                problem = "missing value" if cell == "" else f"cannot read {cell!r} as a number"
                raise ValueError(f"{path}, line {number}, {column}: {problem}.")
            if not math.isfinite(float(cell)):
                # "nan" and "inf" parse as floats, so they are rejected here,
                # where the file line is known
                column = f"column {j + 1}" + (f" ({names[j]})" if names else "")
                raise ValueError(
                    f"{path}, line {number}, {column}: NaN or infinite value {cell!r}. "
                    f"Remove or impute it first."
                )
        rows.append([float(cell) for cell in cells])
    if not rows:
        raise ValueError(f"{path} has a header line but no data rows.")
    return np.array(rows, dtype=np.float64), names


def load_data(path, header: str = "auto") -> Tuple[np.ndarray, Optional[List[str]]]:
    """
    Loads one dataset from a ``.npy`` file or a delimited text file.

    Args:
        path: ``.npy`` array [n, d], or a CSV/TSV/whitespace-separated table
            with one row per observation
        header: Header handling for text files: "auto", "yes" or "no"

    Returns:
        X: Validated data [n, d] float32
        names: Variable names if the file had a header line, else None
    """
    if header not in ("auto", "yes", "no"):
        raise ValueError(f"Unknown header mode: {header!r}. Options: 'auto', 'yes', 'no'.")
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Data file not found: {path}.")
    if path.suffix.lower() == ".npy":
        # allow_pickle=False: never execute code stored in a data file
        X, names = np.load(path, allow_pickle=False), None
        if not (np.issubdtype(X.dtype, np.number) or X.dtype == np.bool_):
            raise ValueError(f"{path} holds dtype {X.dtype}; a numeric array is required.")
    else:
        X, names = _read_table(path, header)
    try:
        return validate_data(X), names
    except ValueError as err:
        raise ValueError(f"{path}: {err}") from err


# =============================================================================
# Sampling
# =============================================================================

def sample(X, model: str = DEFAULT_MODEL, num_samples: int = 1000, seed: int = 0):
    """
    Draws ``num_samples`` DAGs from OMEN's posterior for one dataset.

    Args:
        X: Data, rows are observations [n, d]; d >= 2, no missing values
        model: Released model name (see MODELS) or checkpoint directory
        num_samples: Number of graphs S
        seed: Seed; the same seed gives the same graphs

    Returns:
        graphs: Sampled DAGs, graphs[s, i, j] = 1 means i -> j
            [S, d, d] uint8
        info: Dict with ``variant``, ``mean_logq`` (mean log-density of the
            samples), ``checkpoint``, ``n`` and ``d``
    """
    X = validate_data(X)
    if int(num_samples) < 1:
        raise ValueError(f"num_samples must be at least 1, got {num_samples}.")
    n, d = X.shape
    ckpt = checkpoint_dir(model)
    graphs, info = sample_posterior(X, ckpt, num_samples=num_samples, seed=seed)
    info.update({"checkpoint": str(ckpt), "n": n, "d": d})
    return (np.asarray(graphs)[:, :d, :d] != 0).astype(np.uint8), info


def edge_probabilities(graphs) -> np.ndarray:
    """
    Computes the posterior edge probabilities from graph samples.

    Args:
        graphs: Sampled DAGs [S, d, d]

    Returns:
        P [d, d] float64, P[i, j] = fraction of samples with i -> j
    """
    return np.asarray(graphs, np.float64).mean(axis=0)


# =============================================================================
# Command Line
# =============================================================================

def write_edge_probabilities(path: Path, probs: np.ndarray, names: Optional[Sequence[str]]):
    """
    Writes the edge-probability matrix as CSV.

    Row i, column j holds Pr(i -> j).  With variable names the file has a
    header line and a first column of row labels; without, it is the bare
    [d, d] matrix.

    Args:
        path: Destination file
        probs: Edge probabilities [d, d]
        names: Variable names, or None
    """
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if names:
            writer.writerow([""] + list(names))
        for i, row in enumerate(probs):
            cells = [f"{value:.6f}" for value in row]
            writer.writerow(([names[i]] if names else []) + cells)


def _top_edges(probs: np.ndarray, names: Optional[Sequence[str]], count: int):
    """Returns the ``count`` most probable edges as (from, to, probability)."""
    d = probs.shape[0]
    # Stable sort: ties keep row-major order, so the listing is deterministic
    ranked = np.argsort(-probs, axis=None, kind="stable")[:count]
    edges = []
    for flat in ranked:
        i, j = divmod(int(flat), d)
        if probs[i, j] <= 0.0:
            break
        edges.append({
            "from": names[i] if names else i,
            "to": names[j] if names else j,
            "probability": float(probs[i, j]),
        })
    return edges


def build_parser(prog: Optional[str] = None) -> argparse.ArgumentParser:
    """Builds the argument parser of the command line."""
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Sample DAGs from OMEN's posterior for one dataset with a trained model.",
        epilog="Released models: "
               + "; ".join(f"{name} ({text})" for name, text in MODELS.items()) + ".",
    )
    parser.add_argument(
        "--data", required=True,
        help="dataset: a CSV/TSV/whitespace-separated text file (one row per observation, "
             "one column per variable, optional header line) or a .npy array [n, d]",
    )
    parser.add_argument(
        "--model", default=DEFAULT_MODEL,
        help=f"released model name ({', '.join(MODELS)}) or a checkpoint directory "
             f"(default: {DEFAULT_MODEL})",
    )
    parser.add_argument("--num-samples", type=int, default=1000,
                        help="number of posterior graph samples (default: 1000)")
    parser.add_argument("--seed", type=int, default=0,
                        help="random seed; the same seed gives the same graphs (default: 0)")
    parser.add_argument("--out", default="omen_results",
                        help="output directory, created if missing (default: omen_results)")
    parser.add_argument(
        "--header", choices=["auto", "yes", "no"], default="auto",
        help="whether the first line of a text file holds variable names; auto treats it "
             "as a header if any of its cells is not a number (default: auto)",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None, prog: Optional[str] = None) -> int:
    """
    Runs a trained model on one dataset and writes the samples.

    Writes ``graphs.npy`` ([S, d, d] uint8, G[i, j] = 1 means i -> j),
    ``edge_probabilities.csv`` and ``summary.json`` to the output directory.

    Args:
        argv: Command-line arguments; None reads ``sys.argv``
        prog: Program name shown in the help text

    Returns:
        Exit status: 0 on success, 2 on invalid input
    """
    args = build_parser(prog).parse_args(argv)

    # === Load and sample ===
    try:
        X, names = load_data(args.data, args.header)
        n, d = X.shape
        start = time.time()
        graphs, info = sample(X, model=args.model, num_samples=args.num_samples,
                              seed=args.seed)
        wall_s = time.time() - start
    except (ValueError, FileNotFoundError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    probs = edge_probabilities(graphs)

    # === Summary statistics ===
    flat = graphs.reshape(len(graphs), -1)
    num_distinct = int(len(np.unique(flat, axis=0)))
    mean_num_edges = float(flat.sum(axis=1).mean())
    top_edges = _top_edges(probs, names, NUM_TOP_EDGES)
    constant = [names[j] if names else int(j) for j in np.where(X.std(axis=0) == 0)[0]]

    # === Write the outputs ===
    out_dir = Path(args.out).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / GRAPHS_FILE, graphs)
    write_edge_probabilities(out_dir / EDGE_PROBS_FILE, probs, names)
    summary = {
        "data": str(args.data),
        "num_observations": int(n),
        "num_variables": int(d),
        "variables": names,
        "model": args.model,
        "checkpoint": info["checkpoint"],
        "num_samples": int(len(graphs)),
        "seed": int(args.seed),
        "mean_logq": info["mean_logq"],
        "mean_num_edges": mean_num_edges,
        "num_distinct_graphs": num_distinct,
        "most_probable_edges": top_edges,
        "constant_variables": constant,
        "wall_s": wall_s,
        "convention": "G[i, j] = 1 means i -> j; P[i, j] = Pr(i -> j)",
        "files": {
            "graphs": GRAPHS_FILE,
            "edge_probabilities": EDGE_PROBS_FILE,
        },
    }
    with open(out_dir / SUMMARY_FILE, "w") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")

    # === Print a short report ===
    print("=" * 70)
    print("OMEN posterior samples")
    print("=" * 70)
    print(f"  Data:              {args.data}  ({n} observations, {d} variables)")
    print(f"  Model:             {args.model}  ({info['checkpoint']})")
    print(f"  Samples:           {len(graphs)} DAGs (seed {args.seed}), "
          f"{num_distinct} distinct")
    print(f"  Mean edges/graph:  {mean_num_edges:.2f}")
    print(f"  Mean log q:        {info['mean_logq']:.3f}")
    print(f"  Time:              {wall_s:.1f}s")
    if top_edges:
        print(f"\n  Most probable edges (top {len(top_edges)}):")
        for edge in top_edges:
            print(f"    {edge['from']} -> {edge['to']}    {edge['probability']:.3f}")
    if constant:
        print(f"\n  note: constant variable(s) {constant} carry no information.")
    lo, hi = TRAINED_ROWS
    if args.model in MODELS and (d != TRAINED_NUM_VARIABLES or not lo <= n <= hi):
        print(f"\n  note: the released models were meta-trained on {TRAINED_NUM_VARIABLES}-"
              f"variable datasets with {lo} to {hi} observations; this dataset is outside "
              f"that range.")
    print(f"\n  Saved graphs             -> {out_dir / GRAPHS_FILE}")
    print(f"  Saved edge probabilities -> {out_dir / EDGE_PROBS_FILE}")
    print(f"  Saved summary            -> {out_dir / SUMMARY_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main(prog="python -m omen.pretrained"))
