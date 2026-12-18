#!/usr/bin/env python
"""
Learning curves of the three meta-learners at m = 25
====================================================

Plots, from the training logs of the benchmark models, one panel per
meta-learner with the linear (solid) and nonlinear (dashed) model:

  OMEN    validation NLL per node of the joint (order, graph) likelihood on
          held-out simulator datasets with N = 100 and N = 1000
          (metrics.jsonl of the run, every 2,000 steps);
  BCNP    training loss of BCNP's own objective (the tqdm postfix of its
          trainer, one value per step), as a moving average over 2,000 steps;
          its trainer logs no validation curve;
  AVICI   validation edge NLL on held-out datasets with N = 100 and N = 1000
          (the run log, every 2,000 steps).

The three losses are different objectives, so only the shape of each curve is
comparable across panels.  The script also prints, for every curve, the
change over the last quarter of training.

The logs are read from the training workspace ``--root`` (default:
$OMEN_WORK): OMEN's metrics.jsonl files, the AVICI run logs and the two Slurm
logs of the BCNP training jobs (``infra/logs/bcnp_train_full_<job>.out``, with
the job ids of the paper's runs).  None of them is in the results archive.

Usage:
    python scripts/learning_curves.py --root $OMEN_WORK --out paper/OMEN/figures/learning_curves.pdf

Author: Shrenik Zinage
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Training logs, relative to the workspace given by --root
OMEN_RUNS = {"linear": "results/meta_train/acorn_linear_p25/metrics.jsonl",
             "nonlinear": "results/meta_train/acorn_nonlinear_p25/metrics.jsonl"}
BCNP_LOGS = {"linear": "infra/logs/bcnp_train_full_26140686.out",
             "nonlinear": "infra/logs/bcnp_train_full_26140687.out"}
AVICI_LOGS = {"linear": "results/meta_train/avici/avici_linear_p25.log",
              "nonlinear": "results/meta_train/avici/avici_nonlinear_p25.log"}
COLORS = {"omen": "#E64B35", "bcnp": "#00A087", "avici": "#7B3294"}
STEPS = 31250
BCNP_STEPS_PER_EPOCH = 15625


# =============================================================================
# Log Parsing
# =============================================================================

def last_per_step(rows):
    """Keeps the last record of every step (a requeued run logs early steps twice)."""
    out = {}
    for r in rows:
        out[int(r["step"])] = r
    return [out[s] for s in sorted(out)]


def omen_validation(path):
    """Validation NLL per node of an OMEN run: steps, N = 100 and N = 1000 curves."""
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    rows = last_per_step([r for r in rows if "val_nll_per_node_n100" in r])
    return (np.array([r["step"] for r in rows]),
            np.array([r["val_nll_per_node_n100"] for r in rows]),
            np.array([r["val_nll_per_node_n1000"] for r in rows]))


def avici_validation(path):
    """Validation edge NLL of an AVICI run: steps, N = 100 and N = 1000 curves."""
    rows = []
    for line in path.read_text().splitlines():
        if line.startswith("{'step'") and "val_edge_nll_n100" in line:
            rows.append(ast.literal_eval(line))
    rows = last_per_step(rows)
    return (np.array([r["step"] for r in rows]),
            np.array([r["val_edge_nll_n100"] for r in rows]),
            np.array([r["val_edge_nll_n1000"] for r in rows]))


def bcnp_training(path, window=2000):
    """
    Training loss of a BCNP run from its tqdm progress bar.

    Args:
        path: Log file of the training job
        window: Width of the moving average, in steps

    Returns:
        Steps and moving-average loss
    """
    text = path.read_text(errors="replace")
    pat = re.compile(r"Epoch: (\d+), Loss: ([0-9.]+):\s+\d+%\|[^|]*\|\s*(\d+)/(\d+)")
    loss = {}
    for ep, val, it, tot in pat.findall(text):
        step = int(ep) * int(tot) + int(it)
        loss[step] = float(val)
    steps = np.array(sorted(loss))
    vals = np.array([loss[s] for s in steps])
    kernel = np.ones(window) / window
    smooth = np.convolve(vals, kernel, mode="valid")
    return steps[window - 1:], smooth


def late_change(steps, values):
    """Relative change of a curve over the last quarter of training."""
    start = values[np.searchsorted(steps, 0.75 * STEPS)]
    return (values[-1] - start) / abs(start)


# =============================================================================
# Figure
# =============================================================================

def main():
    """Draws the three panels and prints the late-training changes."""
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.environ.get("OMEN_WORK", "."),
                    help="workspace of the training runs (default: $OMEN_WORK)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root = Path(args.root)

    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "mathtext.fontset": "dejavusans",
        "font.size": 18, "axes.titlesize": 20, "xtick.labelsize": 16, "ytick.labelsize": 16,
        "legend.fontsize": 14,
        "axes.spines.right": False, "axes.spines.top": False,
        "xtick.color": "#333333", "ytick.color": "#333333", "text.color": "#222222",
        "grid.color": "#d4d4d4", "grid.linestyle": (0, (1, 2.5)), "grid.linewidth": 0.9,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "pdf.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.0))
    styles = {"linear": "-", "nonlinear": (0, (5, 3))}
    report = {}

    # OMEN and AVICI: validation curves at N = 100 (light) and N = 1000 (dark)
    for ax, key, reader, ylabel in (
            (axes[0], "omen", omen_validation, "Validation NLL per node"),
            (axes[2], "avici", avici_validation, "Validation edge NLL")):
        for mech, rel in (OMEN_RUNS if key == "omen" else AVICI_LOGS).items():
            path = root / rel
            steps, v100, v1000 = reader(path)
            for vals, n, alpha in ((v100, 100, 0.45), (v1000, 1000, 1.0)):
                ax.plot(steps, vals, linestyle=styles[mech], color=COLORS[key], alpha=alpha,
                        lw=2.4, marker="o", ms=4.5)
                report[f"{key} {mech} N={n}"] = (float(vals[-1]), late_change(steps, vals))
        ax.set_ylabel(ylabel)

    # BCNP: training loss, moving average
    for mech, rel in BCNP_LOGS.items():
        path = root / rel
        steps, smooth = bcnp_training(path)
        axes[1].plot(steps, smooth, linestyle=styles[mech], color=COLORS["bcnp"], lw=2.4)
        report[f"bcnp {mech} train"] = (float(smooth[-1]), late_change(steps, smooth))
    axes[1].set_ylabel("Training loss (moving average)")

    for ax, title in zip(axes, ("OMEN", "BCNP", "AVICI")):
        ax.set_title(title)
        ax.set_xlabel("Training step")
        ax.set_xlim(0, STEPS)
        ax.set_xticks([0, 10000, 20000, 30000])
        ax.set_xticklabels(["0", "10k", "20k", "30k"])
        ax.grid(True)
    # One legend for all panels, in neutral grey
    from matplotlib.lines import Line2D
    grey = "#555555"
    handles = [Line2D([], [], color=grey, lw=2.4, linestyle=styles["linear"], label="linear model"),
               Line2D([], [], color=grey, lw=2.4, linestyle=styles["nonlinear"], label="nonlinear model"),
               Line2D([], [], color=grey, lw=2.4, alpha=0.45, marker="o", ms=4.5,
                      label="validation, $N=100$"),
               Line2D([], [], color=grey, lw=2.4, marker="o", ms=4.5, label="validation, $N=1000$")]
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=16,
               bbox_to_anchor=(0.5, -0.01))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    print(f"wrote {out}")
    for name, (last, change) in report.items():
        print(f"{name}: final {last:.4f}, change over the last quarter {100 * change:+.1f}%")


if __name__ == "__main__":
    main()
