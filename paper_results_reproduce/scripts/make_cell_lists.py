#!/usr/bin/env python
"""
Write the benchmark cell lists
==============================

A cell list has one cell per line:

    <slug> <stage> <condition> <n or -> <config_index> <reps>

where ``-`` stands for Sachs or SynTReN (no sample size) and ``<reps>`` is a
comma-separated list of replicate ids (Sachs: partition ids; SynTReN:
dataset ids).

Modes:

    * ``search``    -- every configuration of every method's grid on the
                       search split of the two in-distribution conditions and
                       on two Sachs partitions.
    * ``final``     -- every method with its selected configuration on the
                       final split: all conditions, all their sample sizes,
                       and the eight Sachs evaluation partitions.
    * ``ablation``  -- the four single-change ablations of OMEN on linear ER
                       data, all sample sizes, final split; written already
                       packed (several cells per array task), ready for
                       run_final_group.sh.
    * ``splits``    -- the manifests of the search and final splits (every
                       dataset of each split), stored in the repository.
    * ``syntren``   -- the SynTReN cells of every method (D-030), with the
                       configuration selected for the nonlinear p = 25 group,
                       in ``final_syntren_cells.txt`` (pack with pack_cells.py).

Usage
-----
    python make_cell_lists.py search
    python make_cell_lists.py final --selected benchmark/selected_configs.json
    python make_cell_lists.py ablation [--per-line 4]
    python make_cell_lists.py splits
    python make_cell_lists.py syntren [--selected config/selected_configs_p25.json]

Outputs
-------
    Under $OMEN_WORK/benchmark/cell_lists/:
        search_<slug>.txt, final_<slug>.txt      -- one file per method
        packed_final_abl_p25_amortized.txt       -- the ablation cells
    ``splits``: paper_results_reproduce/config/splits/{search,final}.json

Author: Shrenik Zinage
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

# ---------------------------------------------------------------------------
# Path plumbing: paper_results_reproduce/ holds paths.py and the fair package;
# src/ holds omen and other_algorithms/codes_jax/svidag holds the SVI-DAG
# baseline; the fair package imports both.
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paths import CONFIG, REPO, WORK  # noqa: E402

sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "other_algorithms" / "codes_jax" / "svidag"))

from fair.cells import (  # noqa: E402
    CONDITIONS,
    FINAL_REPS,
    N_GRID,
    SEARCH_N,
    SEARCH_REPS,
    SHIFT_N,
    split_manifest,
)
from fair.methods import ABLATIONS, METHODS, group_of  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# Search condition of each configuration group (Sachs is handled separately).
GROUP_COND = {"lin_p25": "lin_er_p25", "nl_p25": "nl_er_p25"}
SACHS_SEARCH_REPS = "0,1"                               # Sachs tuning partitions.
SACHS_FINAL_REPS = ",".join(map(str, range(2, 10)))     # Sachs evaluation partitions.
SYNTREN_FINAL_REPS = ",".join(map(str, range(1, 11)))   # SynTReN dataset ids (D-030).
ABLATION_CONDITION = "lin_er_p25"                       # The ablations' condition.


# ---------------------------------------------------------------------------
# Cell lists
# ---------------------------------------------------------------------------
def search_lines(spec) -> List[str]:
    """
    Returns the search-stage cells of one method.

    Args:
        spec: ``fair.methods.MethodSpec``

    Returns:
        Cell lines: every grid configuration at the search sample sizes of
        both groups, then on the Sachs tuning partitions
    """
    reps = ",".join(map(str, SEARCH_REPS))
    lines = []
    for group, condition in GROUP_COND.items():
        for config_index in range(len(spec.grid(group))):
            for n in SEARCH_N:
                lines.append(f"{spec.slug} search {condition} {n} {config_index} {reps}")
    for config_index in range(len(spec.grid("sachs"))):
        lines.append(f"{spec.slug} search sachs - {config_index} {SACHS_SEARCH_REPS}")
    return lines


def final_lines(spec, selected: Dict[str, Dict[str, int]]) -> List[str]:
    """
    Returns the final-stage cells of one method.

    Args:
        spec: ``fair.methods.MethodSpec``
        selected: Mapping slug -> group -> selected configuration index
            (index 0 when absent)

    Returns:
        Cell lines: every condition at its sample sizes, then Sachs
    """
    reps = ",".join(map(str, FINAL_REPS))
    lines = []
    for name, cond in CONDITIONS.items():
        config_index = selected.get(spec.slug, {}).get(group_of(name), 0)
        for n in (N_GRID if cond.family == "in" else SHIFT_N):
            lines.append(f"{spec.slug} final {name} {n} {config_index} {reps}")
    config_index = selected.get(spec.slug, {}).get("sachs", 0)
    lines.append(f"{spec.slug} final sachs - {config_index} {SACHS_FINAL_REPS}")
    # SynTReN (D-030): a shift condition of its group, so it takes that group's selection
    config_index = selected.get(spec.slug, {}).get(group_of("syntren"), 0)
    lines.append(f"{spec.slug} final syntren - {config_index} {SYNTREN_FINAL_REPS}")
    return lines


def syntren_lines(selected: Dict[str, Dict[str, int]]) -> List[str]:
    """
    Returns the SynTReN final cells of every method in the main tables (D-030).

    Args:
        selected: Mapping slug -> group -> selected configuration index

    Returns:
        One cell line per method
    """
    group = group_of("syntren")
    return [f"{spec.slug} final syntren - {selected.get(spec.slug, {}).get(group, 0)} "
            f"{SYNTREN_FINAL_REPS}" for spec in METHODS.values()]


def ablation_lines() -> List[str]:
    """
    Returns the final-stage cells of the four ablations.

    Returns:
        Cell lines in the order of ``fair.methods.ABLATIONS``, each ablation
        at every sample size of the linear ER condition (they have a single
        configuration, index 0)
    """
    reps = ",".join(map(str, FINAL_REPS))
    return [f"{slug} final {ABLATION_CONDITION} {n} 0 {reps}"
            for slug in ABLATIONS for n in N_GRID]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    """Parses the command line and writes the requested cell lists."""
    parser = argparse.ArgumentParser(description="Write the benchmark cell lists.")
    parser.add_argument("stage", choices=["search", "final", "ablation", "splits", "syntren"])
    parser.add_argument("--selected", default=None,
                        help="final: configuration selection (select_configs.py output)")
    parser.add_argument("--per-line", type=int, default=4,
                        help="ablation: cells per array task")
    args = parser.parse_args()

    if args.stage == "splits":
        for stage in ("search", "final"):
            out = CONFIG / "splits" / f"{stage}.json"
            manifest = {"stage": stage, "cells": split_manifest(stage)}
            out.write_text(json.dumps(manifest, indent=2) + "\n")
            print(f"{out}: {len(manifest['cells'])} datasets")
        return 0

    out_dir = WORK / "benchmark/cell_lists"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.stage == "syntren":
        with open(args.selected or CONFIG / "selected_configs_p25.json") as fh:
            sel = json.load(fh)
        cells = syntren_lines(sel.get("selected", sel))
        out = out_dir / "final_syntren_cells.txt"
        out.write_text("\n".join(cells) + "\n")
        print(f"{out}: {len(cells)} cells")
        return 0

    if args.stage == "ablation":
        cells = ablation_lines()
        packed = [";".join(cells[i:i + args.per_line])
                  for i in range(0, len(cells), args.per_line)]
        out = out_dir / "packed_final_abl_p25_amortized.txt"
        out.write_text("\n".join(packed) + "\n")
        print(f"{out}: {len(packed)} tasks, {len(cells)} cells")
        return 0

    selected: Dict[str, Dict[str, int]] = {}
    if args.stage == "final" and args.selected:
        with open(args.selected) as fh:
            selected = json.load(fh)
        selected = selected.get("selected", selected)

    grid_sizes = {}
    for spec in METHODS.values():
        if args.stage == "search":
            lines = search_lines(spec)
            grid_sizes[spec.slug] = {group: len(spec.grid(group))
                                     for group in list(GROUP_COND) + ["sachs"]}
        else:
            lines = final_lines(spec, selected)
        (out_dir / f"{args.stage}_{spec.slug}.txt").write_text("\n".join(lines) + "\n")
    print(json.dumps(grid_sizes))
    return 0


if __name__ == "__main__":
    sys.exit(main())
