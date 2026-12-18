#!/usr/bin/env python
"""
Reference rows in revised copies of the paper's result tables
=============================================================
We read the reference metrics of ``reference_rows.py`` and write copies of
the paper's result tables with two rows added at the end of every panel, in
blue: "Empty graph" (S empty graphs) and "Prior samples" (S graphs from the
graph prior of the meta-training simulator).  Existing rows, numbers and
marks are copied unchanged, and the reference rows are never marked as best
or second best.

    full_<condition>.tex   one pair of rows per sample-size panel, five metrics
    sachs.tex, syntren.tex one pair of rows, five metrics
    shift.tex              one pair of rows of Brier scores at N = 1000

Numbers are printed with the decimals of the existing columns (Brier 4,
E-SHD 1, E-F1 3, AUROC 3, edge log-prob 1; shift table 3) as mean and
standard error over the datasets of the cell.  Tables that carry their own
caption get one blue sentence that says what the two rows are.

Usage
-----
    python revise_tables_reference.py \\
        --reference $OMEN_WORK/results/analysis/reference_rows.json \\
        --tables paper/tables --out paper/tables/revised

Author: Shrenik Zinage
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fair.cells import CONDITIONS  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
COLS = [("Brier", 4), ("E_SHD", 1), ("E_F1", 3), ("AUROC", 3), ("edge_lp", 1)]
LABELS = (("empty", "Empty graph"), ("prior", "Prior samples"))
PANEL_RE = re.compile(r"\\textbf\{\([a-z]\) \$N=([0-9{},]+)\$\}")
SHIFT_ORDER = ["lin_er_p25", "lin_sf_p25", "lin_dense_p25", "lin_gumbel_p25", "lin_er_p50_from25",
               "nl_on_lin_p25", "nl_er_p25", "nl_sf_p25", "nl_dense_p25", "gp_er_p25"]
FULL_CONDITIONS = ["lin_er_p25", "nl_er_p25", "lin_sf_p25", "nl_sf_p25", "lin_dense_p25",
                   "nl_dense_p25", "gp_er_p25", "nl_on_lin_p25", "lin_gumbel_p25",
                   "lin_er_p50_from25"]
CAPTION_PANELS = (r"\textcolor{blue}{The last two rows of each panel are references, scored "
                  r"like the methods and not ranked: the empty graph, and 1000 graphs drawn "
                  r"from the graph prior of the meta-training simulator (\(s\) edges with "
                  r"\(s\) uniform on \(\{m,\dots,2m\}\), a uniform order and a uniform "
                  r"skeleton).}")
CAPTION_SINGLE = CAPTION_PANELS.replace("The last two rows of each panel are",
                                        "The last two rows are")

Reference = Dict[Tuple[str, str, str], Dict[str, Optional[Dict[str, float]]]]


# ---------------------------------------------------------------------------
# Values
# ---------------------------------------------------------------------------
def prefix(condition: str) -> str:
    """Returns the metric family of a condition (as in make_tables.metric_family)."""
    if condition in ("sachs", "syntren"):
        return "repo_dag"
    return "cpdag_entry" if CONDITIONS[condition].scoring == "cpdag" else "repo_dag"


def load_reference(path: Path) -> Reference:
    """Reads reference_rows.json into {(condition, n, reference): metrics}."""
    data = json.loads(path.read_text())
    return {(c["condition"], str(c["n"]), c["reference"]): c["metrics"] for c in data["cells"]}


def number(x: float, digits: int) -> str:
    """Formats a number, without a negative zero."""
    text = f"{x:.{digits}f}"
    return text[1:] if text.startswith("-") and float(text) == 0.0 else text


def metric_value(metrics, condition: str, col: str) -> Optional[Dict[str, float]]:
    """Returns {"mean", "se"} of one column, or None."""
    key = "edge_lp" if col == "edge_lp" else f"{prefix(condition)}_{col}"
    return metrics.get(key)


def row_block(label: str, metrics, condition: str) -> List[str]:
    """Returns the three lines of one blue five-metric row."""
    cells = []
    for col, digits in COLS:
        value = metric_value(metrics, condition, col)
        if value is None:
            cells.append(r"\textcolor{blue}{--}")
        else:
            se = value.get("se") or 0.0
            cells.append(r"\textcolor{blue}{\omenscore{%s}{%s}}"
                         % (number(value["mean"], digits), number(se, digits)))
    return [r"\textcolor{blue}{\textit{%s}}" % label,
            "& " + " & ".join(cells[:3]),
            "& " + " & ".join(cells[3:]) + r" \\"]


def reference_lines(ref: Reference, condition: str, n: str) -> List[str]:
    """Returns the \\midrule and both reference rows of one panel."""
    lines = [r"\midrule"]
    for key, label in LABELS:
        metrics = ref.get((condition, n, key))
        if metrics is None:
            raise KeyError(f"no reference '{key}' for {condition}, N = {n}")
        lines += row_block(label, metrics, condition)
    return lines


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def add_caption_sentence(lines: List[str], sentence: str) -> None:
    """Appends a sentence to the caption that ends on the line before \\label."""
    for i, line in enumerate(lines):
        if line.lstrip().startswith(r"\label{tab:"):
            j = i - 1
            while not lines[j].strip():
                j -= 1
            if not lines[j].rstrip().endswith("}"):
                raise ValueError("caption does not end on the line before \\label")
            text = lines[j].rstrip()
            lines[j] = text[:-1] + " " + sentence + "}"
            return
    raise ValueError("no \\label{tab:...} line")


def revise_panels(text: str, ref: Reference, condition: str) -> Tuple[str, int]:
    """Adds the reference rows at the end of every sample-size panel."""
    lines = text.split("\n")
    out: List[str] = []
    n_current: Optional[str] = None
    inserted = 0
    for i, line in enumerate(lines):
        match = PANEL_RE.search(line)
        if match:
            n_current = str(int(match.group(1).replace("{,}", "").replace(",", "")))
        stripped = line.strip()
        nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
        end_of_panel = (stripped == r"\bottomrule"
                        or (stripped == r"\midrule" and nxt.startswith(r"\addlinespace[3pt]")))
        if end_of_panel and n_current is not None:
            out += reference_lines(ref, condition, n_current)
            inserted += 1
            n_current = None
        out.append(line)
    add_caption_sentence(out, CAPTION_PANELS)
    return "\n".join(out), inserted


def revise_single(text: str, ref: Reference, condition: str) -> Tuple[str, int]:
    """Adds the reference rows before the \\bottomrule of a one-panel table."""
    lines = text.split("\n")
    idx = [i for i, line in enumerate(lines) if line.strip() == r"\bottomrule"]
    if len(idx) != 1:
        raise ValueError(f"{condition}: expected one \\bottomrule, found {len(idx)}")
    lines[idx[0]:idx[0]] = reference_lines(ref, condition, "-")
    add_caption_sentence(lines, CAPTION_SINGLE)
    return "\n".join(lines), 1


def revise_shift(text: str, ref: Reference, n: str = "1000") -> Tuple[str, int]:
    """Adds two rows of reference Brier scores at N = 1000 to the shift table."""
    lines = text.split("\n")
    idx = [i for i, line in enumerate(lines) if line.strip() == r"\bottomrule"]
    if len(idx) != 1:
        raise ValueError(f"shift table: expected one \\bottomrule, found {len(idx)}")
    new = [r"\midrule"]
    for key, label in LABELS:
        cells = [r"\textcolor{blue}{\textit{%s}}" % label]
        for condition in SHIFT_ORDER:
            metrics = ref.get((condition, n, key))
            value = metric_value(metrics, condition, "Brier") if metrics else None
            cells.append(r"\textcolor{blue}{--}" if value is None
                         else r"\textcolor{blue}{%s}" % number(value["mean"], 3))
        new.append(" & ".join(cells) + r" \\")
    lines[idx[0]:idx[0]] = new
    return "\n".join(lines), 1


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    """Parses the command line and writes the revised tables."""
    parser = argparse.ArgumentParser(description="Reference rows in copies of the result tables.")
    parser.add_argument("--reference", required=True, help="reference_rows.json")
    parser.add_argument("--tables", required=True, help="directory of the paper's tables")
    parser.add_argument("--out", required=True, help="directory of the revised copies")
    args = parser.parse_args()
    ref = load_reference(Path(args.reference))
    tables, out = Path(args.tables), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(f"full_{c}.tex", lambda t, c=c: revise_panels(t, ref, c)) for c in FULL_CONDITIONS]
    jobs += [("sachs.tex", lambda t: revise_single(t, ref, "sachs")),
             ("syntren.tex", lambda t: revise_single(t, ref, "syntren")),
             ("shift.tex", lambda t: revise_shift(t, ref))]
    for name, revise in jobs:
        text = (tables / name).read_text()
        new_text, inserted = revise(text)
        expected = len(PANEL_RE.findall(text)) if name.startswith("full_") else 1
        if inserted != expected:
            raise ValueError(f"{name}: {inserted} insertions for {expected} panels")
        (out / name).write_text(new_text)
        print(f"{name}: {inserted} panel(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
