#!/usr/bin/env python
"""
LaTeX tables of the paper from stored summaries
===============================================

Every number is read from a summary file; nothing is typed by hand.  We write
bare ``tabular`` environments whose first line names the summary and its
SHA-256.  A missing value prints as ``--``; the "scored" column gives the
number of scored replicates out of all replicates of the cell.

Kinds (``--kind``) and the paper table each one gives the numbers of:

    * ``condition``        -- all sample sizes of one condition, five metrics
                              (the ten appendix tables full_<condition>.tex)
    * ``shift``            -- Brier score of every condition at one N
                              (shift.tex)
    * ``sachs``            -- Sachs data, five metrics (sachs.tex)
    * ``cost``             -- wall time per dataset from cost_summary.json
                              (cost.tex)
    * ``ablation_paired``  -- ablation minus OMEN, pooled over N, from
                              paired_p25.json (ablations.tex)
    * ``paired``           -- one method minus OMEN per condition, from
                              paired_p25.json (not a table of the paper)

Metrics follow the scoring convention registered for the condition in
``fair/cells.py``: CPDAG entries for the linear-Gaussian conditions, DAGs
otherwise.  The value after the plus-minus sign is the standard error over
replicates.  Within a group of rows the best mean of each metric, as printed,
is bold.

Usage
-----
    S=results/analysis/final_p25_with_bcnp_avici.json
    python make_tables.py --summary $S --kind condition --condition lin_er_p25 \\
        --out paper/tables/full_lin_er_p25.tex
    python make_tables.py --summary $S --kind shift --conditions 1000 \\
        [--extra-rows results/analysis/reference_rows.json] --out paper/tables/shift.tex
    python make_tables.py --summary $S --kind sachs --out paper/tables/sachs.tex
    python make_tables.py --summary results/analysis/cost_summary.json --kind cost \\
        --conditions lin_er_p25:1000 nl_er_p25:1000 --out paper/tables/cost.tex
    python make_tables.py --summary results/analysis/paired_p25.json \\
        --kind ablation_paired --out paper/tables/ablations.tex

    A relative --summary is resolved against the workspace ($OMEN_WORK).

    --replace-cells FILE substitutes the cells of a second summary for the
    cells with the same (method, condition, N).  The paper uses it for one
    row: DiBS on nonlinear data at N = 10,000, rerun with a steeper
    acyclicity penalty (see rerun_cell_summary.py).

Outputs
-------
    <out>   -- a .tex file with one tabular environment

Author: Shrenik Zinage
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Path plumbing: paper_results_reproduce/ holds paths.py and the fair package.
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paths import WORK  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# Row order of every table.
ORDER = ["omen", "bcnp", "avici", "svidag", "bayesdag", "dds", "bcd", "dibs"]
# Row labels: method names in typewriter font, ablations by the change made.
NAMES = {"omen": r"\texttt{OMEN}", "bcnp": r"\texttt{BCNP}", "avici": r"\texttt{AVICI}", "svidag": r"\texttt{SVI-DAG}",
         "bayesdag": r"\texttt{BayesDAG}", "dds": r"\texttt{DDS}", "bcd": r"\texttt{BCD} Nets",
         "dibs": r"\texttt{DiBS}",
         "omen_abl_pl": "Plackett--Luce order", "omen_abl_oi": "order-independent edges",
         "omen_abl_k1": "one parent-set component", "omen_abl_marginal": "BCNP training loss"}
ABLATIONS = ("omen_abl_pl", "omen_abl_oi", "omen_abl_k1", "omen_abl_marginal")
LOWER_BETTER = {"Brier": True, "E_SHD": True, "E_F1": False, "AUROC": False, "edge_lp": False}

# Columns of the shift table, grouped by the meta-training class whose models
# are applied: (condition, column head).  The first SHIFT_NUM_LINEAR columns
# belong to the linear group.
SHIFT_COLUMNS = [("lin_er_p25", "ER"), ("lin_sf_p25", "SF"), ("lin_dense_p25", "dense"),
                 ("lin_gumbel_p25", "Gumbel"), ("lin_er_p50_from25", "$m{=}50$"),
                 ("nl_on_lin_p25", "nonlin.\\ data"),
                 ("nl_er_p25", "ER"), ("nl_sf_p25", "SF"), ("nl_dense_p25", "dense"),
                 ("gp_er_p25", "GP")]
SHIFT_NUM_LINEAR = 6

# Metrics and decimals of the paired tables, and the row label per condition.
PAIRED_METRICS = (("Brier", 4), ("E_SHD", 2), ("E_F1", 3), ("AUROC", 3))
PAIRED_LABEL = {"lin_er_p25": "linear ER", "lin_sf_p25": "linear SF",
                "lin_dense_p25": "linear dense", "lin_gumbel_p25": "linear Gumbel",
                "nl_on_lin_p25": "linear, nonlin.\\ data", "nl_er_p25": "nonlinear ER",
                "nl_sf_p25": "nonlinear SF", "nl_dense_p25": "nonlinear dense",
                "gp_er_p25": "nonlinear GP", "sachs": "Sachs"}
COST_HEAD = {"lin_er_p25": "linear", "nl_er_p25": "nonlinear"}

# Head of the five-metric tables.
METRIC_HEAD = (r"\begin{tabular}{l" + "c" * 6 + "}\n\\toprule\n"
               r"Method & Brier $\downarrow$ & E-SHD $\downarrow$ & E-F1 $\uparrow$ & "
               r"AUROC $\uparrow$ & edge log-prob $\uparrow$ & scored \\" + "\n\\midrule\n")

Cells = Dict[Tuple[str, str, str], Dict[str, Any]]      # (method, condition, n) -> cell


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
def workspace_relative(path: Path) -> str:
    """
    Returns a path relative to the workspace when it lies inside it.

    Args:
        path: Any path

    Returns:
        The path relative to ``$OMEN_WORK``, or the resolved absolute path
    """
    path = Path(path).resolve()
    try:
        return str(path.relative_to(WORK.resolve()))
    except ValueError:
        return str(path)


def metric_family(condition: str) -> str:
    """
    Returns the metric-name prefix of a condition's scoring convention.

    Args:
        condition: ``"sachs"`` or a name in ``fair.cells.CONDITIONS``

    Returns:
        ``"cpdag_entry"`` for conditions scored on CPDAG entries (the
        linear-Gaussian ones), ``"repo_dag"`` otherwise (including Gumbel
        noise and Sachs)
    """
    from fair.cells import CONDITIONS
    cond = CONDITIONS.get(condition)
    return "cpdag_entry" if (cond is not None and cond.scoring == "cpdag") else "repo_dag"


def fmt(value: Optional[Dict[str, Any]], digits: int, bold: bool = False) -> str:
    """
    Formats a mean with its standard error for a table cell.

    Args:
        value: ``{"mean", "se"}`` or None
        digits: Number of decimals
        bold: Whether to set the cell in bold

    Returns:
        ``"--"`` for a missing value, else ``$mean \\pm se$`` in math mode
        (which gives a true minus sign)
    """
    if value is None:
        return "--"
    text = f"{value['mean']:.{digits}f}"
    if value.get("se") is not None:
        text += f" \\pm {value['se']:.{digits}f}"
    if bold:
        text = f"\\boldsymbol{{{text}}}"
    return f"${text}$"


def best(means: Sequence[Optional[float]], digits: int, lower: bool) -> Optional[float]:
    """
    Returns the best mean as printed.

    Every cell that prints this value is bold, so ties at the printed
    precision are all marked.

    Args:
        means: Means of the competing rows (None entries are ignored)
        digits: Number of printed decimals
        lower: Whether lower is better

    Returns:
        The best mean rounded to ``digits``, or None when fewer than two
        values compete
    """
    rounded = [round(x, digits) for x in means if x is not None]
    if len(rounded) < 2:
        return None
    return min(rounded) if lower else max(rounded)


def is_best(mean: Optional[float], best_value: Optional[float], digits: int) -> bool:
    """Returns True when ``mean`` prints as the best value."""
    return mean is not None and best_value is not None and round(mean, digits) == best_value


def format_n(n: str) -> str:
    """Returns a sample size with a braced thousands comma from 10,000 on."""
    return f"{int(n):,}".replace(",", "{,}") if int(n) >= 10000 else str(n)


def scored_counts(cell: Dict[str, Any]) -> str:
    """Returns ``"<scored>/<all replicates>"`` of a cell."""
    status = cell["status"]
    return f"{status.get('scored', 0)}/{sum(status.values())}"


# ---------------------------------------------------------------------------
# Five-metric tables (condition, Sachs)
# ---------------------------------------------------------------------------
def metric_rows(cells: Cells, condition: str, n_values: Sequence[str],
                methods: Sequence[str], digits: int) -> List[str]:
    """
    Builds the body of a five-metric table.

    One row per method and sample size; within each sample size the best mean
    of each metric is bold.

    Args:
        cells: Cells of the summary
        condition: Condition name
        n_values: Sample sizes, in row order
        methods: Method slugs, in row order
        digits: Decimals of E-F1 and AUROC (the Brier score gets one more;
            E-SHD and the edge log-probability get one)

    Returns:
        LaTeX lines, with a ``\\midrule`` between sample sizes
    """
    family = metric_family(condition)
    columns = (("Brier", f"{family}_Brier", digits + 1), ("E_SHD", f"{family}_E_SHD", 1),
               ("E_F1", f"{family}_E_F1", digits), ("AUROC", f"{family}_AUROC", digits),
               ("edge_lp", "edge_lp", 1))
    lines: List[str] = []
    for n in n_values:
        present = [(m, cells[(m, condition, n)]) for m in methods if (m, condition, n) in cells]
        top = {key: best([(cell["metrics"].get(key) or {}).get("mean") for _, cell in present],
                         decimals, LOWER_BETTER[metric])
               for metric, key, decimals in columns}
        for method, cell in present:
            row = [NAMES.get(method, method)]
            if len(n_values) > 1:
                row.insert(0, format_n(n))
            for _metric, key, decimals in columns:
                value = cell["metrics"].get(key)
                row.append(fmt(value, decimals,
                               bold=is_best(value and value["mean"], top[key], decimals)))
            row.append(scored_counts(cell))
            lines.append(" & ".join(row) + r" \\")
        if len(n_values) > 1:
            lines.append(r"\midrule")
    if lines and lines[-1] == r"\midrule":
        lines.pop()
    return lines


def condition_table(cells: Cells, condition: str) -> str:
    """
    Builds the table of one condition over all its sample sizes.

    Args:
        cells: Cells of the summary
        condition: Condition name

    Returns:
        LaTeX source of the tabular
    """
    n_values = sorted({n for (_, c, n) in cells if c == condition},
                      key=lambda x: float(x) if x != "-" else 0)
    head = (METRIC_HEAD.replace(r"\begin{tabular}{l", r"\begin{tabular}{rl")
            .replace("Method &", "$N$ & Method &"))
    body = metric_rows(cells, condition, n_values, ORDER, 3)
    return head + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n"


def sachs_table(cells: Cells, extra_rows: Optional[str]) -> str:
    """
    Builds the Sachs table.

    Args:
        cells: Cells of the summary
        extra_rows: Optional JSON file of reference rows: the output of
            ``empty_graph_reference.py`` (one "empty graph" row from its
            summary), or ``{"rows": [{"label", "Brier", ...}]}`` with
            preformatted cells

    Returns:
        LaTeX source of the tabular
    """
    body = metric_rows(cells, "sachs", ["-"], ORDER, 3)
    if extra_rows:
        with open(extra_rows) as fh:
            extra = json.load(fh)
        if "summary" in extra:
            summary = extra["summary"]
            row = ["empty graph"]
            for metric, decimals in (("Brier", 4), ("E_SHD", 1), ("E_F1", 3), ("AUROC", 3)):
                row.append(fmt(summary.get(f"repo_dag_{metric}"), decimals))
            row += [fmt(summary.get("edge_lp"), 1), "--"]
            body += [r"\midrule", " & ".join(row) + r" \\"]
        else:
            for extra_row in extra["rows"]:
                body.append(r"\midrule")
                cells_text = [extra_row.get(key, "--") for key in
                              ("Brier", "E_SHD", "E_F1", "AUROC", "edge_lp", "scored")]
                body.append(" & ".join([extra_row["label"]] + cells_text) + r" \\")
    return METRIC_HEAD + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n"


# ---------------------------------------------------------------------------
# Shift table
# ---------------------------------------------------------------------------
def shift_table(cells: Cells, n: str, extra_rows: Optional[str] = None) -> str:
    """
    Builds the table of Brier scores of every condition at one sample size.

    A cell whose replicates did not all score carries the count as a
    superscript; a cell that exists without a Brier score prints ``n/a``.

    Args:
        cells: Cells of the summary
        n: Sample size, as the string used in the summary
        extra_rows: Optional ``reference_rows.json`` (the merged output of
            ``reference_rows.py``); adds the "empty graph" row of the paper,
            the Brier score of a posterior that predicts no edge, which is
            not ranked

    Returns:
        LaTeX source of the tabular
    """
    num_columns, num_linear = len(SHIFT_COLUMNS), SHIFT_NUM_LINEAR
    lines = [r"\begin{tabular}{l" + "c" * num_columns + "}", r"\toprule",
             f" & \\multicolumn{{{num_linear}}}{{c}}{{linear group}} & "
             f"\\multicolumn{{{num_columns - num_linear}}}{{c}}{{nonlinear group}} \\\\",
             f"\\cmidrule(lr){{2-{num_linear + 1}}}"
             f"\\cmidrule(lr){{{num_linear + 2}-{num_columns + 1}}}",
             "Method & " + " & ".join(label for _, label in SHIFT_COLUMNS) + r" \\",
             r"\midrule"]

    def brier(method: str, condition: str) -> Optional[Dict[str, Any]]:
        cell = cells.get((method, condition, n))
        return cell["metrics"].get(f"{metric_family(condition)}_Brier") if cell else None

    top = {condition: best([(brier(m, condition) or {}).get("mean") for m in ORDER], 3, True)
           for condition, _ in SHIFT_COLUMNS}
    for method in ORDER:
        row = [NAMES[method]]
        for condition, _ in SHIFT_COLUMNS:
            cell = cells.get((method, condition, n))
            value = brier(method, condition)
            status = cell["status"] if cell else {}
            if value is None:
                row.append("--" if not status else "n/a")
            else:
                scored, total = status.get("scored", 0), sum(status.values())
                text = f"{value['mean']:.3f}"
                if is_best(value["mean"], top[condition], 3):
                    text = f"\\textbf{{{text}}}"
                row.append(text + ("" if scored == total else f"$^{{{scored}/{total}}}$"))
        lines.append(" & ".join(row) + r" \\")
    if extra_rows:
        with open(extra_rows) as fh:
            reference = {(c["condition"], str(c["n"])): c["metrics"]
                         for c in json.load(fh)["cells"] if c["reference"] == "empty"}
        row = [r"\textit{empty graph}"]
        for condition, _ in SHIFT_COLUMNS:
            value = (reference.get((condition, n)) or {}).get(f"{metric_family(condition)}_Brier")
            row.append("--" if value is None else f"{value['mean']:.3f}")
        lines += [r"\midrule", " & ".join(row) + r" \\"]
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Paired tables (from paired_p25.json)
# ---------------------------------------------------------------------------
def paired_table(summary: Dict[str, Any], kind: str, method: Optional[str]) -> str:
    """
    Builds a table of pooled paired differences "method minus OMEN".

    Args:
        summary: Content of ``paired_p25.json``
        kind: ``"paired"`` (one method, one row per condition) or
            ``"ablation_paired"`` (the four ablations on linear ER data)
        method: Method slug for ``"paired"``

    Returns:
        LaTeX source of the tabular
    """
    if kind == "paired":
        pooled_conditions = summary["methods"][method]["pooled"]
        rows_spec = [(method, c) for c in PAIRED_LABEL if c in pooled_conditions]
        first = "Condition"
    else:
        rows_spec = [(m, "lin_er_p25") for m in ABLATIONS]
        first = r"Change to \texttt{OMEN}"
    lines = [r"\begin{tabular}{l" + "c" * len(PAIRED_METRICS) + "}", r"\toprule",
             first + r" & $\Delta$Brier & $\Delta$E-SHD & $\Delta$E-F1 & $\Delta$AUROC \\",
             r"\midrule"]
    for slug, condition in rows_spec:
        pooled = summary["methods"][slug]["pooled"][condition]
        name = PAIRED_LABEL[condition] if kind == "paired" else NAMES[slug]
        cells_text = []
        for metric, decimals in PAIRED_METRICS:
            value = pooled.get(metric)
            mean = f"{value['mean']:+.{decimals}f}" if value is not None else ""
            # A difference that rounds to zero carries no sign
            if mean.lstrip("+-").strip("0.") == "":
                mean = mean.lstrip("+-")
            cells_text.append("--" if value is None
                              else f"${mean} \\pm {value['se']:.{decimals}f}$")
        lines.append(" & ".join([name] + cells_text) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Cost table (from cost_summary.json)
# ---------------------------------------------------------------------------
def cost_table(summary: Dict[str, Any], conditions_arg: Sequence[str]) -> str:
    """
    Builds the table of wall times, one timing replicate per method and
    condition.

    Args:
        summary: Content of ``cost_summary.json``
        conditions_arg: Columns as ``<condition>:<N>`` (N is informative; the
            timing run has one N per condition)

    Returns:
        LaTeX source of the tabular
    """
    conditions = [c.split(":")[0] for c in conditions_arg]
    lines = [r"\begin{tabular}{l" + "r" * len(conditions) + "}", r"\toprule",
             "Method & " + " & ".join(COST_HEAD.get(c, c) for c in conditions) + r" \\",
             r"\midrule"]
    by_key = {(row["method"], row["condition"]): row for row in summary["rows"]}
    top = {c: best([(by_key.get((m, c)) or {}).get("wall_s") for m in ORDER], 0, True)
           for c in conditions}
    for method in ORDER:
        row = [NAMES[method]]
        for condition in conditions:
            timing = by_key.get((method, condition))
            if timing is None or timing.get("wall_s") is None:
                row.append("--")
            else:
                text = f"{timing['wall_s']:.0f}"
                bold = is_best(timing["wall_s"], top[condition], 0)
                row.append(f"\\textbf{{{text}}}" if bold else text)
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def load_cells(summary: Dict[str, Any]) -> Cells:
    """
    Indexes the cells of a summary by (method, condition, n).

    Args:
        summary: Content of an aggregated summary (files without ``cells``
            give an empty mapping)

    Returns:
        Mapping (method, condition, n) -> cell
    """
    cells: Cells = {}
    for cell in summary.get("cells", []):
        key = (cell["method"], cell["condition"], cell["n"])
        if key in cells:
            raise SystemExit(f"several configurations for {key}; "
                             "tables need one configuration per cell")
        cells[key] = cell
    return cells


def main() -> int:
    """Parses the command line and writes one LaTeX table."""
    parser = argparse.ArgumentParser(description="LaTeX tables from stored summaries.")
    parser.add_argument("--summary", required=True)
    parser.add_argument("--kind", required=True,
                        choices=["sachs", "condition", "cost", "shift", "paired",
                                 "ablation_paired"])
    parser.add_argument("--condition", help="condition of --kind condition")
    parser.add_argument("--conditions", nargs="*",
                        help="shift: the sample size; cost: <condition>:<N> columns")
    parser.add_argument("--method", help="--kind paired: method compared with OMEN")
    parser.add_argument("--extra-rows",
                        help="JSON file of reference rows. --kind sachs: the output of "
                             "empty_graph_reference.py; --kind shift: the merged "
                             "output of reference_rows.py (its empty-graph row)")
    parser.add_argument("--replace-cells",
                        help="summary whose cells replace those with the same "
                             "(method, condition, N)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    summary_path = Path(args.summary) if os.path.isabs(args.summary) else WORK / args.summary
    with open(summary_path) as fh:
        summary = json.load(fh)
    cells = load_cells(summary)
    source = f"{workspace_relative(summary_path)} " \
             f"(sha256 {hashlib.sha256(summary_path.read_bytes()).hexdigest()[:16]})"

    if args.replace_cells:
        replace_path = (Path(args.replace_cells) if os.path.isabs(args.replace_cells)
                        else WORK / args.replace_cells)
        with open(replace_path) as fh:
            replaced = load_cells(json.load(fh))
        cells.update(replaced)
        digest = hashlib.sha256(replace_path.read_bytes()).hexdigest()[:16]
        source += (f"; {len(replaced)} cell(s) replaced from "
                   f"{workspace_relative(replace_path)} (sha256 {digest})")

    if args.kind == "sachs":
        tex = sachs_table(cells, args.extra_rows)
    elif args.kind == "condition":
        tex = condition_table(cells, args.condition)
    elif args.kind == "shift":
        extra_path = args.extra_rows
        if extra_path and not os.path.isabs(extra_path):
            extra_path = str(WORK / extra_path)
        tex = shift_table(cells, args.conditions[0] if args.conditions else "1000", extra_path)
        if extra_path:
            digest = hashlib.sha256(Path(extra_path).read_bytes()).hexdigest()[:16]
            source += (f"; empty-graph row from {workspace_relative(Path(extra_path))} "
                       f"(sha256 {digest})")
    elif args.kind in ("paired", "ablation_paired"):
        tex = paired_table(summary, args.kind, args.method)
    else:
        if "rows" not in summary:
            raise SystemExit("--kind cost needs a cost_summary.py file (key 'rows')")
        tex = cost_table(summary, args.conditions)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tex = f"% generated by paper_results_reproduce/scripts/make_tables.py from {source}\n" + tex
    tmp = out.with_suffix(".tmp")
    tmp.write_text(tex)
    os.replace(tmp, out)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
