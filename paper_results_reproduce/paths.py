"""
Locations used by the OMEN paper pipeline
=========================================

This module is the Python side of ``paper_results_reproduce/env.sh``; the two
implement the same rules.

* ``REPO`` is this repository.
* ``WORK`` holds everything the pipeline writes: ``results/``, ``benchmark/``
  (cell lists and the configuration selection), ``logs/`` and ``paper/``
  (tables and figures).  Default: ``<repo>/work``.
* ``SCRATCH`` holds large regenerable files: training corpora, BCNP's work
  directory and the JAX compilation cache.  Default: ``<work>/scratch``.

A value comes from the environment if it is set there (``OMEN_WORK``,
``OMEN_SCRATCH``, ...), else from ``paper_results_reproduce/local.env``
(``KEY=VALUE`` lines with absolute paths, not tracked by git), else from the
defaults above.

Usage
-----
    from paths import WORK, SCRATCH, setting

    bcnp_repo = setting("BCNP_REPO", REPO / "external" / "CausalStructureNeuralProcess")

Author: Shrenik Zinage
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Union

# ---------------------------------------------------------------------------
# Repository layout
# ---------------------------------------------------------------------------
REPO = Path(__file__).resolve().parents[1]   # Repository root.
PAPER = REPO / "paper_results_reproduce"     # The paper pipeline (this directory).
CONFIG = PAPER / "config"                    # Frozen configuration selection and records.
SCRIPTS = PAPER / "scripts"                  # Analysis, table and figure scripts.
SLURM = PAPER / "slurm"                      # Slurm job scripts.


# ---------------------------------------------------------------------------
# Settings: environment, then local.env, then default
# ---------------------------------------------------------------------------
def _read_local_env() -> Dict[str, str]:
    """
    Reads ``paper_results_reproduce/local.env`` if it exists.

    Blank lines, comment lines and lines without ``=`` are skipped.  A leading
    ``export`` is dropped, one pair of surrounding quotes is removed from the
    value, and a leading ``~`` is expanded, as ``env.sh`` does.

    Returns:
        Mapping from variable name to value (empty when there is no file)
    """
    local_env = PAPER / "local.env"
    values: Dict[str, str] = {}
    if local_env.exists():
        for line in local_env.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.removeprefix("export ").strip()
            values[key] = os.path.expanduser(value.strip().strip("\"'"))
    return values


_LOCAL = _read_local_env()


def setting(name: str, default: Union[str, Path]) -> str:
    """
    Returns the value of a pipeline setting.

    Args:
        name: Variable name, for example ``"OMEN_WORK"``
        default: Value used when neither the environment nor ``local.env``
            sets the variable (an empty value counts as unset)

    Returns:
        The value as a string
    """
    return os.environ.get(name) or _LOCAL.get(name) or str(default)


# ---------------------------------------------------------------------------
# Workspace
# ---------------------------------------------------------------------------
WORK = Path(setting("OMEN_WORK", REPO / "work"))             # Everything the pipeline writes.
SCRATCH = Path(setting("OMEN_SCRATCH", WORK / "scratch"))    # Large regenerable files.
RESULTS = WORK / "results"          # Benchmark, training and analysis results.
