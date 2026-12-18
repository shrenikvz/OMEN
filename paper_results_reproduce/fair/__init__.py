"""
Benchmark harness of the OMEN paper
===================================

Every method of the benchmark runs through this package under one protocol
(``FAIRNESS.md``):

* ``cells.py`` defines the conditions and the disjoint search / final splits
  and builds the datasets;
* ``score.py`` scores every method through the same path (the functions of
  ``omen.metrics`` plus the additional metrics declared in ``score.py``);
* ``methods.py`` registers one adapter per method (``adapters/``);
* ``run_cell.py`` runs one cell and writes its result files.

Author: Shrenik Zinage
"""

import sys as _sys
from pathlib import Path as _Path

# The package lives in paper_results_reproduce/, next to the case_N modules
# (dataset generators, the Sachs loader, the shared conventions and the
# baseline runners).  Put that directory on the path so that ``case_4.common``
# and friends import whether or not env.sh was sourced.
_PRR = str(_Path(__file__).resolve().parents[1])
if _PRR not in _sys.path:
    _sys.path.insert(0, _PRR)

# The SVI-DAG baseline is a package (``svidag``) that its runners import by
# name; it lives with the other baselines.
_SVIDAG = str(_Path(__file__).resolve().parents[2]
              / "other_algorithms" / "codes_jax" / "svidag")
if _SVIDAG not in _sys.path:
    _sys.path.insert(0, _SVIDAG)
