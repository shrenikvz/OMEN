#!/usr/bin/env python
"""
Check that the Python environment can run OMEN and the benchmark
================================================================

``setup_env.sh`` runs this script after it has built the conda environment;
it can also be run by hand at any time.  It checks, in order:

    1. the Python version is one that pyproject.toml supports
    2. JAX imports, and which devices it sees
    3. the packages whose version matters most have their pinned version
    4. ``omen`` and the SVI-DAG baseline import
    5. the benchmark harness and the code of the baselines import (the
       baselines are reached through ``sys.path``, not installed)
    6. the Sachs data loads

A missing GPU is a warning, not a failure: sampling from a trained OMEN model
and regenerating the paper's tables and figures work on CPU.

Usage
-----
    python scripts/check_env.py

Exit status: 0 when every required check passed, else 1.

Author: Shrenik Zinage
"""

from __future__ import annotations

import os
import sys
import traceback
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import List

# ---------------------------------------------------------------------------
# Path plumbing: the same import path the benchmark uses (src/ for omen,
# other_algorithms/codes_jax/svidag for the SVI-DAG baseline, paper_results_reproduce/ for the fair and case_4 packages), so the
# check does not depend on the editable install.
# ---------------------------------------------------------------------------
REPO = Path(__file__).resolve().parents[1]
for _path in (REPO / "paper_results_reproduce", REPO / "src",
              REPO / "other_algorithms" / "codes_jax" / "svidag"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# Pinned versions whose change would alter results or break the CUDA plugin
# (requirements.txt and requirements-omen.txt hold the full list).
EXPECTED = {
    "jax": "0.5.0",
    "jaxlib": "0.5.0",
    "flax": "0.10.3",
    "optax": "0.2.4",
    "numpy": "2.2.0",
    "scipy": "1.14.1",
    "networkx": "3.4.2",
    "scikit-learn": "1.6.0",
    "h5py": "3.16.0",
}
SACHS_ROWS = 7466                   # Rows of the pooled Sachs dataset.

FAILURES: List[str] = []
WARNINGS: List[str] = []


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def ok(message: str) -> None:
    """Prints a passed check."""
    print(f"  [ ok ] {message}")


def warn(message: str) -> None:
    """Prints and records a warning."""
    print(f"  [warn] {message}")
    WARNINGS.append(message)


def fail(message: str) -> None:
    """Prints and records a failed check."""
    print(f"  [FAIL] {message}")
    FAILURES.append(message)


def section(title: str) -> None:
    """Prints a section title."""
    print(f"\n{title}")
    print("-" * len(title))


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------
def check_python() -> None:
    """Checks the interpreter version and reports the conda environment."""
    info = sys.version_info
    print(f"  interpreter: {sys.executable}")
    if (3, 10) <= (info.major, info.minor) < (3, 13):
        ok(f"Python {info.major}.{info.minor}.{info.micro}")
        if info.minor != 11:
            warn(f"the paper's runs used Python 3.11; this is 3.{info.minor}")
    else:
        fail(f"Python {info.major}.{info.minor} is outside the supported range "
             "(>= 3.10, < 3.13)")
    if os.environ.get("CONDA_DEFAULT_ENV"):
        ok(f"conda environment: {os.environ['CONDA_DEFAULT_ENV']}")
    else:
        warn("not inside a conda environment (CONDA_DEFAULT_ENV is unset); "
             "fine if the packages were installed another way")


def check_jax() -> bool:
    """
    Checks that JAX imports and lists its devices.

    Returns:
        True when JAX sees a GPU
    """
    try:
        import jax

        devices = jax.devices()
        ok(f"jax imported, backend = {jax.default_backend()}")
        for device in devices:
            print(f"         device: {device}")
        if any(device.platform in ("gpu", "cuda", "rocm") for device in devices):
            ok(f"{len(devices)} GPU device(s) visible to JAX")
            return True
        warn("no GPU visible to JAX; everything runs on CPU.\n"
             "         Sampling from a trained OMEN model and regenerating the "
             "tables and\n"
             "         figures are fine on CPU; meta-training and the baselines "
             "need a GPU.\n"
             "         If a GPU was expected: check nvidia-smi, then that the "
             "CUDA wheels\n"
             "         are installed (pip install -r requirements-cuda12.txt).")
    except Exception as error:  # noqa: BLE001
        fail(f"could not import jax or list its devices: {type(error).__name__}: {error}")
        traceback.print_exc()
    return False


def check_versions() -> None:
    """Compares installed versions with the pinned ones in ``EXPECTED``."""
    for package, wanted in sorted(EXPECTED.items()):
        try:
            installed = version(package)
        except PackageNotFoundError:
            fail(f"{package} is not installed (pinned: {wanted})")
            continue
        if installed == wanted:
            ok(f"{package}=={installed}")
        else:
            warn(f"{package}=={installed}, pinned {wanted}; results may differ "
                 "from the paper's numbers")


def check_packages() -> None:
    """Checks that ``omen`` and the SVI-DAG baseline (``svidag``) import."""
    try:
        import omen
        from omen import infer  # noqa: F401
        from omen.model import OMEN  # noqa: F401

        ok(f"omen imported from {Path(omen.__file__).parent}")
    except Exception as error:  # noqa: BLE001
        fail(f"could not import omen: {type(error).__name__}: {error}")
        traceback.print_exc()
    try:
        import svidag
        from svidag import config  # noqa: F401
        from svidag.model import SVIDAGModel  # noqa: F401

        ok(f"svidag imported from {Path(svidag.__file__).parent}")
    except Exception as error:  # noqa: BLE001
        fail(f"could not import svidag: {type(error).__name__}: {error}")
        traceback.print_exc()


def check_benchmark() -> None:
    """
    Checks that the benchmark harness and the baselines' code import.

    The baselines live under ``other_algorithms/codes_jax/`` and are put on
    ``sys.path`` by their wrappers, so an error here means that tree is
    incomplete or a package one baseline needs is absent.
    """
    try:
        from fair.methods import ABLATIONS, METHODS

        slugs = [spec.slug for spec in METHODS.values()]
        ok(f"benchmark harness imported: {len(slugs)} methods ({', '.join(slugs)}), "
           f"{len(ABLATIONS)} ablations")

        from case_4.baselines import bcd_runner, dds_runner, dibs_wrapper  # noqa: F401
        from fair.adapters import bayesdag_fair, svidag_fair  # noqa: F401

        ok("wrappers of DiBS, BCD Nets, DDS, BayesDAG and SVI-DAG imported")

        # DiBS imports imageio through dibs.utils; a missing package shows here
        from dibs.inference import MarginalDiBS  # noqa: F401

        ok("dibs.inference imported")
    except Exception as error:  # noqa: BLE001
        fail(f"benchmark import failed: {type(error).__name__}: {error}")
        traceback.print_exc()


def check_sachs() -> None:
    """
    Checks that the Sachs data loads.

    The top-level import of cdt needs torch, which is not in the lockfile;
    the loader reads the CSV files bundled with cdt directly.
    """
    try:
        from case_4.common import load_sachs_full

        sachs = load_sachs_full()
        ok(f"Sachs loaded: X = {sachs.X.shape}, {int(sachs.true_adj.sum())} true edges")
        if sachs.X.shape[0] != SACHS_ROWS:
            warn(f"expected the pooled dataset of {SACHS_ROWS} rows, got "
                 f"{sachs.X.shape[0]}")
    except Exception as error:  # noqa: BLE001
        fail(f"could not load Sachs: {type(error).__name__}: {error}")
        traceback.print_exc()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    """Runs every check and prints the report."""
    print("=" * 75)
    print("  OMEN environment check")
    print("=" * 75)

    section("1. Python")
    check_python()
    section("2. JAX backend and devices")
    gpu_available = check_jax()
    section("3. Pinned versions")
    check_versions()
    section("4. omen and the SVI-DAG baseline")
    check_packages()
    section("5. Benchmark harness and baselines")
    check_benchmark()
    section("6. Sachs data")
    check_sachs()

    print()
    print("=" * 75)
    if FAILURES:
        print(f"  {len(FAILURES)} CHECK(S) FAILED")
        for message in FAILURES:
            print(f"    - {message.splitlines()[0]}")
        print("\n  Fix these first; results would be unreliable.")
    elif WARNINGS:
        print(f"  All required checks passed, with {len(WARNINGS)} warning(s).")
        if not gpu_available:
            print("  No GPU: meta-training and the baselines will be very slow.")
    else:
        print("  All checks passed.")
    if not FAILURES:
        print("\n  Next:")
        print("      pytest -q -m \"not slow\"      # unit tests")
        print("      see README.md for sampling from a trained model and for")
        print("      regenerating the paper's tables and figures")
    print("=" * 75)
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
