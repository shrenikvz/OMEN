"""
Shared paths and constants of the BCNP drivers
==============================================

BCNP (Bayesian Causal Neural Process) is PyTorch code that is NOT part of this
repository.  The drivers in this directory run a checkout of

    https://github.com/Anish144/CausalStructureNeuralProcess
    commit 4dd32a905b0192d58a056a92ce5784882a868ff7

unmodified, in its own Python environment.  This module tells them where the
checkout, the interpreter and the work directory are.

Every value can be overridden from the environment (or from
``paper_results_reproduce/local.env``, see ``paths.py``), so the drivers work
from Slurm jobs, from the JAX-side wrapper and from tests without editing
code:

    BCNP_REPO     the checkout (default <repo>/external/CausalStructureNeuralProcess)
    BCNP_PYTHON   interpreter of the BCNP environment
                  (default $OMEN_WORK/envs/bcnp-torch/bin/python)
    BCNP_WORK     BCNP's work directory (default $OMEN_SCRATCH/bcnp_work)

Nothing in here imports torch or tensorflow; it is safe to import from either
Python environment.

Author: Shrenik Zinage
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, Optional

# ---------------------------------------------------------------------------
# Path plumbing -- paths.py lives one directory up, in paper_results_reproduce/.
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import REPO, SCRATCH, WORK, setting  # noqa: E402

# ---------------------------------------------------------------------------
# Locations
# ---------------------------------------------------------------------------
#: Workspace root (results/ live here); see paper_results_reproduce/paths.py.
PROJECT_ROOT = WORK

#: BCNP repository root -- this is what goes on PYTHONPATH.
BCNP_REPO = Path(setting("BCNP_REPO", REPO / "external" / "CausalStructureNeuralProcess"))
#: ``ml2_meta_causal_discovery`` package dir inside the BCNP repo.
BCNP_PKG = BCNP_REPO / "ml2_meta_causal_discovery"
#: Directory that holds BCNP's own train / test scripts.
BCNP_EXP_DIR = BCNP_PKG / "experiments" / "causal_classification"
BCNP_TRAIN_SCRIPT = BCNP_EXP_DIR / "train_causal_classify.py"

#: Python interpreter of the BCNP env (py3.9, torch 2.4, tf-cpu 2.8.4).
BCNP_PYTHON = Path(setting("BCNP_PYTHON", WORK / "envs" / "bcnp-torch" / "bin" / "python"))

#: Scratch work dir (BCNP's ``--work_dir``): data under
#: ``datasets/data/synth_training_data/<data_file>/{train,val,test}``, models
#: under ``experiments/causal_classification/models/<run_name>``.
BCNP_WORK = Path(setting("BCNP_WORK", SCRATCH / "bcnp_work"))

# ---------------------------------------------------------------------------
# Names of the reproduction run
# ---------------------------------------------------------------------------
#: Name of the Table-7 reproduction corpus (and its smoke-test sibling).
REPRO_DATA_FILE = "linear_20var_ER20_repro"
SMOKE_DATA_FILE = "linear_20var_ER20_repro_smoke"

#: Shipped generator config for Linear ER20 (Table 7).
SHIPPED_GRAPH_ARGS = (
    BCNP_PKG / "datasets" / "data" / "synth_training_data"
    / "linear_20var_ER20" / "train" / "graph_args.json"
)

#: Default run name for the reproduction model (mirrors the naming scheme of
#: ``hx1_large_model.pbs``: <decoder>_<data>_NH_NE_ND_DM_DF_BS).
REPRO_RUN_NAME = (
    "bcnp_probabilistic_linear_20var_ER20_repro_NH8_NE4_ND4_DM512_DF1024_BS32_NPS100"
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def data_dir(work_dir: Path, data_file: str) -> Path:
    """Returns the directory of a corpus inside a BCNP work directory."""
    return Path(work_dir) / "datasets" / "data" / "synth_training_data" / data_file


def model_dir(work_dir: Path, run_name: str) -> Path:
    """Returns the checkpoint directory of a run inside a BCNP work directory."""
    return Path(work_dir) / "experiments" / "causal_classification" / "models" / run_name


def bcnp_subprocess_env(extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """
    Builds the environment for running BCNP code in its own interpreter.

    Args:
        extra: Variables set on top of the result

    Returns:
        A copy of ``os.environ`` with ``PYTHONPATH`` set to the BCNP checkout
        only, Weights & Biases disabled and ``JAX_PLATFORMS`` removed
    """
    env = dict(os.environ)
    # Exactly the BCNP repo: a JAX-side PYTHONPATH (src/, the baselines) must not
    # leak into the torch interpreter.
    env["PYTHONPATH"] = str(BCNP_REPO)
    env["WANDB_MODE"] = "disabled"
    env.setdefault("WANDB_SILENT", "true")
    env.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    # A JAX parent process must not leak its platform pinning into torch.
    env.pop("JAX_PLATFORMS", None)
    if extra:
        env.update(extra)
    return env
