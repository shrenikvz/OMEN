'''
Main entry point for running a trained OMEN model on your own data.

Draws posterior samples over DAGs for one dataset and writes them to a
directory:

    graphs.npy               sampled DAGs [S, d, d] uint8, G[i, j] = 1 means
                             i -> j
    edge_probabilities.csv   P[i, j] = fraction of samples with i -> j (with
                             variable names when the data file has a header)
    summary.json             inputs, settings and a few statistics

Usage:
    python main.py --data my_data.csv --model nonlinear_p25 \
        --num-samples 1000 --seed 0 --out results_dir

``--data`` is a CSV/TSV/whitespace-separated text file (one row per
observation, one column per variable, optional header line) or a ``.npy``
array [n, d].  ``--model`` is a released model (``linear_p25``,
``nonlinear_p25``) or the path of a checkpoint directory.  Run
``python main.py --help`` for all options.  The same program is available as
``python -m omen.pretrained`` once the package is installed.

Author: Shrenik Zinage
'''

import sys
from pathlib import Path

# Add src/ to Python path for direct script execution (no pip install needed)
PROJECT_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PROJECT_ROOT / "src"
if SRC_ROOT.exists():
    sys.path.insert(0, str(SRC_ROOT))

from omen.pretrained import main  # noqa: E402


if __name__ == "__main__":
    sys.exit(main(prog="python main.py"))
