"""
Unit tests for the SynTReN condition (decision D-030)

- Group, dimension, seeds and result path of the ``syntren`` condition
- The GraN-DAG edge convention (A[i, j] = 1 means i -> j), checked on the
  Sachs graph shipped with the same files
- The ten SynTReN cells: shapes, binary acyclic graphs, convention

The data tests are skipped when the SynTReN files are not present
(``$OMEN_SYNTREN_DIR`` or ``$OMEN_WORK/data/syntren/npy``).

Author: Shrenik Zinage
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # paper_results_reproduce/

from fair import cells as C  # noqa: E402
from fair import methods as M  # noqa: E402
from fair import run_cell as RC  # noqa: E402

_DATA = C.syntren_dir()
needs_data = pytest.mark.skipif(not (_DATA / "data1.npy").exists(),
                                reason=f"SynTReN files not in {_DATA}")


def _acyclic(A: np.ndarray) -> bool:
    """Returns True if the directed graph A (either convention) has no cycle."""
    A = A.copy()
    while A.shape[0]:
        roots = np.where(A.sum(0) == 0)[0]
        if len(roots) == 0:
            return False
        keep = np.setdiff1d(np.arange(A.shape[0]), roots)
        A = A[np.ix_(keep, keep)]
    return True


class TestSyntrenProtocol:
    """Protocol bindings of the SynTReN condition."""

    def test_group_is_nonlinear_p25(self):
        """SynTReN is a shift condition of the nonlinear p = 25 group."""
        assert M.group_of("syntren") == "nl_p25"
        assert M.p_of("syntren") == 20

    def test_matched_prior_uses_its_own_p(self):
        """rho = 3 / (p - 1) with p = 20."""
        assert M.rho_for(20) == pytest.approx(3 / 19)

    def test_seed_and_path_follow_the_fixed_dataset_rule(self):
        """Fixed datasets hash the literal "split" and store under nsplit/."""
        out = RC.default_out("final", "omen", "syntren", None, 0)
        assert str(out).endswith("results/bench/final/omen/syntren/nsplit/cfg0")
        assert RC.rep_seed("omen", "syntren", "split", 1) != RC.rep_seed("omen", "sachs", "split", 1)

    def test_final_manifest_lists_ten_datasets(self):
        """The final split holds datasets 1-10; the search split holds none."""
        final = [c for c in C.split_manifest("final") if c["condition"] == "syntren"]
        search = [c for c in C.split_manifest("search") if c["condition"] == "syntren"]
        assert [c["split"] for c in final] == list(range(1, 11))
        assert search == []


@needs_data
class TestSyntrenData:
    """The ten SynTReN datasets as the runner sees them."""

    def test_gran_dag_convention_on_sachs(self):
        """GraN-DAG's Sachs graph has Raf -> Mek, Mek -> Erk, PKA -> Raf as G[i, j] = 1."""
        path = _DATA / "gran_sachs_DAG1.npy"
        if not path.exists():
            pytest.skip("GraN-DAG Sachs graph not extracted")
        G = np.load(path, allow_pickle=False)
        raf, mek, erk, pka = 0, 1, 5, 7          # order of GraN-DAG's sachs-header.npy
        assert G[raf, mek] == 1 and G[mek, raf] == 0
        assert G[mek, erk] == 1 and G[erk, mek] == 0
        assert G[pka, raf] == 1 and G[raf, pka] == 0

    @pytest.mark.parametrize("i", list(range(1, 11)))
    def test_cell(self, i):
        """Each cell is [500, 20] with a binary acyclic graph in the j -> i convention."""
        cell = RC.build_cell("syntren", None, i)
        G = np.load(_DATA / f"DAG{i}.npy", allow_pickle=False).astype(int)
        assert cell.X.shape == (500, 20) and cell.X.dtype == np.float32
        assert np.isfinite(cell.X).all() and (cell.X.std(0) > 0).all()
        assert set(np.unique(cell.true_adj)) <= {0, 1}
        assert np.array_equal(cell.true_adj, G.T)
        assert _acyclic(cell.true_adj)
        assert cell.n == 500 and cell.rep == i and cell.condition == "syntren"

    def test_unknown_dataset_raises(self):
        """Only ids 1-10 exist."""
        with pytest.raises(ValueError):
            C.syntren_cell(0)
