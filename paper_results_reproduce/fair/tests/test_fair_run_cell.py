"""
Unit tests for fair/run_cell.py

- Replicate seeds (frozen values) and result paths
- Failure isolation, resume and the cell summary
- Atomic JSON writes
- Command line
- Dataset construction for the synthetic conditions

Author: Test Suite for OMEN
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # paper_results_reproduce/

from fair import methods as M  # noqa: E402
from fair import run_cell as RC  # noqa: E402
from fair.cells import Cell  # noqa: E402
from omen.metrics import dag_to_cpdag  # noqa: E402

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
P = 25
G = np.zeros((P, P), int)
for i in range(P - 1):
    G[i, i + 1] = 1                                  # chain, i -> j


def fake_cell(condition, n, rep):
    """Returns a chain-graph cell with noise data."""
    X = np.random.default_rng(rep).normal(size=(n, P)).astype(np.float32)
    return Cell(X, G.T.astype(np.int32), dag_to_cpdag(G).T.astype(np.int32), condition, n, rep)


class Counter:
    """Fake adapter that records its seeds and fails on chosen ones."""

    def __init__(self, fail_reps=()):
        self.calls, self.fail_reps = [], set(fail_reps)

    def __call__(self, X, p, group, cfg, seed, S):
        self.calls.append(seed)
        if len(self.calls) and seed in self.fail_reps:
            raise RuntimeError("boom")
        A = np.repeat(G[None], S, 0).astype(np.uint8)
        A[: S // 2, 0, 1] = 0                        # half the samples miss one edge
        return A, "i_to_j", {"note": "fake"}


def make_spec(adapter):
    """Returns a two-config method specification around ``adapter``."""
    return M.MethodSpec("Fake", "fake", adapter, lambda g: {"a": 1},
                        lambda g: [{"a": 1}, {"a": 2}], requirements={"gpu": False})


def _hash_seed(key, condition, n, rep):
    """Returns the seed formula evaluated on an explicit seed key."""
    digest = hashlib.sha256(f"{key}|{condition}|{n}|{rep}".encode()).hexdigest()
    return int(digest[:8], 16) & 0x7FFFFFFF


# ---------------------------------------------------------------------------
# Seeds and paths
# ---------------------------------------------------------------------------
class TestSeedsAndPaths:
    """Tests for rep_seed and default_out."""

    def test_seed_is_a_function_of_method_condition_n_rep(self):
        """The seed should be deterministic and differ across its four arguments."""
        s = RC.rep_seed("dds", "lin_er_p25", 100, 100)
        assert s == RC.rep_seed("dds", "lin_er_p25", 100, 100)
        assert len({RC.rep_seed("dds", "lin_er_p25", 100, r) for r in range(100, 104)}) == 4
        assert s != RC.rep_seed("bcd", "lin_er_p25", 100, 100)
        assert s != RC.rep_seed("dds", "lin_er_p25", 1000, 100)
        assert 0 <= s < 2 ** 31

    def test_omen_seed_is_frozen(self):
        """The OMEN seed should keep the value the reported results were drawn with."""
        assert RC.rep_seed("omen", "lin_er_p25", 100, 0) == 345435455

    def test_seed_keys_cover_omen_and_its_ablations(self):
        """OMEN and every ablation should have a seed key of their own."""
        assert sorted(RC.SEED_KEYS) == sorted(["omen"] + list(M.ABLATIONS))
        assert len(set(RC.SEED_KEYS.values())) == len(RC.SEED_KEYS)
        for slug, key in RC.SEED_KEYS.items():
            assert RC.rep_seed(slug, "nl_er_p25", 30, 1) == _hash_seed(key, "nl_er_p25", 30, 1)

    def test_other_methods_hash_their_own_slug(self):
        """A method without a seed key should hash its slug."""
        for slug in ("svidag", "bayesdag", "dds", "bcd", "dibs", "bcnp"):
            assert slug not in RC.SEED_KEYS
            assert RC.rep_seed(slug, "sachs", "split", 3) == _hash_seed(slug, "sachs", "split", 3)

    def test_seeds_differ_between_omen_and_its_ablations(self):
        """OMEN and its ablations should draw different seeds on the same cell."""
        slugs = ["omen"] + sorted(M.ABLATIONS)
        assert len({RC.rep_seed(s, "lin_er_p25", 100, 0) for s in slugs}) == len(slugs)

    def test_result_path_uses_the_method_slug(self):
        """The default output directory should be named after the method slug."""
        out = RC.default_out("final", "omen", "lin_er_p25", 100, 0)
        assert str(out).endswith("results/bench/final/omen/lin_er_p25/n100/cfg0")
        out = RC.default_out("search", "svidag", "sachs", None, 2)
        assert str(out).endswith("results/bench/search/svidag/sachs/nsplit/cfg2")


# ---------------------------------------------------------------------------
# Running a cell
# ---------------------------------------------------------------------------
class TestRunCell:
    """Tests for run_cell and atomic_write_json."""

    def test_failure_isolation_resume_and_summary(self, tmp_path):
        """A failed replicate should not stop the cell and should be re-run on resume."""
        reps = [100, 101, 102]
        bad_seed = RC.rep_seed("fake", "lin_er_p25", 50, 101)
        ad = Counter(fail_reps={bad_seed})
        spec = make_spec(ad)
        nf = RC.run_cell(spec, "search", "lin_er_p25", 50, reps, 1, tmp_path, cell_fn=fake_cell,
                         num_samples=20, log=lambda *a: None)
        assert nf == 1 and len(ad.calls) == 3
        assert (tmp_path / "rep100.json").exists() and (tmp_path / "rep102.json").exists()
        assert not (tmp_path / "rep101.json").exists()
        fail = json.loads((tmp_path / "rep101.failed.json").read_text())
        assert "boom" in fail["error"] and "Traceback" in fail["traceback"]
        assert fail["seed"] == bad_seed
        assert not (tmp_path / "summary.json").exists()           # not all reps done
        rec = json.loads((tmp_path / "rep100.json").read_text())
        assert rec["config"] == {"a": 2} and rec["config_index"] == 1
        assert rec["group"] == "lin_p25"
        assert rec["info"]["wall_s"] >= 0 and rec["info"]["device"]
        assert rec["metrics"]["num_samples"] == 20
        freq = np.array(rec["posterior"]["edge_freq"])
        assert freq[1, 0] == 0.5 and freq[2, 1] == 1.0            # scorer convention: j -> i
        assert rec["posterior"]["unique_graphs"] == 2
        # Resume: only the failed rep is re-run, the failure file is removed and
        # the summary appears.
        ad2 = Counter()
        nf = RC.run_cell(make_spec(ad2), "search", "lin_er_p25", 50, reps, 1, tmp_path,
                         cell_fn=fake_cell, num_samples=20, log=lambda *a: None)
        assert nf == 0 and ad2.calls == [bad_seed]
        assert not (tmp_path / "rep101.failed.json").exists()
        summ = json.loads((tmp_path / "summary.json").read_text())
        assert summ["reps"] == reps and summ["metrics"]["repo_dag_E_SHD"]["n"] == 3
        assert summ["metrics"]["repo_dag_E_SHD"]["mean"] == pytest.approx(0.5)
        assert summ["metrics"]["repo_dag_E_SHD"]["se"] == pytest.approx(0.0)
        assert not list(tmp_path.glob(".*tmp*"))

    def test_atomic_write_never_leaves_partial_file(self, tmp_path, monkeypatch):
        """A failed write should leave the old file intact and no temporary file."""
        target = tmp_path / "rep0.json"
        RC.atomic_write_json(target, {"ok": 1})

        def broken_dump(obj, f, **kw):
            f.write('{"partial": ')
            raise IOError("disk full")
        monkeypatch.setattr(RC.json, "dump", broken_dump)
        with pytest.raises(IOError):
            RC.atomic_write_json(target, {"ok": 2})
        monkeypatch.undo()
        assert json.loads(target.read_text()) == {"ok": 1}      # old content intact
        with pytest.raises(IOError):
            monkeypatch.setattr(RC.json, "dump", broken_dump)
            RC.atomic_write_json(tmp_path / "new.json", {"x": 1})
        monkeypatch.undo()
        assert not (tmp_path / "new.json").exists()
        assert not list(tmp_path.glob(".*tmp*"))                  # temp files cleaned up

    def test_bad_config_index_is_rejected(self, tmp_path):
        """A configuration index outside the grid should raise IndexError."""
        with pytest.raises(IndexError):
            RC.run_cell(make_spec(Counter()), "search", "lin_er_p25", 50, [0], 5, tmp_path,
                        cell_fn=fake_cell)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
class TestCommandLine:
    """Tests for main."""

    def test_cli_parses_and_uses_default_out(self, tmp_path, monkeypatch):
        """The command line should resolve the method and the default output directory."""
        seen = {}

        def fake_run_cell(spec, stage, cond, n, reps, k, out, config=None, num_samples=1000):
            seen.update(spec=spec.slug, stage=stage, cond=cond, n=n, reps=reps, k=k, out=out,
                        config=config)
            return 0
        monkeypatch.setattr(RC, "run_cell", fake_run_cell)
        cfg = tmp_path / "c.json"
        cfg.write_text('{"regr": 0.1}')
        rc = RC.main(["--method", "DDS", "--stage", "final", "--condition", "nl_er_p25",
                      "--n", "1000", "--reps", "0,1,2", "--config-index", "3",
                      "--config-json", str(cfg)])
        assert rc == 0 and seen["spec"] == "dds" and seen["reps"] == [0, 1, 2]
        assert seen["config"] == {"regr": 0.1}
        assert str(seen["out"]).endswith("results/bench/final/dds/nl_er_p25/n1000/cfg3")
        RC.main(["--method", "svidag", "--stage", "search", "--condition", "sachs",
                 "--reps", "0,1", "--config-index", "0"])
        assert str(seen["out"]).endswith("results/bench/search/svidag/sachs/nsplit/cfg0")
        RC.main(["--method", "omen", "--stage", "final", "--condition", "lin_er_p25",
                 "--n", "100", "--reps", "0", "--config-index", "0"])
        assert seen["spec"] == "omen"
        assert str(seen["out"]).endswith("results/bench/final/omen/lin_er_p25/n100/cfg0")


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------
class TestBuildCell:
    """Tests for build_cell."""

    @pytest.mark.parametrize("cond", ["nl_er_p25", "lin_er_p25", "lin_er_p50_from25",
                                      "nl_sf_p25"])
    def test_build_cell_synthetic_conditions(self, cond):
        """A cell should have the condition's shape and edge count and be deterministic."""
        c = RC.build_cell(cond, 32, 100)
        p = M.p_of(cond)
        assert c.X.shape == (32, p) and c.true_adj.shape == (p, p)
        assert c.true_cpdag.shape == (p, p)
        if cond != "nl_sf_p25":                    # scale-free graphs have no fixed edge count
            assert c.true_adj.sum() == {25: 40, 50: 80}[p]
        np.testing.assert_array_equal(c.true_cpdag, dag_to_cpdag(c.true_adj.T).T)
        # Deterministic and disjoint from the final replicate with the same n.
        np.testing.assert_array_equal(RC.build_cell(cond, 32, 100).X, c.X)
        assert not np.array_equal(RC.build_cell(cond, 32, 0).X, c.X)
