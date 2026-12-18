"""
Unit tests for the benchmark adapters (fair/adapters, fair/methods)

- Shared helpers (standardization, matched prior, acyclicity)
- Condition -> group mapping and configuration grids
- SVI-DAG environment overrides
- Binarization rules of BCD Nets and DiBS
- Edge conventions of every adapter on a hand-checked chain
- Checkpoint lookup of the meta-learners

The algorithm libraries are replaced by fakes that return what the library
returns for the chain 0 -> 1 -> 2 (each in its documented orientation), so
each adapter's own post-processing and declared convention are tested end to
end through ``fair.score.score`` without running any fit.

Author: Test Suite for OMEN
"""

import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # paper_results_reproduce/

from fair import methods as M  # noqa: E402
from fair.adapters import (amortized_fair, bayesdag_fair, bcd_fair, dibs_fair,  # noqa: E402
                           svidag_fair)
from fair.adapters.common import edges_per_node_for, is_dag, rho_for, standardize  # noqa: E402
from fair.cells import CONDITIONS  # noqa: E402
from fair.score import score  # noqa: E402
from omen.metrics import dag_to_cpdag  # noqa: E402

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
P = 3
CHAIN = np.zeros((P, P), int)
CHAIN[0, 1] = CHAIN[1, 2] = 1                  # i -> j form: 0 -> 1 -> 2
TRUE_ADJ = CHAIN.T.astype(np.int32)            # scorer convention (j -> i)
TRUE_CPDAG = dag_to_cpdag(CHAIN).T.astype(np.int32)
S = 50
X = np.random.default_rng(0).normal(size=(40, P)).astype(np.float32) * 3 + 1


def _assert_perfect_chain(A: np.ndarray, conv: str) -> None:
    """Asserts that the samples are the chain under ``conv`` and not under its transpose."""
    assert A.shape == (S, P, P) and A.dtype == np.uint8
    out = score(A, conv, TRUE_ADJ, TRUE_CPDAG)
    assert out["repo_dag_E_SHD"] == 0.0, out
    assert out["repo_dag_E_F1"] == 1.0
    # The transposed reading would be the reversed chain: SHD 4 at DAG level.
    flipped = "j_to_i" if conv == "i_to_j" else "i_to_j"
    assert score(A, flipped, TRUE_ADJ, TRUE_CPDAG)["repo_dag_E_SHD"] == 4.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
class TestHelpers:
    """Tests for fair.adapters.common."""

    def test_standardize_matches_standardscaler(self):
        """Standardization should equal sklearn's StandardScaler."""
        from sklearn.preprocessing import StandardScaler
        Z = standardize(X)
        np.testing.assert_allclose(Z, StandardScaler().fit_transform(X.astype(np.float64)),
                                   atol=1e-5)

    def test_rho_and_degree(self):
        """The matched prior should be rho = 3 / (p - 1)."""
        assert rho_for(25) == 3 / 24 and rho_for(11) == 0.3
        assert abs(edges_per_node_for(50) - 1.5) < 1e-12

    def test_is_dag(self):
        """Acyclicity check should reject cycles and self-loops."""
        assert is_dag(CHAIN)
        C = CHAIN.copy()
        C[2, 0] = 1
        assert not is_dag(C)
        assert not is_dag(np.eye(3))


# ---------------------------------------------------------------------------
# Groups and grids
# ---------------------------------------------------------------------------
class TestGroupsAndGrids:
    """Tests for the condition -> group mapping and the configuration grids."""

    def test_group_mapping_covers_all_conditions(self):
        """Every condition should map to one of the configuration groups."""
        expect = {"lin_er_p25": "lin_p25", "nl_er_p25": "nl_p25", "nl_on_lin_p25": "lin_p25",
                  "gp_er_p25": "nl_p25", "lin_er_p50_from25": "lin_p25", "sachs": "sachs"}
        for c, g in expect.items():
            assert M.group_of(c) == g
        for c in CONDITIONS:
            assert M.group_of(c) in M.GROUPS

    def test_registry_order_and_slugs(self):
        """The registry should list the methods in the benchmark order."""
        assert [s.slug for s in M.METHODS.values()] == [
            "svidag", "bayesdag", "dds", "bcd", "dibs", "bcnp", "avici", "omen"]
        assert sorted(M.ABLATIONS) == ["omen_abl_k1", "omen_abl_marginal", "omen_abl_oi",
                                       "omen_abl_pl"]
        assert M.get_method("omen_abl_pl").amortized and M.get_method("BCD Nets").slug == "bcd"

    @pytest.mark.parametrize("name", sorted(M.METHODS))
    @pytest.mark.parametrize("group", M.GROUPS)
    def test_grids_are_small_and_start_at_default(self, name, group):
        """Grids should have 1 to 8 distinct configs with the default first."""
        spec = M.METHODS[name]
        g = spec.grid(group)
        assert 1 <= len(g) <= 8
        assert len({repr(sorted(c.items())) for c in g}) == len(g), "duplicate configs"
        if name != "SVI-DAG":     # SVI-DAG index 0 is the profile setting, compared below
            assert g[0] == spec.default_config(group)

    def test_grid_contents(self):
        """Grid entries should carry the documented default values."""
        assert [c["lambda_sparse"] for c in bayesdag_fair.grid("lin_p25")][0] == 50.0
        assert bayesdag_fair.default_config("lin_p25")["model_type"] == "bayesdag_linear"
        assert bayesdag_fair.default_config("sachs")["model_type"] == "bayesdag_nonlinear"
        assert bayesdag_fair.default_config("nl_p25")["max_epochs"] == 800
        assert bayesdag_fair.default_config("lin_p25")["max_epochs"] == 500
        d = M.METHODS["DDS"].grid("nl_p25")
        assert len(d) == 8 and d[0]["regr"] == 0.01 and d[0]["prior_p"] == 0.01
        assert d[0]["pd_order_type"] == "topk"
        b = M.METHODS["BCD Nets"].grid("lin_p25")[0]
        assert b["num_steps"] == 30000 and b["fixed_tau"] == 0.2 and b["p_l2_reg"] == 1.0
        assert not b["use_alternative_horseshoe_tau"]
        assert [c["weighting"] for c in dibs_fair.grid("nl_p25")] == ["empirical", "mixture"]
        assert dibs_fair.default_config("lin_p25")["model"] == "bge"
        assert dibs_fair.default_config("sachs")["model"] == "nonlinear"
        assert M.METHODS["OMEN"].grid("lin_p25") == [{"variant": "amortized"}]
        sv = svidag_fair.grid("lin_p25")
        assert len(sv) == 8 and sv[0]["z_scale"] == 0.0 and sv[0]["n_particles"] == 20
        assert sv[0]["tempering"] == "profile"
        assert len(svidag_fair.grid("sachs")) == 4
        assert svidag_fair.grid("sachs")[0]["z_scale"] == 1.0
        assert svidag_fair.grid("nl_p25")[0]["n_particles"] == 40

    def test_svidag_env_overrides(self):
        """The SVI-DAG environment should apply the matched prior and the grid choices."""
        cfg = {**svidag_fair.default_config("lin_p25"), "tempering": "none", "z_scale": 1.0,
               "n_particles": 20}
        env = svidag_fair.build_env("lin_p25", cfg, 25)
        assert float(env["SVIDAG_PRIOR_P0"]) == rho_for(25)
        assert "SVIDAG_PRIOR_NU" not in env
        assert env["SVIDAG_N_PARTICLES"] == "20" and "SVIDAG_N_PARTICLES_ABOVE" not in env
        assert not any(k.startswith("SVIDAG_POSTERIOR_") and "Z_SCALE" not in k for k in env)
        assert float(env["SVIDAG_POSTERIOR_Z_SCALE_INTERCEPT"]) == 1.0
        assert env["SVIDAG_POSTERIOR_Z_SCALE_LOG10_SLOPE"] == "0"
        env2 = svidag_fair.build_env("lin_p25", {**cfg, "tempering": "profile"}, 25)
        assert "SVIDAG_POSTERIOR_BIAS_INTERCEPT" in env2
        assert env2["SVIDAG_NUM_ITERS"] == "3000"

    def test_unknown_group_is_rejected(self):
        """Running a method on an unknown group should raise ValueError."""
        with pytest.raises(ValueError, match="Unknown group"):
            M.METHODS["DDS"].run(X, P, "lin_p10", {}, 0, S)


# ---------------------------------------------------------------------------
# Binarization
# ---------------------------------------------------------------------------
class TestBinarization:
    """Tests for the rules that turn library output into binary graphs."""

    def test_bcd_binarize_threshold_point3(self):
        """BCD Nets edges should be the entries with |W| strictly above 0.3."""
        rng = np.random.default_rng(1)
        W = rng.uniform(-0.29, 0.29, size=(S, P, P)).astype(np.float32)
        W[:, 0, 1] = 0.5
        W[:, 1, 2] = -0.31
        W[:5, 0, 2] = 0.3                   # exactly at the threshold: not an edge (strict >)
        A = bcd_fair.binarize_bcd(W)
        assert A[:, 0, 1].all() and A[:, 1, 2].all()
        assert not A[:, 0, 2].any() and not A[:, 2, 0].any()
        assert A.sum() == 2 * S
        assert np.all(np.diagonal(A, axis1=1, axis2=2) == 0)

    def test_dibs_resample_discards_cyclic(self):
        """DiBS resampling should drop cyclic particles together with their weights."""
        cyc = CHAIN.copy()
        cyc[2, 0] = 1
        gs = np.stack([CHAIN, cyc, CHAIN, cyc])
        A, info = dibs_fair.resample_acyclic(gs, None, S, np.random.default_rng(0))
        assert info["n_acyclic"] == 2 and (A == CHAIN).all()
        # DiBS+ weights: the cyclic particle's large weight must not leak in.
        A2, _ = dibs_fair.resample_acyclic(gs, np.array([0.0, 50.0, -1.0, 50.0]), S,
                                           np.random.default_rng(0))
        assert (A2 == CHAIN).all()
        with pytest.raises(RuntimeError):
            dibs_fair.resample_acyclic(np.stack([cyc, cyc]), None, S, np.random.default_rng(0))

    def test_dibs_mixture_weights_respected(self):
        """DiBS+ resampling should follow the particle weights."""
        other = np.zeros((P, P), int)
        other[0, 1] = 1
        gs = np.stack([CHAIN, other])
        A, info = dibs_fair.resample_acyclic(gs, np.log([0.9, 0.1]), 4000,
                                             np.random.default_rng(0))
        frac = np.mean([(a == CHAIN).all() for a in A])
        assert abs(frac - 0.9) < 0.03 and abs(info["weight_ess"] - 1 / (0.81 + 0.01)) < 1e-9

    def test_methodspec_rejects_weighted_output(self):
        """A method that returns non-binary samples should be rejected."""
        spec = M.MethodSpec("fake", "fake",
                            lambda X, p, g, c, s, S: (np.full((S, p, p), 0.7), "i_to_j", {}),
                            lambda g: {}, lambda g: [{}])
        with pytest.raises(ValueError):
            spec.run(X, P, "lin_p25", {}, 0, S)


# ---------------------------------------------------------------------------
# Conventions through fake libraries
# ---------------------------------------------------------------------------
class TestConventions:
    """Tests for the edge convention each adapter declares."""

    def test_bcd_convention(self, monkeypatch):
        """BCD Nets should return the chain as i -> j."""
        import case_4.baselines.bcd_runner as br

        def fake_fit_bcd(X_train, num_nodes, num_posterior_samples, **kw):
            W = np.zeros((num_posterior_samples, num_nodes, num_nodes), np.float32)
            W[:, 0, 1], W[:, 1, 2] = 0.6, -0.5        # BCD: W[i, j] != 0 means i -> j
            W[:, 2, 0] = 0.1                          # sub-threshold
            assert abs(kw["degree"] - 1.5) < 1e-12
            return W
        monkeypatch.setattr(br, "fit_bcd", fake_fit_bcd)
        A, conv, info = M.METHODS["BCD Nets"].run(X, P, "lin_p25", {}, 0, S)
        assert conv == "i_to_j" and info["wall_s"] >= 0
        _assert_perfect_chain(A, conv)

    def test_bayesdag_convention(self, monkeypatch):
        """BayesDAG should return the chain as i -> j and use the upstream settings."""
        class FakeModel:
            def __init__(self, p):
                self.p = np.zeros((10, p), np.float32)

            def get_adj_matrix(self, samples=100):
                A = np.zeros((samples, P, P))
                A[:, 0, 1] = A[:, 1, 2] = 1          # A[i, j] = 1: i -> j
                return A, np.ones(samples, bool)

        seen = {}

        def train_from_config_dict(X, *, model_type, model_config_dict, save_dir, adjacency,
                                   seed):
            seen.update(model_type=model_type, cfg=model_config_dict)
            return FakeModel(X.shape[1])

        class BayesDAGBase:
            def __init__(self, model_id, variables, save_dir, *, seed=0, lambda_sparse=1.0,
                         num_chains=10, sinkhorn_n_iter=3000, scale_noise=0.1,
                         scale_noise_p=1.0, norm_layers=False, res_connection=False,
                         model_type="nonlinear", sparse_init=False, input_perm=False,
                         VI_norm=False, hidden_size=128, num_hidden_layers=2,
                         activation="relu"):
                pass

        pkg = types.ModuleType("bayesdag_jax")
        pkg.train_from_config_dict = train_from_config_dict
        mod = types.ModuleType("bayesdag_jax.model")
        mod.BayesDAGBase = BayesDAGBase
        monkeypatch.setitem(sys.modules, "bayesdag_jax", pkg)
        monkeypatch.setitem(sys.modules, "bayesdag_jax.model", mod)
        A, conv, info = M.METHODS["BayesDAG"].run(X, P, "nl_p25", {}, 0, S)
        assert conv == "i_to_j"
        _assert_perfect_chain(A, conv)
        mh = seen["cfg"]["model_hyperparams"]
        assert seen["model_type"] == "bayesdag_nonlinear" and mh["lambda_sparse"] == 300.0
        assert mh["hidden_size"] == 64 and mh["num_hidden_layers"] == 1
        assert mh["activation"] == "leaky_relu"
        assert "alpha_sparse" in info["dropped_config_keys"] and "random_seed" not in mh
        assert seen["cfg"]["training_hyperparams"]["max_epochs"] == 800
        A, conv, _ = M.METHODS["BayesDAG"].run(X, P, "lin_p25", {}, 0, S)
        assert seen["model_type"] == "bayesdag_linear"
        assert "hidden_size" not in seen["cfg"]["model_hyperparams"]

    def test_svidag_convention(self, monkeypatch):
        """SVI-DAG should return the chain as j -> i and see the matched prior."""
        fake = types.ModuleType("case_2.svidag_runner")

        def run_svidag_synthetic(X_train_scaled, true_adj, node_names, scenario, cell_index,
                                 num_posterior_samples, num_iters, seed=0, verbose=True):
            assert not np.any(true_adj) and scenario == "noninformative"
            assert float(os.environ["SVIDAG_PRIOR_P0"]) == rho_for(P)
            A = np.zeros((num_posterior_samples, P, P), np.float32)
            A[:, 1, 0] = A[:, 2, 1] = 1.0              # Scorer convention: A[i, j] = 1 means j -> i
            return A, "j_to_i"

        fake.run_svidag_synthetic = run_svidag_synthetic
        monkeypatch.setitem(sys.modules, "case_2.svidag_runner", fake)
        A, conv, info = M.METHODS["SVI-DAG"].run(X, P, "lin_p25", {}, 0, S)
        assert conv == "j_to_i"
        _assert_perfect_chain(A, conv)

    def test_omen_and_bcnp_conventions(self, monkeypatch):
        """OMEN, its ablations and BCNP should return the chain as i -> j."""
        infer = types.ModuleType("omen.infer")

        def sample_posterior(X, ckpt, num_samples=1000, seed=0):
            G = np.zeros((num_samples, 5, 5), bool)    # padded width D = 5 > d
            G[:, 0, 1] = G[:, 1, 2] = True             # OMEN: G[i, j] = 1 means i -> j
            return G, {"variant": "amortized", "mean_logq": -1.0}
        infer.sample_posterior = sample_posterior
        monkeypatch.setitem(sys.modules, "omen.infer", infer)
        monkeypatch.setattr(amortized_fair, "checkpoint_for",
                            lambda m, g, path=None: "/fake/ckpt")
        for spec in (M.METHODS["OMEN"], M.get_method("omen_abl_pl")):
            A, conv, info = spec.run(X, P, "nl_p25", {}, 0, S)
            assert conv == "i_to_j"
            _assert_perfect_chain(A, conv)
            assert info["variant"] == "amortized" and info["rho"] == rho_for(P)
            assert info["checkpoint"] == "/fake/ckpt"

        import case_4.baselines.bcnp_wrapper as bw

        def fake_bcnp(X, d, num_posterior_samples=100, seed=0, **kw):
            A = np.zeros((num_posterior_samples, d, d), np.float32)
            A[:, 0, 1] = A[:, 1, 2] = 1
            return A, "i_to_j"
        monkeypatch.setattr(bw, "run", fake_bcnp)
        A, conv, _ = M.METHODS["BCNP"].run(X, P, "lin_p25", {}, 0, S)
        _assert_perfect_chain(A, conv)


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------
class TestCheckpoints:
    """Tests for the checkpoint table of the meta-learners."""

    def test_checkpoint_keys(self):
        """Groups should map to the keys of checkpoints.json."""
        assert amortized_fair.checkpoint_key("lin_p25") == "linear_25"
        assert amortized_fair.checkpoint_key("nl_p25") == "nonlinear_25"
        assert amortized_fair.checkpoint_key("sachs") == "sachs"

    def test_registered_checkpoints_resolve_under_the_workspace(self):
        """A registered checkpoint should resolve to a path inside the workspace."""
        ckpt = amortized_fair.checkpoint_for("omen", "lin_p25")
        assert ckpt.startswith("/") and ckpt.endswith("results/meta_train/omen_linear_p25")
        assert amortized_fair.checkpoint_for("omen", "sachs") == \
            amortized_fair.checkpoint_for("omen", "nl_p25")

    def test_pending_checkpoint_is_an_error(self):
        """A missing checkpoint should raise PendingCheckpoint."""
        with pytest.raises(amortized_fair.PendingCheckpoint):
            amortized_fair.checkpoint_for("omen_abl_pl", "nl_p25")
        with pytest.raises(amortized_fair.PendingCheckpoint):
            amortized_fair.checkpoint_for("no_such_method", "lin_p25")
