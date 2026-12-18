"""
Unit tests for the omen package

This module tests the core mathematical components of OMEN and the
user-facing interface of the trained models, including:
- Acyclicity of samples and agreement of sampled and teacher-forced densities
- Exactness and normalization of q(pi, G | X)
- Node and sample permutation (in/equi)variance, padding invariance
- The closed-form local score against a brute-force density
- Finite-difference gradients
- The simulator's order semantics and the frozen corpus seeds
- Ablation variants and the marginal training objective
- Exact enumeration for small d
- Checkpoint loading, data-file reading and the command line
- The released models (marked ``slow``: they load the 79 MB weight files;
  deselect with ``-m "not slow"``)

Author: Test Suite for OMEN
"""

import hashlib
import itertools
import json
import math
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import numpy as np
import jax
import jax.numpy as jnp
import jax.random as jrand
from flax import serialization
from scipy.special import logsumexp
from scipy.stats import multivariate_t

jax.config.update("jax_enable_x64", False)

from omen import infer, pretrained
from omen.model import OMEN, OMENConfig, parent_logits, sample_from_h
from omen.scores import NIGPrior, linear_local_score, log_order_modular_prior
from omen.simulator import (
    SimSpec,
    simulate,
    stable_seed,
    is_compatible,
    random_source_order,
    orient,
    skeleton_er,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Small network used by every test that does not load released weights
CFG = OMENConfig(width=32, num_heads=4, ff_width=64, enc_layers=2, dec_layers=2,
                 mix_components=3, key_width=8, dtype="float32", remat=False, attn_impl="xla")


# =============================================================================
# Helpers
# =============================================================================

def _model_and_params(D=3, N=20, seed=0):
    """Builds the small model, its parameters and one random dataset [1, N, D]."""
    model = OMEN(CFG)
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(1, N, D)).astype(np.float32)
    n_valid = np.array([N], np.int32)
    d_valid = np.array([D], np.int32)
    order = np.arange(D, dtype=np.int32)[None]
    graph = np.zeros((1, D, D), bool)
    params = model.init(jrand.PRNGKey(seed), x, n_valid, d_valid, order, graph)
    return model, params, x, n_valid, d_valid


def _all_pairs(D):
    """Yields every (order [D], graph [D, D]) with the graph compatible with the order."""
    for perm in itertools.permutations(range(D)):
        pairs = [(perm[s], perm[t]) for t in range(D) for s in range(t)]
        for bits in itertools.product([0, 1], repeat=len(pairs)):
            G = np.zeros((D, D), bool)
            for b, (i, j) in zip(bits, pairs):
                G[i, j] = bool(b)
            yield np.array(perm, np.int32), G


def _is_acyclic(G):
    """True if the adjacency is nilpotent, i.e. the graph has no directed cycle."""
    d = G.shape[0]
    return not np.any(np.linalg.matrix_power(G.astype(np.int64), d))


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def tiny_checkpoint(tmp_path):
    """Checkpoint directory of the small model with random weights (4 nodes)."""
    model, params, _, _, _ = _model_and_params(D=4, N=20)
    ckpt_dir = tmp_path / "tiny_ckpt"
    ckpt_dir.mkdir()
    config = {"omen": asdict(CFG), "train": {"no_standardize": False}}
    (ckpt_dir / "config.json").write_text(json.dumps(config, indent=2))
    (ckpt_dir / "final.msgpack").write_bytes(serialization.to_bytes({"params": params}))
    return ckpt_dir


@pytest.fixture
def small_table():
    """Random data table [30, 4] float32."""
    return np.random.default_rng(0).normal(size=(30, 4)).astype(np.float32)


# =============================================================================
# Sampling
# =============================================================================

class TestSampling:
    """Tests for ancestral sampling (sample_from_h)."""

    def test_samples_are_acyclic_and_compatible(self):
        """Sampled graphs should be acyclic and compatible with their orders."""
        model, params, x, n_valid, d_valid = _model_and_params(D=6, N=30)
        h = model.apply(params, x, n_valid, d_valid, method=OMEN.encode)

        orders, graphs, _ = sample_from_h(model, params, h, d_valid[0], jrand.PRNGKey(1), 200)
        orders, graphs = np.asarray(orders), np.asarray(graphs)

        for order, G in zip(orders, graphs):
            assert sorted(order.tolist()) == list(range(6))
            assert is_compatible(G, order)
            # Strict acyclicity: nilpotent adjacency
            assert not np.any(np.linalg.matrix_power(G.astype(np.int64), 6))

    def test_sampled_logq_matches_teacher_forced(self):
        """The log-density returned by the sampler should equal the teacher-forced one."""
        D = 5
        model, params, x, n_valid, d_valid = _model_and_params(D=D, N=25)
        h = model.apply(params, x, n_valid, d_valid, method=OMEN.encode)

        orders, graphs, logq = sample_from_h(model, params, h, d_valid[0], jrand.PRNGKey(3), 64)
        B = orders.shape[0]
        log_prob = model.apply(params, np.repeat(x, B, 0), np.repeat(n_valid, B),
                               np.repeat(d_valid, B), np.asarray(orders), np.asarray(graphs))

        np.testing.assert_allclose(np.asarray(log_prob), np.asarray(logq), rtol=1e-4, atol=1e-4)


# =============================================================================
# Density
# =============================================================================

class TestDensity:
    """Tests for the teacher-forced density q(pi, G | X)."""

    def test_density_normalizes_over_all_orders_and_graphs(self):
        """q(pi, G | X) should sum to one over all compatible (pi, G) pairs."""
        D = 3
        model, params, x, n_valid, d_valid = _model_and_params(D=D)
        pairs = list(_all_pairs(D))
        O = np.stack([p[0] for p in pairs])
        G = np.stack([p[1] for p in pairs])
        B = len(pairs)

        log_prob = model.apply(params, np.repeat(x, B, 0), np.repeat(n_valid, B),
                               np.repeat(d_valid, B), O, G)
        total = float(logsumexp(np.asarray(log_prob, np.float64)))

        assert abs(total) < 1e-4, total

    def test_node_permutation_equivariance_and_sample_invariance(self):
        """The density should be equivariant to node relabeling and invariant to row order."""
        D, N = 5, 25
        model, params, x, n_valid, d_valid = _model_and_params(D=D, N=N)
        rng = np.random.default_rng(7)
        O, G = next(itertools.islice(_all_pairs(D), 1000, None))
        sigma = rng.permutation(D)                     # new label of old node v is sigma[v]
        inv = np.argsort(sigma)
        x_perm = x[:, :, inv]                          # column sigma[v] holds old node v
        O_perm = sigma[O]
        G_perm = np.zeros_like(G)
        G_perm[np.ix_(sigma, sigma)] = G

        log_prob = model.apply(params, x, n_valid, d_valid, O[None], G[None])
        log_prob_perm = model.apply(params, x_perm, n_valid, d_valid,
                                    O_perm[None].astype(np.int32), G_perm[None])
        x_rows = x[:, rng.permutation(N)]
        log_prob_rows = model.apply(params, x_rows, n_valid, d_valid, O[None], G[None])

        np.testing.assert_allclose(np.asarray(log_prob), np.asarray(log_prob_perm),
                                   rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(np.asarray(log_prob), np.asarray(log_prob_rows),
                                   rtol=1e-4, atol=1e-4)

    def test_padding_invariance(self):
        """Padding rows and nodes should not change the density."""
        D, N = 4, 20
        model, params, x, n_valid, d_valid = _model_and_params(D=D, N=N)
        O, G = next(itertools.islice(_all_pairs(D), 500, None))
        x_pad = np.zeros((1, N + 12, D + 3), np.float32)
        x_pad[:, :N, :D] = x
        O_pad = np.concatenate([O, np.arange(D, D + 3)]).astype(np.int32)
        G_pad = np.zeros((D + 3, D + 3), bool)
        G_pad[:D, :D] = G

        log_prob = model.apply(params, x, n_valid, d_valid, O[None], G[None])
        log_prob_pad = model.apply(params, x_pad, n_valid, d_valid, O_pad[None], G_pad[None])

        np.testing.assert_allclose(np.asarray(log_prob), np.asarray(log_prob_pad),
                                   rtol=1e-4, atol=1e-4)

    def test_gradient_matches_finite_differences(self):
        """The gradient of the loss should match a central finite difference."""
        D, N = 4, 15
        model = OMEN(CFG)
        rng = np.random.default_rng(2)
        x = rng.normal(size=(2, N, D)).astype(np.float32)
        n_valid = np.array([N, N - 3], np.int32)
        d_valid = np.array([D, D], np.int32)
        O = np.stack([rng.permutation(D) for _ in range(2)]).astype(np.int32)
        G = np.zeros((2, D, D), bool)
        for b in range(2):
            G[b] = orient(skeleton_er(D, 3, rng), O[b]).astype(bool)
        params = model.init(jrand.PRNGKey(0), x, n_valid, d_valid, O, G)

        def loss(p):
            return -jnp.mean(model.apply(p, x, n_valid, d_valid, O, G))

        # Directional derivative along a random unit direction
        grads = jax.grad(loss)(params)
        direction = jax.tree_util.tree_map(
            lambda a: jnp.asarray(rng.normal(size=a.shape), a.dtype), params)
        norm = jnp.sqrt(sum(jnp.sum(d ** 2) for d in jax.tree_util.tree_leaves(direction)))
        direction = jax.tree_util.tree_map(lambda d: d / norm, direction)
        analytic = sum(jnp.sum(a * b) for a, b in zip(jax.tree_util.tree_leaves(grads),
                                                      jax.tree_util.tree_leaves(direction)))
        eps = 1e-2
        plus = jax.tree_util.tree_map(lambda p, d: p + eps * d, params, direction)
        minus = jax.tree_util.tree_map(lambda p, d: p - eps * d, params, direction)
        numeric = (loss(plus) - loss(minus)) / (2 * eps)

        assert abs(float(analytic) - float(numeric)) < 2e-2 * max(1.0, abs(float(numeric))), \
            (analytic, numeric)


# =============================================================================
# Local Scores
# =============================================================================

class TestLinearLocalScore:
    """Tests for linear_local_score function."""

    def test_matches_multivariate_t(self):
        """The NIG marginal likelihood should equal the multivariate Student-t density."""
        rng = np.random.default_rng(0)
        n, D = 30, 4
        X = rng.normal(size=(n, D))
        X[:, 3] += 0.8 * X[:, 0] - 0.5 * X[:, 1]
        prior = NIGPrior(tau2=0.7, a0=2.0, b0=1.5)
        C = jnp.asarray(X.T @ X, jnp.float32)

        for pa in [(), (0,), (0, 1), (0, 1, 2)]:
            mask = np.zeros(D, bool)
            mask[list(pa)] = True
            got = float(linear_local_score(C, float(n), 3, jnp.asarray(mask), prior))
            X_pa = X[:, list(pa)]
            cov = (prior.b0 / prior.a0) * (np.eye(n) + prior.tau2 * X_pa @ X_pa.T)
            ref = multivariate_t(loc=np.zeros(n), shape=cov, df=2 * prior.a0).logpdf(X[:, 3])

            assert abs(got - ref) < 2e-3 * max(1, abs(ref)), (pa, got, ref)


# =============================================================================
# Simulator and Corpus Seeds
# =============================================================================

class TestSimulator:
    """Tests for the simulator and its order utilities."""

    def test_simulated_order_is_compatible(self):
        """Simulated graphs should respect the latent order, edge range and scaling."""
        spec = SimSpec(p=6, m_min=5, m_max=8, mechanism="nonlinear", n=50)

        for seed in range(5):
            X, G, O = simulate(spec, seed=seed)

            assert is_compatible(G, O)
            assert 5 <= G.sum() <= 8
            np.testing.assert_allclose(X.mean(0), 0, atol=1e-5)

    def test_source_order_density_sums_to_one(self):
        """r(pi | G) should sum to one over the linear extensions of a small graph."""
        rng = np.random.default_rng(0)
        G = np.zeros((4, 4), np.int8)
        G[0, 2] = G[1, 2] = G[2, 3] = 1
        extensions = [p for p in itertools.permutations(range(4))
                      if is_compatible(G, np.array(p))]

        seen = {}
        for _ in range(4000):
            order, logr = random_source_order(G, rng)
            seen[tuple(order)] = logr

        assert set(seen) == set(extensions)
        assert abs(sum(math.exp(v) for v in seen.values()) - 1.0) < 1e-9

    def test_corpus_seed_is_frozen(self):
        """The corpus seed of a dataset should keep its pinned value."""
        from omen.corpus import CORPUS_SEED_NAMESPACE

        seed = stable_seed(CORPUS_SEED_NAMESPACE, "linear_p25", "train", 0, 0)

        # Seed of the first training dataset of the paper's linear corpus.  A
        # change of the namespace or of stable_seed changes every corpus.
        assert seed == 4111563742784214445

    def test_corpus_rows_are_reproducible_from_seeds(self):
        """The meta-training corpus should be regenerable from (spec, seed namespace)."""
        import sys
        import h5py
        from omen.corpus import CORPUS_SEED_NAMESPACE
        sys.path.insert(0, str(PROJECT_ROOT / "paper_results_reproduce"))
        from paths import SCRATCH
        root = SCRATCH / "corpora/linear_p25_pilot"
        if not (root / "train/shard_0000.hdf5").exists():
            pytest.skip("pilot corpus not present")
        manifest = json.loads((root / "manifest.json").read_text())
        spec = SimSpec(**{k: (tuple(v) if isinstance(v, list) else v)
                          for k, v in manifest["spec"].items()})

        with h5py.File(root / "train/shard_0001.hdf5", "r") as f:
            for i in (0, 17):
                X, G, O = simulate(
                    spec, stable_seed(CORPUS_SEED_NAMESPACE, "linear_p25_pilot", "train", 1, i))
                # The SEM's float32 products go through the CPU's BLAS kernel, so on
                # another CPU type a few values differ by one float32 rounding step
                # (about 5e-7); a wrong seed differs by O(1).
                np.testing.assert_allclose(f["data"][i], X, rtol=0, atol=1e-5)
                np.testing.assert_array_equal(f["label"][i].astype(np.int8), G)
                np.testing.assert_array_equal(f["order"][i], O)


# =============================================================================
# Ablations
# =============================================================================

class TestAblationVariants:
    """Tests for the architectural ablation switches of OMENConfig."""

    @pytest.mark.parametrize("flags", [
        dict(order_conditional=False),
        dict(parent_conditional=False),
        dict(order_conditional=False, parent_conditional=False, mix_components=1),
        dict(mix_components=1),
    ])
    def test_ablation_variants_normalize(self, flags):
        """Every ablated model should still define an exact, normalized density."""
        cfg = replace(CFG, **flags)
        model = OMEN(cfg)
        D, N = 3, 12
        rng = np.random.default_rng(4)
        x = rng.normal(size=(1, N, D)).astype(np.float32)
        n_valid, d_valid = np.array([N], np.int32), np.array([D], np.int32)
        params = model.init(jrand.PRNGKey(1), x, n_valid, d_valid,
                            np.arange(D, dtype=np.int32)[None], np.zeros((1, D, D), bool))
        pairs = list(_all_pairs(D))
        O = np.stack([p[0] for p in pairs])
        G = np.stack([p[1] for p in pairs])
        B = len(pairs)

        # The density sums to one over all (order, graph) pairs
        log_prob = np.asarray(
            model.apply(params, np.repeat(x, B, 0), np.repeat(n_valid, B),
                        np.repeat(d_valid, B), O, G), np.float64)
        assert abs(logsumexp(log_prob)) < 1e-4

        # Sampled and teacher-forced log-densities agree
        h = model.apply(params, x, n_valid, d_valid, method=OMEN.encode)
        orders, graphs, logq = sample_from_h(model, params, h, D, jrand.PRNGKey(2), 32)
        log_prob_samples = model.apply(
            params, np.repeat(x, 32, 0), np.repeat(n_valid, 32), np.repeat(d_valid, 32),
            np.asarray(orders), np.asarray(graphs))
        np.testing.assert_allclose(np.asarray(log_prob_samples), np.asarray(logq),
                                   rtol=1e-4, atol=1e-4)

        if not flags.get("parent_conditional", True):
            # Pair logits must be symmetric and prefix independent: compare two prefixes.
            h_two = jnp.broadcast_to(h, (2, D, h.shape[-1]))
            placed = jnp.array([[True, False, False], [True, True, False]])
            _, qk, kk, _, bias = model.apply(params, h_two, placed, jnp.array([D, D]),
                                             method=OMEN.step)
            logits_child2 = parent_logits(qk, kk, bias, jnp.array([2, 2]))
            np.testing.assert_allclose(np.asarray(logits_child2[0]),
                                       np.asarray(logits_child2[1]), atol=1e-5)
            logits_child0 = parent_logits(qk, kk, bias, jnp.array([0, 0]))
            np.testing.assert_allclose(np.asarray(logits_child2[0, 0]),
                                       np.asarray(logits_child0[0, 2]), atol=1e-5)


class TestMarginalAblation:
    """Tests for the marginal training objective (omen.ablations)."""

    def test_marginal_loss_and_edge_probabilities(self):
        """The marginal loss should be finite and edge probabilities should respect orders."""
        from omen.ablations import marginal_loss, _sample_orders, _edge_probs_and_logq
        D, N = 4, 16
        model, params, x, n_valid, d_valid = _model_and_params(D=D, N=N)
        rng = np.random.default_rng(5)
        O = rng.permutation(D).astype(np.int32)
        G = orient(skeleton_er(D, 3, rng), O).astype(bool)
        batch = dict(x=np.repeat(x, 2, 0), n_valid=np.repeat(n_valid, 2),
                     d_valid=np.repeat(d_valid, 2), graph=np.repeat(G[None], 2, 0),
                     order=np.repeat(O[None], 2, 0))

        def loss(p):
            return marginal_loss(p, model, batch, jrand.PRNGKey(0), 4)

        (value, edge), grads = jax.value_and_grad(loss, has_aux=True)(params)

        assert np.isfinite(float(value)) and np.isfinite(float(edge))
        assert all(np.all(np.isfinite(np.asarray(g))) for g in jax.tree_util.tree_leaves(grads))

        h = model.apply(params, x, n_valid, d_valid, method=OMEN.encode)
        orders = _sample_orders(model, params, h, D, jrand.PRNGKey(1), 6)
        P, logq = _edge_probs_and_logq(model, params, h, D, orders)
        P = np.asarray(P)
        orders = np.asarray(orders)

        for s in range(6):
            rank = np.argsort(orders[s])
            later = rank[:, None] >= rank[None, :]      # i not before j -> P(i -> j) must be 0
            assert np.all(P[s][later] == 0.0)
            assert np.all((P[s] >= 0) & (P[s] <= 1))
        # Order log-probabilities are log-probabilities
        assert np.all(np.isfinite(np.asarray(logq))) and np.all(np.asarray(logq) <= 0)


# =============================================================================
# Exact Enumeration
# =============================================================================

class TestExactEnumeration:
    """Tests for omen.exact (enumeration of DAGs and exact posteriors)."""

    def test_counts_and_normalization(self):
        """DAG and equivalence-class counts should be right and posteriors normalized."""
        from omen.exact import all_dags, exact_log_posterior, omen_log_marginal, mec_ids

        dags3, ext3 = all_dags(3)
        assert len(dags3) == 25 and ext3.sum() == 6 * 8
        dags4, _ = all_dags(4)
        assert len(dags4) == 543
        # 3-node DAGs fall into 11 Markov equivalence classes
        assert len(set(mec_ids(3))) == 11

        spec = SimSpec(p=3, m_min=0, m_max=0, mechanism="nig", graph="er_bern", rho=0.4,
                       n=30, standardize=False)
        X, G, O = simulate(spec, seed=3)
        log_post = exact_log_posterior(X, 0.4)
        assert abs(logsumexp(log_post)) < 1e-9

        model, params, _, n_valid, d_valid = _model_and_params(D=3, N=30)
        logq = omen_log_marginal(model, params, X)
        assert abs(logsumexp(logq)) < 1e-4

    def test_exact_posterior_matches_order_sum_brute_force(self):
        """The exact posterior should equal a brute-force sum over orders."""
        from omen.exact import exact_log_posterior, dag_index
        D = 3
        spec = SimSpec(p=D, m_min=0, m_max=0, mechanism="nig", graph="er_bern", rho=0.4,
                       n=25, standardize=False)
        X, _, _ = simulate(spec, seed=8)
        C = jnp.asarray(X.T @ X, jnp.float32)
        prior = NIGPrior(tau2=1.0, a0=3.0, b0=2.0)
        idx = dag_index(D)

        log_post = exact_log_posterior(X, 0.4)
        brute = np.full(len(idx), -np.inf)
        for O, G in _all_pairs(D):
            total = -math.lgamma(D + 1)
            for t, v in enumerate(O):
                pa = np.zeros(D, bool)
                pa[np.where(G[:, v])[0]] = True
                total += float(log_order_modular_prior(pa.sum(), t, 0.4)) \
                    + float(linear_local_score(C, 25.0, int(v), jnp.asarray(pa), prior))
            k = idx[np.packbits(G.reshape(-1)).tobytes()]
            brute[k] = np.logaddexp(brute[k], total)
        brute -= logsumexp(brute)

        np.testing.assert_allclose(log_post, brute, atol=1e-4)


# =============================================================================
# Checkpoint Loading and Posterior Sampling
# =============================================================================

class TestSamplePosterior:
    """Tests for infer.load and infer.sample_posterior on a small checkpoint."""

    def test_returns_acyclic_graphs_and_info(self, tiny_checkpoint, small_table):
        """Should return bool graphs [S, d, d] and the two info keys."""
        graphs, info = infer.sample_posterior(small_table, tiny_checkpoint, num_samples=16,
                                              seed=0)

        assert graphs.shape == (16, 4, 4)
        assert graphs.dtype == bool
        assert all(_is_acyclic(G) for G in graphs)
        assert set(info) == {"variant", "mean_logq"}
        assert info["variant"] == "amortized"
        assert np.isfinite(info["mean_logq"])

    def test_same_seed_gives_same_graphs(self, tiny_checkpoint, small_table):
        """Sampling should be deterministic in the seed."""
        graphs_a, info_a = infer.sample_posterior(small_table, tiny_checkpoint, 16, seed=3)
        graphs_b, info_b = infer.sample_posterior(small_table, tiny_checkpoint, 16, seed=3)

        np.testing.assert_array_equal(graphs_a, graphs_b)
        assert info_a["mean_logq"] == info_b["mean_logq"]

    def test_load_rejects_config_without_omen_entry(self, tiny_checkpoint):
        """Loading should fail clearly when config.json lacks the "omen" entry."""
        config = json.loads((tiny_checkpoint / "config.json").read_text())
        config["model"] = config.pop("omen")
        (tiny_checkpoint / "config.json").write_text(json.dumps(config))

        with pytest.raises(ValueError, match="omen"):
            infer.load(str(tiny_checkpoint))

    def test_checkpoint_dir_rejects_unknown_model(self):
        """An unknown model name should raise a ValueError that lists the options."""
        with pytest.raises(ValueError, match="Unknown model"):
            pretrained.checkpoint_dir("no_such_model")

    def test_checkpoint_dir_accepts_directory(self, tiny_checkpoint):
        """A directory with a config.json should be used as the checkpoint."""
        assert pretrained.checkpoint_dir(str(tiny_checkpoint)) == tiny_checkpoint


# =============================================================================
# Data Files and Validation
# =============================================================================

class TestLoadData:
    """Tests for pretrained.load_data and pretrained.validate_data."""

    def test_csv_with_header(self, tmp_path):
        """A header line should be detected and returned as variable names."""
        path = tmp_path / "data.csv"
        path.write_text("a,b,c\n1,2,3\n4,5,6.5\n")

        X, names = pretrained.load_data(path)

        assert names == ["a", "b", "c"]
        assert X.dtype == np.float32
        np.testing.assert_array_equal(X, [[1, 2, 3], [4, 5, 6.5]])

    def test_csv_without_header(self, tmp_path):
        """An all-numeric first line should be read as data."""
        path = tmp_path / "data.csv"
        path.write_text("1,2\n3,4\n5,6\n")

        X, names = pretrained.load_data(path)

        assert names is None
        assert X.shape == (3, 2)

    def test_header_mode_can_be_forced(self, tmp_path):
        """header='yes' should take numeric names; header='no' should reject names."""
        path = tmp_path / "data.csv"
        path.write_text("1,2\n3,4\n5,6\n")

        X, names = pretrained.load_data(path, header="yes")

        assert names == ["1", "2"]
        assert X.shape == (2, 2)
        named = tmp_path / "named.csv"
        named.write_text("a,b\n1,2\n3,4\n")
        with pytest.raises(ValueError, match="line 1"):
            pretrained.load_data(named, header="no")

    def test_tab_and_whitespace_separated(self, tmp_path):
        """Tab- and whitespace-separated tables should be read, comments skipped."""
        tsv = tmp_path / "data.tsv"
        tsv.write_text("x\ty\n1\t2\n3\t4\n")
        txt = tmp_path / "data.txt"
        txt.write_text("# comment\n1.0 2.0\n\n3.0   4.0\n")

        X_tsv, names_tsv = pretrained.load_data(tsv)
        X_txt, names_txt = pretrained.load_data(txt)

        assert names_tsv == ["x", "y"] and names_txt is None
        np.testing.assert_array_equal(X_tsv, X_txt)

    def test_npy(self, tmp_path, small_table):
        """A .npy array should be loaded without names."""
        path = tmp_path / "data.npy"
        np.save(path, small_table)

        X, names = pretrained.load_data(path)

        assert names is None
        np.testing.assert_array_equal(X, small_table)

    def test_non_numeric_cell_is_reported_with_position(self, tmp_path):
        """A non-numeric cell should raise a ValueError naming line and column."""
        path = tmp_path / "data.csv"
        path.write_text("a,b\n1,2\n3,oops\n")

        with pytest.raises(ValueError, match=r"line 3, column 2 \(b\).*'oops'"):
            pretrained.load_data(path)

    def test_missing_value_is_reported(self, tmp_path):
        """An empty cell should raise a ValueError that says a value is missing."""
        path = tmp_path / "data.csv"
        path.write_text("a,b\n1,2\n3,\n")

        with pytest.raises(ValueError, match="missing value"):
            pretrained.load_data(path)

    def test_ragged_row_is_reported(self, tmp_path):
        """A row with the wrong number of fields should raise a ValueError."""
        path = tmp_path / "data.csv"
        path.write_text("1,2,3\n4,5\n")

        with pytest.raises(ValueError, match="line 2: 2 fields, expected 3"):
            pretrained.load_data(path)

    def test_nan_is_rejected(self, tmp_path):
        """NaN entries should raise a ValueError that names the line and column."""
        path = tmp_path / "data.csv"
        path.write_text("1,2\n3,nan\n5,6\n")

        with pytest.raises(ValueError, match="line 2, column 2: NaN or infinite"):
            pretrained.load_data(path)

    def test_nan_under_a_header_names_the_file_line(self, tmp_path):
        """A NaN cell below a header should be reported by file line and column name."""
        path = tmp_path / "data.csv"
        path.write_text("a,b,c\n1,2,3\n4,nan,6\n7,8,9\n")

        with pytest.raises(ValueError, match=r"line 3, column 2 \(b\): NaN or infinite"):
            pretrained.load_data(path)

    def test_nan_in_npy_is_reported_by_row_and_column(self, tmp_path):
        """A NaN in a .npy array should raise a ValueError with the 0-based position."""
        path = tmp_path / "data.npy"
        np.save(path, np.array([[1.0, 2.0], [3.0, np.nan], [5.0, 6.0]]))

        with pytest.raises(ValueError, match="NaN or infinite.*row 1, column 1"):
            pretrained.load_data(path)

    def test_missing_and_empty_files(self, tmp_path):
        """A missing file should raise FileNotFoundError, an empty one ValueError."""
        empty = tmp_path / "empty.csv"
        empty.write_text("\n")

        with pytest.raises(FileNotFoundError, match="not found"):
            pretrained.load_data(tmp_path / "absent.csv")
        with pytest.raises(ValueError, match="no data"):
            pretrained.load_data(empty)

    def test_validate_data_shape_errors(self):
        """Arrays that are not [n >= 2, d >= 2] should be rejected."""
        with pytest.raises(ValueError, match="2-D"):
            pretrained.validate_data(np.zeros(5))
        with pytest.raises(ValueError, match="at least 2 variables"):
            pretrained.validate_data(np.zeros((5, 1)))
        with pytest.raises(ValueError, match="at least 2 observations"):
            pretrained.validate_data(np.zeros((1, 5)))
        with pytest.raises(ValueError, match="infinite"):
            pretrained.validate_data(np.array([[0.0, np.inf], [1.0, 2.0]]))
        with pytest.raises(ValueError, match="numeric"):
            pretrained.validate_data([["a", "b"], ["c", "d"]])

    def test_sample_validates_its_input(self):
        """pretrained.sample should reject bad input before touching a model."""
        with pytest.raises(ValueError, match="2-D"):
            pretrained.sample(np.zeros(4))
        with pytest.raises(ValueError, match="NaN"):
            pretrained.sample(np.full((5, 3), np.nan))


# =============================================================================
# Command Line
# =============================================================================

class TestCommandLine:
    """Tests for the command line (pretrained.main, also python main.py)."""

    def test_writes_graphs_probabilities_and_summary(self, tmp_path, tiny_checkpoint,
                                                     small_table, capsys):
        """A run should write the three output files with consistent contents."""
        data = tmp_path / "data.csv"
        np.savetxt(data, small_table, delimiter=",", header="w,x,y,z", comments="")
        out = tmp_path / "results"

        status = pretrained.main(["--data", str(data), "--model", str(tiny_checkpoint),
                                  "--num-samples", "16", "--seed", "0", "--out", str(out)])

        assert status == 0
        graphs = np.load(out / "graphs.npy")
        assert graphs.shape == (16, 4, 4) and graphs.dtype == np.uint8
        assert all(_is_acyclic(G) for G in graphs)
        # Edge probabilities carry the variable names and equal the sample mean
        lines = (out / "edge_probabilities.csv").read_text().splitlines()
        assert lines[0] == ",w,x,y,z"
        assert [line.split(",")[0] for line in lines[1:]] == ["w", "x", "y", "z"]
        probs = np.array([[float(v) for v in line.split(",")[1:]] for line in lines[1:]])
        np.testing.assert_allclose(probs, graphs.mean(0), atol=1e-6)
        summary = json.loads((out / "summary.json").read_text())
        assert summary["num_observations"] == 30 and summary["num_variables"] == 4
        assert summary["variables"] == ["w", "x", "y", "z"]
        assert summary["num_samples"] == 16 and summary["seed"] == 0
        assert summary["mean_num_edges"] == pytest.approx(graphs.sum((1, 2)).mean())
        assert "OMEN posterior samples" in capsys.readouterr().out

    def test_npy_input_gives_bare_matrix(self, tmp_path, tiny_checkpoint, small_table):
        """Without variable names the probability file should be a bare [d, d] matrix."""
        data = tmp_path / "data.npy"
        np.save(data, small_table)
        out = tmp_path / "results"

        status = pretrained.main(["--data", str(data), "--model", str(tiny_checkpoint),
                                  "--num-samples", "8", "--out", str(out)])

        assert status == 0
        probs = np.loadtxt(out / "edge_probabilities.csv", delimiter=",")
        assert probs.shape == (4, 4)
        assert json.loads((out / "summary.json").read_text())["variables"] is None

    def test_constant_column_without_header_is_listed(self, tmp_path, tiny_checkpoint,
                                                      small_table):
        """A constant column of a headerless file should be listed by its index."""
        table = np.array(small_table, dtype=np.float64)
        table[:, 2] = 3.0
        data = tmp_path / "data.csv"
        np.savetxt(data, table, delimiter=",")
        out = tmp_path / "results"

        status = pretrained.main(["--data", str(data), "--model", str(tiny_checkpoint),
                                  "--num-samples", "8", "--out", str(out)])

        assert status == 0
        summary = json.loads((out / "summary.json").read_text())
        assert summary["variables"] is None
        assert summary["constant_variables"] == [2]

    def test_invalid_input_returns_error_status(self, tmp_path, capsys):
        """Bad data or an unknown model should print an error and return 2."""
        data = tmp_path / "data.csv"
        data.write_text("a,b\n1,x\n")
        good = tmp_path / "good.csv"
        good.write_text("1,2\n3,4\n5,6\n")

        status_data = pretrained.main(["--data", str(data), "--out", str(tmp_path / "o1")])
        err_data = capsys.readouterr().err
        status_model = pretrained.main(["--data", str(good), "--model", "no_such_model",
                                        "--out", str(tmp_path / "o2")])
        err_model = capsys.readouterr().err

        assert status_data == 2 and "error:" in err_data and "line 2" in err_data
        assert status_model == 2 and "Unknown model" in err_model
        assert not (tmp_path / "o1").exists() and not (tmp_path / "o2").exists()


# =============================================================================
# Released Models
# =============================================================================

class TestReleasedModels:
    """Tests for the released checkpoints in checkpoints/ (slow: 79 MB each)."""

    def test_config_uses_omen_key(self):
        """Each released config.json should hold the "omen" and "train" entries."""
        for name in pretrained.MODELS:
            config = json.loads((PROJECT_ROOT / "checkpoints" / name / "config.json").read_text())

            assert set(config) == {"omen", "train"}
            OMENConfig(**config["omen"])

    @pytest.mark.slow
    def test_checksums_match(self):
        """Every file listed in checkpoints/SHA256SUMS should have the listed hash."""
        root = PROJECT_ROOT / "checkpoints"
        entries = [line.split() for line in (root / "SHA256SUMS").read_text().splitlines()]

        assert len(entries) == 8
        for expected, relative in entries:
            assert hashlib.sha256((root / relative).read_bytes()).hexdigest() == expected, \
                relative

    @pytest.mark.slow
    @pytest.mark.parametrize("name", ["linear_p25", "nonlinear_p25"])
    def test_sample_on_tiny_dataset(self, name):
        """pretrained.sample should return acyclic uint8 graphs, reproducibly."""
        X = np.random.default_rng(1).normal(size=(40, 5)).astype(np.float32)
        X[:, 1] += 0.9 * X[:, 0]

        graphs, info = pretrained.sample(X, model=name, num_samples=8, seed=0)
        graphs_again, info_again = pretrained.sample(X, model=name, num_samples=8, seed=0)

        assert graphs.shape == (8, 5, 5) and graphs.dtype == np.uint8
        assert all(_is_acyclic(G) for G in graphs)
        assert set(info) == {"variant", "mean_logq", "checkpoint", "n", "d"}
        assert (info["n"], info["d"]) == (40, 5)
        np.testing.assert_array_equal(graphs, graphs_again)
        assert info["mean_logq"] == info_again["mean_logq"]
        probs = pretrained.edge_probabilities(graphs)
        assert probs.shape == (5, 5) and np.all(np.diag(probs) == 0)
