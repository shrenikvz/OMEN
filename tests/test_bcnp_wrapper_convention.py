"""
Unit tests for paper_results_reproduce/case_4/baselines/bcnp_wrapper.py

- A sampler that returns the chain 0 -> 1 -> 2 in BCNP's i -> j layout comes
  out of ``common.normalise_convention`` in the scorer's j -> i layout
  (no PyTorch and no trained model needed)
- Padding below the trained width is allowed; a wider dataset is refused
- A sampler output of the wrong shape is an error
- ``bcnp/check_generator_convention.py`` passes in the BCNP interpreter
  (slow: imports TensorFlow and PyTorch, run it on a compute node; skipped
  when the BCNP environment is absent)

Author: Test Suite for OMEN
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPRO = Path(__file__).resolve().parent.parent / "paper_results_reproduce"
CASE4 = REPRO / "case_4"
for p in (str(CASE4), str(CASE4 / "baselines"), str(REPRO / "bcnp")):
    if p not in sys.path:
        sys.path.insert(0, p)

import bcnp_wrapper  # noqa: E402
import common  # noqa: E402  (case_4/common.py)
import bcnp_paths  # noqa: E402

CHAIN_I_TO_J = np.zeros((3, 3), dtype=np.uint8)
CHAIN_I_TO_J[0, 1] = 1   # 0 -> 1
CHAIN_I_TO_J[1, 2] = 1   # 1 -> 2


@pytest.fixture
def fake_ckpt(tmp_path):
    """Returns a factory of checkpoint directories that hold only a config.json."""
    def make(num_nodes):
        d = tmp_path / f"ckpt_{num_nodes}"
        d.mkdir()
        (d / "config.json").write_text(
            json.dumps({"num_nodes": num_nodes, "module": "probabilistic"}))
        return d
    return make


def _fake_sampler(G):
    """Returns a sampler that repeats ``G`` and the dict that records its call."""
    calls = {}

    def sampler(X, checkpoint_dir, num_samples, seed, epoch, device, timeout, verbose):
        calls.update(n=X.shape[0], d=X.shape[1], S=num_samples, ckpt=checkpoint_dir)
        return np.repeat(G[None], num_samples, axis=0)
    return sampler, calls


class TestWrapperConvention:
    """Tests for bcnp_wrapper.run with a fake sampler."""

    def test_chain_i_to_j_becomes_j_to_i(self, monkeypatch, fake_ckpt):
        """A chain in i -> j layout should become j -> i after normalisation."""
        sampler, calls = _fake_sampler(CHAIN_I_TO_J)
        monkeypatch.setattr(bcnp_wrapper, "_call_bcnp_sampler", sampler)
        X = np.random.default_rng(0).standard_normal((50, 3))
        A, conv = bcnp_wrapper.run(X, num_nodes=3, num_posterior_samples=5,
                                   checkpoint_dir=fake_ckpt(3))
        assert conv == "i_to_j"
        assert A.shape == (5, 3, 3) and A.dtype == np.float32
        B = common.normalise_convention(A, conv)
        expected = np.zeros((3, 3))
        expected[1, 0] = 1   # Scorer convention: A[i, j] = 1 means j -> i, so 0 -> 1 is A[1, 0]
        expected[2, 1] = 1   # 1 -> 2 is A[2, 1]
        for s in range(5):
            np.testing.assert_array_equal(B[s], expected)
        assert (calls["n"], calls["d"], calls["S"]) == (50, 3, 5)


    def test_padding_allowed_when_d_below_trained_width(self, monkeypatch, fake_ckpt):
        """A dataset narrower than the trained width should be accepted."""
        sampler, calls = _fake_sampler(CHAIN_I_TO_J)
        monkeypatch.setattr(bcnp_wrapper, "_call_bcnp_sampler", sampler)
        X = np.random.default_rng(1).standard_normal((40, 3))
        A, conv = bcnp_wrapper.run(X, num_nodes=3, num_posterior_samples=2,
                                   checkpoint_dir=fake_ckpt(20))
        assert A.shape == (2, 3, 3)


    def test_refuses_d_above_trained_width(self, monkeypatch, fake_ckpt):
        """A dataset wider than the trained width should raise ValueError."""
        def boom(*a, **k):
            raise AssertionError("sampler must not be called")
        monkeypatch.setattr(bcnp_wrapper, "_call_bcnp_sampler", boom)
        X = np.random.default_rng(2).standard_normal((40, 4))
        with pytest.raises(ValueError, match="num_nodes=3"):
            bcnp_wrapper.run(X, num_nodes=4, num_posterior_samples=2, checkpoint_dir=fake_ckpt(3))


    def test_shape_mismatch_from_sampler_is_an_error(self, monkeypatch, fake_ckpt):
        """A sampler output of the wrong shape should raise RuntimeError."""
        monkeypatch.setattr(bcnp_wrapper, "_call_bcnp_sampler",
                            lambda *a, **k: np.zeros((1, 3, 3), dtype=np.uint8))
        X = np.random.default_rng(3).standard_normal((40, 3))
        with pytest.raises(RuntimeError):
            bcnp_wrapper.run(X, num_nodes=3, num_posterior_samples=4, checkpoint_dir=fake_ckpt(3))


class TestBcnpInterpreter:
    """Tests that run in the BCNP interpreter."""

    @pytest.mark.slow
    @pytest.mark.skipif(not Path(bcnp_paths.BCNP_PYTHON).exists(), reason="BCNP env not present")
    def test_bcnp_env_generator_and_extraction(self):
        """The convention checks should pass in the BCNP interpreter."""
        script = REPRO / "bcnp" / "check_generator_convention.py"
        env = bcnp_paths.bcnp_subprocess_env(
            {"OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "4")})
        proc = subprocess.run([str(bcnp_paths.BCNP_PYTHON), str(script)], env=env,
                              capture_output=True, text=True, timeout=900)
        line = [ln for ln in proc.stdout.splitlines()
                if ln.startswith("BCNP_CONVENTION_REPORT ")]
        assert line, proc.stdout[-3000:] + proc.stderr[-3000:]
        report = json.loads(line[-1].split(" ", 1)[1])
        print(json.dumps(report, indent=1))
        assert report["vstructure"]["pass"], report["vstructure"]
        assert report["generator_roots"]["pass"], report["generator_roots"]
        assert report["eval_extraction"]["pass"], report["eval_extraction"]
        assert report["untrained_model"]["pass"], report["untrained_model"]
        assert proc.returncode == 0
