"""
Unit tests for paper_results_reproduce/floatsum.py

- Compensated float sums
- Integer and mixed sums
- Agreement with the built-in sum() of Python 3.12 or later

Author: Test Suite for OMEN
"""

import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "paper_results_reproduce"))
from floatsum import _sum312  # noqa: E402


class TestSum312:
    """Tests for the port of Python 3.12's sum()."""

    def test_compensated_float_sums(self):
        """Float sums should be compensated."""
        assert _sum312([0.1] * 10) == 1.0                  # plain sum: 0.9999999999999999
        assert _sum312([1e16, 1.0, -1e16]) == 1.0          # plain sum: 0.0
        assert _sum312([1.0, float("inf"), 2.0]) == float("inf")

    def test_integer_and_mixed_sums(self):
        """Integer sums should stay integers and mixed sums should be floats."""
        assert _sum312([]) == 0 and type(_sum312([])) is int
        assert _sum312([1, 2, True]) == 4 and type(_sum312([1, 2, True])) is int
        assert _sum312([1, 0.5, 2]) == 3.5

    @pytest.mark.skipif(sys.version_info < (3, 12),
                        reason="needs the built-in sum() of Python 3.12 or later")
    def test_matches_builtin_sum(self):
        """The port should agree with the built-in sum() bit for bit."""
        r = random.Random(0)
        for _ in range(5000):
            xs = [r.choice([r.gauss(0, 1) * 10 ** r.randint(-8, 8), r.randint(-50, 50), 0.1,
                            1e16, -1e16])
                  for _ in range(r.randint(0, 30))]
            assert repr(_sum312(xs)) == repr(sum(xs))
