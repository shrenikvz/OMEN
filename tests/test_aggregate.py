"""
Unit tests for paper_results_reproduce/scripts/aggregate.py

- Run phase of an index file (first run, retry, out-of-memory rerun)
- Order in which index files are read

Author: Test Suite for OMEN
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "paper_results_reproduce" / "scripts"))
from aggregate import ordered_index_files, run_phase  # noqa: E402


class TestRunPhase:
    """Tests for aggregate.run_phase."""

    def test_phase_is_read_from_the_file_name(self):
        """First-run, retry and out-of-memory index files should give 0, 1 and 2."""
        assert run_phase("results/bench/index/final_p25_light.json") == 0
        assert run_phase("results/bench/index/final_p25_cpu.json") == 0
        assert run_phase("results/bench/index/final_p25_retry.json") == 1
        assert run_phase("results/bench/index/final_p25_retry_heavy.json") == 1
        assert run_phase("results/bench/index/final_p25_oom.json") == 2
        assert run_phase("results/bench/index/final_p25_oom_cpu.json") == 2


class TestOrderedIndexFiles:
    """Tests for aggregate.ordered_index_files."""

    def test_order_ignores_modification_times(self, tmp_path):
        """The out-of-memory rerun should come last even when its file is the oldest."""
        names = ["final_t_oom.json", "final_t_retry.json", "final_t_light.json",
                 "final_t_heavy.json", "final_t_retry_heavy.json"]
        # Scrambled modification times: the oom file is the oldest
        for age, name in enumerate(names):
            path = tmp_path / name
            path.write_text("{}")
            os.utime(path, (1_000_000 + age, 1_000_000 + age))

        files = ordered_index_files([str(tmp_path / "final_t_*.json")])

        assert [Path(f).name for f in files] == [
            "final_t_heavy.json", "final_t_light.json",
            "final_t_retry.json", "final_t_retry_heavy.json",
            "final_t_oom.json"]

    def test_patterns_keep_their_order_without_duplicates(self, tmp_path):
        """Files should follow the pattern order, and a repeated match should appear once."""
        for name in ["a_light.json", "b_light.json"]:
            (tmp_path / name).write_text("{}")

        files = ordered_index_files([str(tmp_path / "b_*.json"), str(tmp_path / "*.json")])

        assert [Path(f).name for f in files] == ["b_light.json", "a_light.json"]
