"""The release analysis (analysis/): the statistics are right, and the numbers it reports come from the samples."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis import stats  # noqa: E402


def test_wilson_interval_matches_known_values():
    lo, hi = stats.wilson(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3) and hi == pytest.approx(0.5962, abs=1e-3)
    lo, hi = stats.wilson(0, 20)
    assert lo == 0.0 and hi == pytest.approx(0.1611, abs=1e-3)
    assert stats.wilson(0, 0) == (0.0, 0.0)


def test_two_proportion_and_sign_tests():
    assert stats.two_prop_p(22, 96, 41, 96) == pytest.approx(0.0035, abs=5e-4)
    assert stats.two_prop_p(10, 80, 10, 80) == 1.0
    assert stats.sign_test_p([1, 1, 1, 1, 1, 1, 1, 1]) == pytest.approx(2 / 2 ** 8)
    assert stats.sign_test_p([1, -1, 0, 0]) == 1.0


def test_cluster_bootstrap_resamples_lives_and_is_reproducible():
    a = {f"L{i}": (18, 20) for i in range(8)}
    b = {f"L{i}": (1, 20) for i in range(8)}
    d, lo, hi = stats.cluster_boot_diff(a, b, reps=2000, seed=1)
    assert d == pytest.approx(0.85) and lo == pytest.approx(0.85) and hi == pytest.approx(0.85)   # every life the same
    a["L0"], a["L1"] = (2, 20), (20, 20)
    d2, lo2, hi2 = stats.cluster_boot_diff(a, b, reps=2000, seed=1)
    assert lo2 < d2 < hi2 and (d2, lo2, hi2) == stats.cluster_boot_diff(a, b, reps=2000, seed=1)
