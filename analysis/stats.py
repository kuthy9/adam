"""Small, dependency-free statistics used by the analysis (no SciPy needed)."""
from __future__ import annotations

import math
import random


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (95% by default)."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, mid - half), min(1.0, mid + half))


def two_prop_p(k1: int, n1: int, k2: int, n2: int) -> float:
    """Two-sided p-value of a pooled two-proportion z-test."""
    if min(n1, n2) <= 0:
        return 1.0
    p = (k1 + k2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    if se == 0:
        return 1.0
    return math.erfc(abs(k1 / n1 - k2 / n2) / se / math.sqrt(2))


def sign_test_p(diffs: list[float]) -> float:
    """Two-sided exact sign test on per-cluster differences (zeros dropped)."""
    pos, neg = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
    n, k = pos + neg, max(pos, neg)
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def cluster_boot_diff(a: dict[str, tuple[int, int]], b: dict[str, tuple[int, int]], reps: int = 10000,
                      seed: int = 0) -> tuple[float, float, float]:
    """Difference in proportions (a - b) with a percentile bootstrap that resamples clusters (lives), not thoughts.
    a, b: {cluster: (hits, n)} over the same clusters. Returns (difference, low, high) for a 95% interval."""
    keys = sorted(set(a) & set(b))

    def diff(ks: list[str]) -> float:
        ha, na = sum(a[k][0] for k in ks), sum(a[k][1] for k in ks)
        hb, nb = sum(b[k][0] for k in ks), sum(b[k][1] for k in ks)
        return ha / max(1, na) - hb / max(1, nb)

    rng = random.Random(seed)
    draws = sorted(diff([rng.choice(keys) for _ in keys]) for _ in range(reps))
    return diff(keys), draws[int(0.025 * reps)], draws[int(0.975 * reps) - 1]
