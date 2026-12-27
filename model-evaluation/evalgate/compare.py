"""Offline comparison of two models scored on the same examples."""
from __future__ import annotations

import numpy as np
from scipy import stats


def paired_bootstrap_ci(baseline, candidate, confidence=0.95, resamples=5000, seed=0):
    """Return (mean difference, low, high) for candidate minus baseline.

    Resampling per-example differences keeps the pairing, which removes the
    variance caused by some examples being harder than others.
    """
    diff = np.asarray(candidate, float) - np.asarray(baseline, float)
    if diff.ndim != 1 or len(diff) < 2:
        raise ValueError("need two equal-length lists with at least 2 scores")
    rng = np.random.default_rng(seed)
    means = np.array([diff[rng.integers(0, len(diff), len(diff))].mean()
                      for _ in range(resamples)])
    tail = 100 * (1 - confidence) / 2
    low, high = np.percentile(means, [tail, 100 - tail])
    return float(diff.mean()), float(low), float(high)


def mcnemar(baseline, candidate) -> float:
    """Exact two-sided p-value for paired pass/fail results."""
    b, c = np.asarray(baseline, bool), np.asarray(candidate, bool)
    wins, losses = int((c & ~b).sum()), int((b & ~c).sum())
    return 1.0 if wins + losses == 0 else float(stats.binomtest(wins, wins + losses).pvalue)


def holm(p_values) -> np.ndarray:
    """Holm-adjusted p-values, controlling the chance of any false alarm."""
    p = np.asarray(p_values, float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    out = np.empty_like(p)
    out[order] = np.minimum(adjusted, 1)
    return out


def sample_size(base_rate, lift, alpha=0.05, power=0.8) -> int:
    """Users per arm needed to detect an absolute ``lift`` in a conversion rate."""
    p1, p2 = base_rate, base_rate + lift
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return int(np.ceil(z ** 2 * (p1 * (1 - p1) + p2 * (1 - p2)) / lift ** 2))
