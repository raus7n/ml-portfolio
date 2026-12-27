"""A/B testing that stays valid when results are checked repeatedly."""
from __future__ import annotations

import numpy as np
from scipy import stats


def _effect(success_a, success_b, n):
    pa, pb = np.asarray(success_a) / n, np.asarray(success_b) / n
    return pb - pa, np.maximum((pa * (1 - pa) + pb * (1 - pb)) / n, 1e-12)


def z_test(success_a, success_b, n):
    """Ordinary two-sided p-value. Valid for one look planned in advance."""
    effect, variance = _effect(success_a, success_b, n)
    return 2 * stats.norm.sf(np.abs(effect) / np.sqrt(variance))


def always_valid_p(success_a, success_b, n, tau=0.02):
    """Mixture sequential test p-values along the last axis, one per look.

    Inputs are cumulative successes and users per arm. ``tau`` is the typical
    effect size expected; it changes power but not validity.
    """
    effect, variance = _effect(success_a, success_b, n)
    log_ratio = (0.5 * np.log(variance / (variance + tau ** 2))
                 + effect ** 2 * tau ** 2 / (2 * variance * (variance + tau ** 2)))
    return np.minimum.accumulate(np.exp(-np.maximum(log_ratio, 0)), axis=-1)
