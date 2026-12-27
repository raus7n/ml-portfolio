"""Detecting when production inputs stop looking like the reference data."""
from __future__ import annotations

import numpy as np
from scipy import stats

from .compare import holm


def psi(reference, current, bins=10) -> float:
    """Population stability index over quantile bins of the reference."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1]))

    def share(x):
        counts = np.bincount(np.searchsorted(edges, x, side="right"), minlength=len(edges) + 1)
        return (counts + 0.5) / (counts.sum() + 0.5 * len(counts))  # avoids log(0)

    r, c = share(reference), share(current)
    return float(((c - r) * np.log(c / r)).sum())


def drift_report(reference: dict, current: dict, alpha=0.01, min_psi=0.1) -> dict:
    """Flag features that are both statistically and practically different.

    With enough traffic a trivial shift is "significant", so a minimum effect
    size is required too. P-values are corrected for the number of features.
    """
    names = list(reference)
    p = holm([stats.ks_2samp(reference[k], current[k]).pvalue for k in names])
    report = {}
    for name, p_value in zip(names, p):
        size = psi(reference[name], current[name])
        report[name] = {"psi": size, "p_value": float(p_value),
                        "drifted": bool(p_value < alpha and size > min_psi)}
    return report
