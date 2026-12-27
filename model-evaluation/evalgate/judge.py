"""Using an automated judge without inheriting its bias."""
from __future__ import annotations

import numpy as np
from scipy import stats


def cohen_kappa(a, b) -> float:
    """Agreement between two raters beyond what chance would produce."""
    a, b = np.asarray(a), np.asarray(b)
    observed = np.mean(a == b)
    expected = sum(np.mean(a == k) * np.mean(b == k) for k in np.union1d(a, b))
    return 1.0 if expected == 1 else float((observed - expected) / (1 - expected))


def corrected_mean(human, judge_on_labelled, judge_on_unlabelled, confidence=0.95):
    """Prediction-powered estimate of the mean human score, as (mean, low, high).

    The judge scores many examples cheaply, and a small human-labelled sample
    measures its bias, which is subtracted (Angelopoulos et al., 2023).
    """
    error = np.asarray(human, float) - np.asarray(judge_on_labelled, float)
    judged = np.asarray(judge_on_unlabelled, float)
    estimate = judged.mean() + error.mean()
    se = np.sqrt(judged.var(ddof=1) / len(judged) + error.var(ddof=1) / len(error))
    half = stats.norm.ppf((1 + confidence) / 2) * se
    return float(estimate), float(estimate - half), float(estimate + half)
