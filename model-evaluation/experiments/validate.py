"""Check the statistics on simulated data where the truth is known."""
import json
from pathlib import Path

import numpy as np

from evalgate.compare import paired_bootstrap_ci, sample_size
from evalgate.judge import corrected_mean
from evalgate.online import always_valid_p, z_test

rng = np.random.default_rng(0)


def ab_tests(lift, trials=4000, looks=20, per_look=1000, base=0.10):
    n = per_look * np.arange(1, looks + 1)
    a = rng.binomial(per_look, base, (trials, looks)).cumsum(1)
    b = rng.binomial(per_look, base + lift, (trials, looks)).cumsum(1)
    z = z_test(a, b, n)
    return {"z_test_stop_at_first_p_below_0.05": float((z < 0.05).any(1).mean()),
            "z_test_single_final_look": float((z[:, -1] < 0.05).mean()),
            "always_valid_stop_any_time": float((always_valid_p(a, b, n)[:, -1] < 0.05).mean())}


def judge_bias(trials=4000, labelled=200, unlabelled=5000, truth=0.70):
    """A lenient judge: passes 95% of good answers and 30% of bad ones."""
    def sample(n):
        good = rng.random(n) < truth
        return good, rng.random(n) < np.where(good, 0.95, 0.30)

    rows = {"judge_only": [], "human_only": [], "corrected": []}
    for _ in range(trials):
        human, judged = sample(labelled)
        _, extra = sample(unlabelled)
        for name, x in (("judge_only", extra), ("human_only", human)):
            half = 1.96 * x.std(ddof=1) / np.sqrt(len(x))
            rows[name].append((x.mean(), x.mean() - half, x.mean() + half))
        rows["corrected"].append(corrected_mean(human, judged, extra))
    out = {}
    for name, r in rows.items():
        mean, low, high = np.array(r).T
        out[name] = {"bias": float(mean.mean() - truth), "ci_width": float((high - low).mean()),
                     "coverage": float(((low <= truth) & (truth <= high)).mean())}
    return out


def bootstrap_coverage(trials=1000, n=200, effect=0.03):
    hits = 0
    for t in range(trials):
        difficulty = rng.normal(0.6, 0.2, n)
        base = difficulty + rng.normal(0, 0.05, n)
        candidate = difficulty + effect + rng.normal(0, 0.05, n)
        _, low, high = paired_bootstrap_ci(base, candidate, resamples=500, seed=t)
        hits += low <= effect <= high
    return hits / trials


if __name__ == "__main__":
    report = {"no_real_difference": ab_tests(0.0), "real_lift_of_1_point": ab_tests(0.01),
              "judge": judge_bias(), "paired_bootstrap_coverage": bootstrap_coverage(),
              "users_per_arm_for_1_point_lift": sample_size(0.10, 0.01)}
    Path("results/validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
