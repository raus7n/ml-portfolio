# evalgate: is the new model actually better?

Tools for the decisions around shipping a model: a release gate for CI, bias
correction for automated judges, A/B tests that can be checked at any time, and
drift detection.

## Results

Each method was run on simulated data where the truth is known (4,000 trials;
1,000 for the bootstrap). Reproduce with `python experiments/validate.py`.

**Checking an A/B test repeatedly.** 10% base rate, 20 looks, 20,000 users per arm:

| Method | False wins when nothing changed | Detects a real 1-point lift |
|---|---|---|
| z-test, stop at the first p < 0.05 | **25.9%** | 94.5% |
| z-test, one look at the end | 5.3% | 90.0% |
| Always-valid test, stop any time | 1.4% | 62.7% |

The always-valid test is safe to watch continuously, but it costs power. If the
sample size can be fixed in advance, a single final look is the better choice.

**Trusting an automated judge.** True pass rate 70%; the judge passes 95% of good
answers and 30% of bad ones; 5,000 judged answers and 200 human labels:

| Estimate | Bias | 95% interval width | Interval contains the truth |
|---|---|---|---|
| Judge only | +5.5 points | 2.4 points | **0%** |
| 200 human labels only | +0.1 | 12.7 | 94.5% |
| Judge corrected with those labels | +0.0 | 10.0 | 94.6% |

The judge alone is precise and wrong. Correcting it gives an interval 22% narrower
than using the human labels alone.

The paired bootstrap interval contains the true difference 95.1% of the time.

## Release gate

```
pip install -e ".[dev]"
evalgate baseline.jsonl candidate.jsonl --margin 0.02
```

Each line is `{"id": ..., "score": ..., "slice": ...}`, with `slice` optional. The exit
code is 0 for pass, 1 for a regression and 2 for invalid input, so it can block a CI job.

- **Overall**, the candidate must be shown to be no worse than the margin. Too little
  data therefore fails.
- **Each slice** fails only on clear evidence of a regression, because slices are often
  too small to prove safety. This catches a drop on rare cases that a better average hides.

## Drift

A feature is flagged only if the shift is both statistically significant (KS test,
Holm-corrected across features) and large enough to matter (PSI above 0.1). With
200,000 rows, a shift of 0.03 standard deviations is significant but not flagged.

## Limitations

- The results above are simulations, not production traffic.
- Slice checks are not corrected for the number of slices.
- Judge correction assumes the human-labelled examples are a random sample.
- Drift is checked one feature at a time, so changes only in correlations are missed.
