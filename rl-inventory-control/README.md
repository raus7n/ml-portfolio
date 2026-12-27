# Reinforcement learning for inventory control

PPO and Q-learning written from scratch for a classic operations problem: how much to
order when deliveries take two periods and unmet demand is lost. The problem is small
enough to solve exactly, so each agent is graded against the true optimum.

## Results

Cost above the exact optimum (6.094 per period), mean and standard deviation over 5 seeds:

| Policy | Gap to optimum | Worst seed |
|---|---|---|
| **PPO**, 2M steps | **0.9% ± 0.2** | 1.2% |
| Best order-up-to rule (target 19) | 3.6% | n/a |
| Tabular Q-learning, 2M steps | 5.2% ± 2.4 | 9.2% |
| PPO, 200k steps | 62% ± 13 | 82% |
| Tabular Q-learning, 200k steps | 162% ± 267 | 638% |

PPO beats the best order-up-to rule on every seed, but it needs a lot of data: with
200k steps both agents are far worse than that simple rule.

The rule is searched, and the optimum computed, using the known demand distribution.
The agents see only simulated outcomes.

## The problem

- **State:** units in stock, and units arriving next period (341 states).
- **Action:** order 0 to 10 units, which become available two periods later.
- **Demand:** Poisson with mean 5.
- **Cost:** 1 per unit left over, 9 per unit of unmet demand.

## How it is checked

- The exact solver matches a brute-force search over all 64 policies of a tiny version.
- Policies are scored by computing their long-run cost from the transition
  probabilities, so there is no simulation noise in the table.
- The simulator's average cost agrees with the exact model within 1%.
- Advantage estimation is checked by hand in both of its limiting cases.

## What changed during development

- PPO with 64 parallel environments and 200k steps ended 12% above the optimum.
  Using 256 environments, larger batches and 2M steps closed the gap.
- Q-learning with a discount of 0.99 stalled near 50%, because its shrinking step sizes
  could not propagate such long-horizon values. A discount of 0.9 fixed it. That setting
  was chosen on seeds not used in the table.

## Run it

```
pip install -e ".[dev]"
pytest
python run.py --agents q_learning   # under a minute
python run.py                       # about 6 minutes on an 8-core laptop
```

## Limitations

One product, stationary demand and one cost setting. At this size exact dynamic
programming is the better tool; the point is to measure how close learning gets.
PPO's settings were adjusted on the same problem it is scored on.
