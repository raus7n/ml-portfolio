"""Lost-sales inventory control with a two-period delivery lead time.

State is (stock on hand, units arriving next period). Each period the agent
orders, demand occurs, and it pays for leftover stock and for unmet demand.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from math import exp, factorial

import numpy as np


@dataclass(frozen=True)
class Problem:
    demand_mean: float = 5.0
    holding_cost: float = 1.0
    lost_sale_cost: float = 9.0
    max_order: int = 10
    max_stock: int = 30
    max_demand: int = 20

    @property
    def n_actions(self) -> int:
        return self.max_order + 1

    @property
    def n_states(self) -> int:
        return (self.max_stock + 1) * self.n_actions

    @cached_property
    def demand_probs(self) -> np.ndarray:
        """Poisson demand, with the tail placed on ``max_demand``."""
        m = self.demand_mean
        p = np.array([exp(-m) * m ** k / factorial(k) for k in range(self.max_demand + 1)])
        p[-1] += 1 - p.sum()
        return p

    def encode(self, stock, arriving):
        return stock * self.n_actions + arriving

    def decode(self, state):
        return np.divmod(state, self.n_actions)

    def transition(self, stock, arriving, order, demand):
        """Return (next stock, next arriving, cost); works on scalars or arrays."""
        left = np.maximum(stock - demand, 0)
        cost = self.holding_cost * left + self.lost_sale_cost * np.maximum(demand - stock, 0)
        return np.minimum(left + arriving, self.max_stock), order, cost


class VectorEnv:
    """Independent simulated copies of the problem. It never ends, so never resets."""

    def __init__(self, problem: Problem, n_envs: int, rng: np.random.Generator):
        self.problem, self.rng = problem, rng
        self.stock = rng.integers(0, problem.max_order + 1, n_envs)
        self.arriving = rng.integers(0, problem.max_order + 1, n_envs)

    @property
    def state(self) -> np.ndarray:
        return self.problem.encode(self.stock, self.arriving)

    def step(self, order: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p = self.problem
        demand = self.rng.choice(p.max_demand + 1, size=len(order), p=p.demand_probs)
        self.stock, self.arriving, cost = p.transition(self.stock, self.arriving, order, demand)
        return self.state, cost
