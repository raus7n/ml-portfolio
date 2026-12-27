"""Exact solutions using the known demand distribution. Learners never see this."""
from __future__ import annotations

import numpy as np

from .env import Problem


def build_model(p: Problem) -> tuple[np.ndarray, np.ndarray]:
    """Return transitions P[s, a, s'] and expected costs c[s]."""
    s = np.arange(p.n_states)
    stock, arriving = p.decode(s)
    P = np.zeros((p.n_states, p.n_actions, p.n_states))
    c = np.zeros(p.n_states)
    for demand, prob in enumerate(p.demand_probs):
        for a in range(p.n_actions):
            nxt_stock, nxt_arriving, cost = p.transition(stock, arriving, a, demand)
            P[s, a, p.encode(nxt_stock, nxt_arriving)] += prob
        c += prob * cost
    return P, c


def solve(P, c, tol=1e-9, max_iter=20_000) -> tuple[np.ndarray, float]:
    """Relative value iteration for the lowest long-run average cost."""
    h = np.zeros(len(c))
    for _ in range(max_iter):
        q = c[:, None] + P @ h
        new = q.min(axis=1)
        diff = new - h
        h = new - new[0]
        if diff.max() - diff.min() < tol:  # these bound the optimal average cost
            return q.argmin(axis=1), float((diff.max() + diff.min()) / 2)
    raise RuntimeError("relative value iteration did not converge")


def average_cost(policy: np.ndarray, P, c, steps=1000) -> float:
    """Exact long-run average cost of a deterministic policy from an empty system."""
    T = P[np.arange(len(c)), policy]
    dist = np.zeros(len(c))
    dist[0] = 1.0
    total = 0.0
    for t in range(steps):
        if t >= steps // 2:
            total += dist @ c
        dist = dist @ T
    return float(total / (steps - steps // 2))


def base_stock_policy(p: Problem, target: int) -> np.ndarray:
    """Order up to ``target`` units, counting stock and deliveries on the way."""
    stock, arriving = p.decode(np.arange(p.n_states))
    return np.clip(target - stock - arriving, 0, p.max_order)


def best_base_stock(p: Problem, P, c) -> tuple[int, float]:
    costs = {t: average_cost(base_stock_policy(p, t), P, c) for t in range(5, 36)}
    best = min(costs, key=costs.get)
    return best, costs[best]
