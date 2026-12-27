import itertools

import numpy as np
import pytest
import torch

from invrl.agents import gae, ppo, q_learning
from invrl.env import Problem, VectorEnv
from invrl.exact import average_cost, base_stock_policy, best_base_stock, build_model, solve

PROBLEM = Problem()
TINY = Problem(demand_mean=0.8, max_order=1, max_stock=2, max_demand=3)


@pytest.fixture(scope="module")
def model():
    return build_model(PROBLEM)


def test_transition_by_hand():
    # 4 on hand, 3 arriving, demand 6: sells 4, loses 2, then receives 3.
    assert PROBLEM.transition(4, 3, 7, 6) == (3, 7, 18)
    # Demand 1 leaves 3 in stock.
    assert PROBLEM.transition(4, 3, 7, 1) == (6, 7, 3)


def test_transitions_are_probabilities(model):
    assert (model[0] >= 0).all()
    np.testing.assert_allclose(model[0].sum(-1), 1)


def test_solver_matches_brute_force_over_every_policy():
    P, c = build_model(TINY)
    policies = itertools.product(range(TINY.n_actions), repeat=TINY.n_states)
    best = min(average_cost(np.array(q), P, c) for q in policies)
    assert solve(P, c)[1] == pytest.approx(best, abs=1e-6)


def test_optimal_policy_achieves_its_claimed_cost_and_beats_base_stock(model):
    policy, cost = solve(*model)
    assert average_cost(policy, *model) == pytest.approx(cost, abs=1e-6)
    assert cost < best_base_stock(PROBLEM, *model)[1]


def test_simulator_agrees_with_exact_model(model):
    policy = base_stock_policy(PROBLEM, 17)
    env = VectorEnv(PROBLEM, 2000, np.random.default_rng(0))
    costs = [env.step(policy[env.state])[1].mean() for _ in range(550)][50:]
    assert np.mean(costs) == pytest.approx(average_cost(policy, *model), rel=0.01)


def test_gae_reduces_to_td_error_and_to_discounted_return():
    r, v = torch.tensor([[1.0], [2.0]]), torch.tensor([[0.5], [0.25]])
    last = torch.tensor([4.0])
    td = gae(r, v, last, 0.9, 0.0)
    torch.testing.assert_close(td, torch.tensor([[1 + 0.225 - 0.5], [2 + 3.6 - 0.25]]))
    full = gae(r, v, last, 0.9, 1.0)
    torch.testing.assert_close(full[0] + v[0], torch.tensor([1 + 0.9 * 2 + 0.81 * 4]))


@pytest.mark.parametrize("learner", [ppo, q_learning])
def test_learners_are_reproducible_and_improve_on_random(learner, model):
    a, b = (learner(PROBLEM, 40_960, seed=0, n_envs=64) for _ in range(2))
    np.testing.assert_array_equal(a, b)
    random_policy = np.random.default_rng(0).integers(0, PROBLEM.n_actions, PROBLEM.n_states)
    assert average_cost(a, *model) < average_cost(random_policy, *model)
