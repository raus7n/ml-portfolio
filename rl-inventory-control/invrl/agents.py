"""Learners that interact only with the simulator. Both return a greedy policy."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .env import Problem, VectorEnv


def q_learning(p: Problem, steps: int, seed: int, n_envs=256, gamma=0.9) -> np.ndarray:
    """Tabular Q-learning with per-pair decaying step sizes and epsilon-greedy actions."""
    rng = np.random.default_rng(seed)
    env = VectorEnv(p, n_envs, rng)
    q = np.zeros((p.n_states, p.n_actions))
    visits = np.zeros_like(q)
    s = env.state
    iterations = steps // n_envs
    for i in range(iterations):
        epsilon = max(0.05, 1 - i / (0.5 * iterations))
        a = np.where(rng.random(n_envs) < epsilon,
                     rng.integers(0, p.n_actions, n_envs), q[s].argmin(axis=1))
        s2, cost = env.step(a)
        target = cost + gamma * q[s2].min(axis=1)
        np.add.at(visits, (s, a), 1)
        # Dividing by the count keeps repeated pairs in one batch stable.
        np.add.at(q, (s, a), (target - q[s, a]) / visits[s, a] ** 0.7)
        s = s2
    return q.argmin(axis=1)


def gae(rewards, values, last_value, gamma, lam):
    """Generalised advantage estimation for a task that never terminates."""
    advantages = torch.zeros_like(rewards)
    running = torch.zeros_like(last_value)
    for t in reversed(range(len(rewards))):
        following = last_value if t == len(rewards) - 1 else values[t + 1]
        delta = rewards[t] + gamma * following - values[t]
        running = delta + gamma * lam * running
        advantages[t] = running
    return advantages


class ActorCritic(nn.Module):
    def __init__(self, p: Problem, hidden=64):
        super().__init__()

        def mlp(n_out, gain):
            layers = [nn.Linear(2, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                      nn.Linear(hidden, n_out)]
            for layer in layers[::2]:
                nn.init.orthogonal_(layer.weight, 2 ** 0.5)
                nn.init.zeros_(layer.bias)
            nn.init.orthogonal_(layers[-1].weight, gain)
            return nn.Sequential(*layers)

        self.actor, self.critic = mlp(p.n_actions, 0.01), mlp(1, 1.0)


def features(p: Problem, state: np.ndarray) -> torch.Tensor:
    stock, arriving = p.decode(state)
    return torch.tensor(np.stack([stock, arriving], -1) / p.max_order - 0.5,
                        dtype=torch.float32)


def ppo(p: Problem, steps: int, seed: int, n_envs=256, horizon=64, epochs=4, minibatch=4096,
        lr=1e-3, gamma=0.99, lam=0.95, clip=0.2, entropy=0.005) -> np.ndarray:
    """Proximal policy optimisation with a clipped objective and annealed step size."""
    torch.manual_seed(seed)
    env = VectorEnv(p, n_envs, np.random.default_rng(seed))
    net = ActorCritic(p)
    opt = torch.optim.Adam(net.parameters(), lr=lr, eps=1e-5)
    updates = steps // (n_envs * horizon)
    obs = features(p, env.state)
    for update in range(updates):
        opt.param_groups[0]["lr"] = lr * (1 - update / updates)
        O, A, L, R, V = [], [], [], [], []
        with torch.no_grad():
            for _ in range(horizon):
                dist = torch.distributions.Categorical(logits=net.actor(obs))
                action = dist.sample()
                state, cost = env.step(action.numpy())
                O.append(obs); A.append(action); L.append(dist.log_prob(action))
                R.append(torch.tensor(-cost / 10, dtype=torch.float32))
                V.append(net.critic(obs).squeeze(-1))
                obs = features(p, state)
            values = torch.stack(V)
            adv = gae(torch.stack(R), values, net.critic(obs).squeeze(-1), gamma, lam)
        returns = (adv + values).flatten()
        O, A, L, adv = torch.cat(O), torch.cat(A), torch.cat(L), adv.flatten()
        for _ in range(epochs):
            for idx in torch.randperm(len(A)).split(minibatch):
                dist = torch.distributions.Categorical(logits=net.actor(O[idx]))
                ratio = (dist.log_prob(A[idx]) - L[idx]).exp()
                a = (adv[idx] - adv[idx].mean()) / (adv[idx].std() + 1e-8)
                policy_loss = -torch.min(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a).mean()
                value_loss = (net.critic(O[idx]).squeeze(-1) - returns[idx]).pow(2).mean()
                loss = policy_loss + 0.5 * value_loss - entropy * dist.entropy().mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
    with torch.no_grad():
        return net.actor(features(p, np.arange(p.n_states))).argmax(-1).numpy()
