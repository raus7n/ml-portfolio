"""Train both agents over several seeds and score each policy exactly."""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from invrl.agents import ppo, q_learning
from invrl.env import Problem
from invrl.exact import average_cost, best_base_stock, build_model, solve

AGENTS = {"q_learning": q_learning, "ppo": ppo}


def train(job):
    name, steps, seed = job
    torch.set_num_threads(1)
    problem = Problem()
    start = time.perf_counter()
    policy = AGENTS[name](problem, steps, seed)
    seconds = time.perf_counter() - start
    return {"agent": name, "steps": steps, "seed": seed, "train_seconds": round(seconds, 1),
            "average_cost": average_cost(policy, *build_model(problem))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, nargs="+", default=[200_000, 2_000_000])
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--agents", nargs="+", choices=AGENTS, default=list(AGENTS),
                        help="retrain only these, keeping saved runs of the others")
    args = parser.parse_args()

    problem = Problem()
    P, c = build_model(problem)
    optimum = solve(P, c)[1]
    target, base_cost = best_base_stock(problem, P, c)
    gap = lambda cost: 100 * (cost / optimum - 1)

    jobs = [(a, n, s) for n in sorted(args.steps, reverse=True)
            for a in args.agents for s in range(args.seeds)]
    with ProcessPoolExecutor(args.jobs) as pool:
        runs = list(pool.map(train, jobs))
    saved = Path("results/results.json")
    if set(args.agents) != set(AGENTS):
        runs += [r for r in json.loads(saved.read_text())["runs"]
                 if r["agent"] not in args.agents and r["steps"] in args.steps
                 and r["seed"] < args.seeds]
    summary = []
    for steps in args.steps:
        for name in AGENTS:
            gaps = np.array([gap(r["average_cost"]) for r in runs
                             if r["agent"] == name and r["steps"] == steps])
            summary.append({"agent": name, "steps": steps, "mean_gap_pct": gaps.mean(),
                            "std_gap_pct": gaps.std(ddof=1), "worst_gap_pct": gaps.max()})
    report = {"optimal_cost": optimum,
              "base_stock": {"target": target, "cost": base_cost, "gap_pct": gap(base_cost)},
              "summary": summary, "runs": runs}
    saved.write_text(json.dumps(report, indent=2) + "\n")
    print(f"optimal cost {optimum:.4f}")
    print(f"best base-stock (target {target}) {base_cost:.4f}, gap {gap(base_cost):.2f}%")
    for r in summary:
        print("{agent:11} {steps:>8} steps  gap {mean_gap_pct:6.2f}% +/- {std_gap_pct:.2f}"
              "  worst {worst_gap_pct:.2f}%".format(**r))
    print("slowest run", max(r["train_seconds"] for r in runs), "s")
