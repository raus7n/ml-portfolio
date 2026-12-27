"""Train an MLP or a CNN on scikit-learn's 8x8 digits, over several seeds.

The learning rate and epoch count are fixed in advance; the test split is scored
once per seed, after training.
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from gradlite import Tensor, functional as F, nn, no_grad, optim


def build(kind, rng):
    if kind == "mlp":
        return nn.Sequential(nn.Flatten(), nn.Linear(64, 128, rng), nn.ReLU(),
                             nn.Dropout(0.2, rng), nn.Linear(128, 10, rng))
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, rng, padding=1), nn.BatchNorm(16), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, rng, padding=1), nn.BatchNorm(32), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(128, 10, rng))


def run(kind, seed, epochs):
    x, y = load_digits(return_X_y=True)
    x = (x / 16.0).astype(np.float32).reshape(-1, 1, 8, 8)
    xtr, xte, ytr, yte = train_test_split(x, y, test_size=0.25, stratify=y, random_state=seed)
    rng = np.random.default_rng(seed)
    model = build(kind, rng)
    opt = optim.AdamW(model.parameters(), lr=3e-3)
    start = time.perf_counter()
    for _ in range(epochs):
        order = rng.permutation(len(xtr))
        for i in range(0, len(order), 64):
            batch = order[i:i + 64]
            opt.zero_grad()
            F.cross_entropy(model(Tensor(xtr[batch])), ytr[batch]).backward()
            opt.step()
    seconds = time.perf_counter() - start
    model.eval()
    with no_grad():
        accuracy = float((model(Tensor(xte)).data.argmax(1) == yte).mean())
    return {"seed": seed, "test_accuracy": accuracy, "train_seconds": round(seconds, 2)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["mlp", "cnn"], default="cnn")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--jobs", type=int, default=1, help="seeds to train in parallel")
    args = parser.parse_args()
    with ProcessPoolExecutor(args.jobs) as pool:
        runs = list(pool.map(run, [args.model] * args.seeds, range(args.seeds),
                             [args.epochs] * args.seeds))
    scores = np.array([r["test_accuracy"] for r in runs])
    report = {"model": args.model, "epochs": args.epochs, "mean_accuracy": scores.mean(),
              "std_accuracy": scores.std(ddof=1), "runs": runs}
    out = Path(__file__).parents[1] / "results" / f"digits_{args.model}.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
