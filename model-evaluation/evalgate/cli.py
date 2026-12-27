"""Release gate: exit 1 if the candidate may be worse than the allowed margin."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict

from .compare import paired_bootstrap_ci


def load(path) -> dict:
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    result = {r["id"]: r for r in rows}
    if len(result) != len(rows):
        raise ValueError(f"{path} contains duplicate ids")
    return result


def gate(baseline: dict, candidate: dict, margin: float) -> dict:
    """Non-inferiority check overall and for each slice."""
    if baseline.keys() != candidate.keys():
        raise ValueError("both files must score exactly the same example ids")
    groups = defaultdict(list)
    for key in sorted(baseline):
        groups["overall"].append(key)
        if "slice" in baseline[key]:
            groups["slice:" + baseline[key]["slice"]].append(key)
    report = {}
    for name, ids in groups.items():
        diff, low, high = paired_bootstrap_ci([baseline[i]["score"] for i in ids],
                                              [candidate[i]["score"] for i in ids])
        # Slices are small, so they fail only on clear evidence of a regression.
        passed = low > -margin if name == "overall" else high > -margin
        report[name] = {"n": len(ids), "difference": diff, "ci": [low, high], "pass": passed}
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", help='JSONL rows: {"id", "score", optional "slice"}')
    parser.add_argument("candidate")
    parser.add_argument("--margin", type=float, default=0.02, help="largest acceptable drop")
    args = parser.parse_args(argv)
    try:
        report = gate(load(args.baseline), load(args.candidate), args.margin)
    except (OSError, ValueError, KeyError) as error:
        print(f"error: {error!r}", file=sys.stderr)
        return 2
    for name, r in report.items():
        print(f"{'PASS' if r['pass'] else 'FAIL'}  {name:20} n={r['n']:<6}"
              f"diff={r['difference']:+.3f}  95% CI [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]")
    return 0 if all(r["pass"] for r in report.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
