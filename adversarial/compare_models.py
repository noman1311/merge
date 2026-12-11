"""Paired ASR comparison on pairs that every listed model classified correctly (exact McNemar)."""
import json
import sys
from itertools import combinations
from math import comb
from pathlib import Path


def load(path):
    with open(path, encoding="utf-8") as f:
        return {r["sample_index"]: r for r in map(json.loads, f)}


def mcnemar_p(x, y):
    n = x + y
    if not n:
        return 1.0
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(x, y) + 1)) / 2 ** n)


runs = {Path(p).stem.replace("greedy_", ""): load(p) for p in sys.argv[1:]}
shared = sorted(set.intersection(*(set(r) for r in runs.values())))
for title, label in (("all", None), ("clone", 1), ("non-clone", 0)):
    ids = [i for i in shared
           if label is None or next(iter(runs.values()))[i]["label"] == label]
    print(f"\n== {title}: {len(ids)} shared pairs")
    for name, r in runs.items():
        s = sum(r[i]["success"] for i in ids)
        print(f"  {name:18s} ASR {100 * s / max(len(ids), 1):5.1f}% ({s})")
    for a, b in combinations(runs, 2):
        only_a = sum(runs[a][i]["success"] and not runs[b][i]["success"] for i in ids)
        only_b = sum(runs[b][i]["success"] and not runs[a][i]["success"] for i in ids)
        print(f"  {a} vs {b}: only-first {only_a}, only-second {only_b}, "
              f"p = {mcnemar_p(only_a, only_b):.4g}")
