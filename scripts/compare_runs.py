"""Compare deux runs sur les mêmes variantes (plan apparié) : succès par catégorie et test de McNemar exact.

Usage :
    python scripts/compare_runs.py A.jsonl B.jsonl [--labels A B]

Seules les variantes présentes dans les deux fichiers sont comparées. Pour chaque catégorie :
taux de succès de A et B, nombre de désaccords (A seul réussit / B seul réussit) et valeur p du test de
McNemar exact (binomial sur les désaccords). Rappel : deux runs identiques de pi0 sur LIBERO-Plus
s'accordent sur environ 91 % des variantes ; quelques désaccords isolés sont donc attendus.
"""

import argparse
import collections
import json
from math import comb


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, p)


ap = argparse.ArgumentParser()
ap.add_argument("a")
ap.add_argument("b")
ap.add_argument("--labels", nargs=2, default=["A", "B"])
args = ap.parse_args()
la, lb = args.labels

load = lambda p: {r["task_id"]: r for r in map(json.loads, open(p)) if r}
A, B = load(args.a), load(args.b)
common = sorted(set(A) & set(B))
print(f"{len(common)} variantes communes ({len(A)} dans {la}, {len(B)} dans {lb})\n")

by_cat = collections.defaultdict(list)
for t in common:
    by_cat[A[t]["category"]].append(t)
by_cat["Total"] = common

print(f"{'Catégorie':<24}{'n':>4}{la:>8}{lb:>8}{la + ' seul':>10}{lb + ' seul':>10}{'p':>8}")
for cat, ts in by_cat.items():
    sa = sum(A[t]["success"] for t in ts)
    sb = sum(B[t]["success"] for t in ts)
    only_a = sum(A[t]["success"] and not B[t]["success"] for t in ts)
    only_b = sum(B[t]["success"] and not A[t]["success"] for t in ts)
    n = len(ts)
    print(f"{cat:<24}{n:>4}{100 * sa / n:>7.0f}%{100 * sb / n:>7.0f}%{only_a:>10}{only_b:>10}{mcnemar_exact(only_a, only_b):>8.3f}")

agree = sum(A[t]["success"] == B[t]["success"] for t in common)
print(f"\nAccord épisode par épisode : {agree}/{len(common)} ({100 * agree / len(common):.0f} %)")