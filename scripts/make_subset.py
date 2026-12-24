"""Tire un sous-ensemble stratifié de LIBERO-Plus Spatial, avec une graine fixe.

K variantes par catégorie de perturbation, réparties équitablement sur les 10 tâches de base.
À lancer dans .venv-plus, après avoir écrit ~/spatial_base.json depuis LIBERO standard.
"""
import collections
import csv
import json
import os
import random

from libero.libero import benchmark

K, SEED = 25, 0
HOME = os.path.expanduser("~")
CLS = f"{HOME}/libero-plus/libero/libero/benchmark/task_classification.json"
OUT = f"{HOME}/vla-bench/configs"

# 1. Registre LIBERO-Plus : l'index dans suite.tasks est ce que LeRobot attend dans --env.task_ids
suite = benchmark.get_benchmark_dict()["libero_spatial"]()
reg = [t.name for t in suite.tasks]
index = {n: i for i, n in enumerate(reg)}
print(f"Registre : {len(reg)} tâches")

# 2. Classification de chaque variante (catégorie, difficulté)
cls_all = json.load(open(CLS))
key = next(k for k in cls_all if "spatial" in k.lower())
cls = cls_all[key]
print(f"Classification '{key}' : {len(cls)} entrées")

# 3. Vérifications
missing = [e["name"] for e in cls if e["name"] not in index]
offset_ok = sum(index.get(e["name"]) == e["id"] - 1 for e in cls)
print(f"Variantes absentes du registre : {len(missing)}", missing[:3])
print(f"Hypothèse index = id - 1 vraie pour {offset_ok}/{len(cls)}")

# 4. Tâche de base de chaque variante (préfixe le plus long d'abord)
base_list = json.load(open(f"{HOME}/spatial_base.json"))
bases = sorted(base_list, key=len, reverse=True)
def base_of(n):
    return next((b for b in bases if n.startswith(b)), None)
no_base = [e["name"] for e in cls if base_of(e["name"]) is None]
print(f"Variantes sans tâche de base : {len(no_base)}", no_base[:3])

# 5. Tirage : pour chaque catégorie, tourniquet sur les tâches de base
rng = random.Random(SEED)
by_cat = collections.defaultdict(lambda: collections.defaultdict(list))
for e in cls:
    b = base_of(e["name"])
    if e["name"] in index and b:
        by_cat[e["category"]][b].append(e)

chosen = []
for cat in sorted(by_cat):
    pools = {b: rng.sample(v, len(v)) for b, v in sorted(by_cat[cat].items())}
    picked = []
    while len(picked) < K and any(pools.values()):
        for b in sorted(pools):
            if pools[b] and len(picked) < K:
                picked.append(pools[b].pop())
    for e in picked:
        chosen.append({
            "task_id": index[e["name"]],
            "name": e["name"],
            "category": cat,
            "difficulty": e.get("difficulty_level"),
            "base": base_list.index(base_of(e["name"])),
        })
chosen.sort(key=lambda r: r["task_id"])

# 6. Écriture
os.makedirs(OUT, exist_ok=True)
json.dump({"suite": "libero_spatial", "seed": SEED, "k_per_category": K,
           "task_ids": [r["task_id"] for r in chosen], "variants": chosen},
          open(f"{OUT}/spatial_subset.json", "w"), indent=1)
with open(f"{OUT}/spatial_subset.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(chosen[0]))
    w.writeheader()
    w.writerows(chosen)

# 7. Résumé par catégorie
print(f"\n{len(chosen)} variantes retenues\n")
print(f"{'Catégorie':<28}{'n':>4}{'bases':>7}  difficultés")
for cat in sorted(by_cat):
    rows = [r for r in chosen if r["category"] == cat]
    diff = collections.Counter(r["difficulty"] for r in rows)
    print(f"{cat:<28}{len(rows):>4}{len({r['base'] for r in rows}):>7}  {dict(sorted(diff.items()))}")