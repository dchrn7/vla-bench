#!/usr/bin/env bash
# Fin du J4, sans surveillance : 1) latence de SmolVLA et de pi0 ; 2) contrôle de fidélité avec pi0.
# Contrôle : pi0 au niveau 1, instructions AVEC suffixes (comme LIBERO-Plus les fournit), 6 catégories sur 7
# (bruit capteur écarté : chiffre publié non reproductible, issue LIBERO-Plus #61), puis pi0 au niveau 0 (30 épisodes).
# Prérequis : licence acceptée sur huggingface.co/google/paligemma-3b-pt-224, puis « hf auth login » sur la VM.
# Relance = reprise. Résumé : ~/vla-bench/results/pi0_controle/resume.txt
set -o pipefail
R=~/vla-bench; S=$R/scripts; O=$R/outputs; RES=$R/results/pi0_controle
SMOL=HuggingFaceVLA/smolvla_libero; PI0=lerobot/pi0_libero_finetuned_v044
PI0_ARGS=(--policy.path=$PI0 --policy.dtype=bfloat16 --policy.compile_model=false)
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
unset PYTHONPATH LIBERO_CONFIG_PATH VLA_ONLY VLA_LIMIT VLA_SMOKE VLA_DEBUG VLA_CLEAN_INSTR
mkdir -p "$RES" "$R/results/latence" "$O"
# empêche l'arrêt automatique pendant ce script (téléchargements compris)
( while true; do echo 0 > /tmp/idle_count; sleep 60; done ) & KEEP=$!
trap 'kill $KEEP 2>/dev/null' EXIT
die() { echo "ÉCHEC : $1"; [ -n "${2:-}" ] && tr '\r' '\n' < "$2" | grep -av "Running rollout\|Loading weights" | tail -15 | cut -c1-400; exit 1; }
poids() { grep -aq "Could not load state dict\|without loading pretrained" "$1" && die "poids de pi0 non chargés (modèle aléatoire)" "$1"; return 0; }

echo "== $(date) : vérifications"
grep -q VLA_SMOKE $S/eval_batched.py || die "eval_batched.py trop ancien"
grep -q 'cond.get("vision")' $S/eval_instructions.py || die "eval_instructions.py trop ancien"
sha256sum $S/eval_batched.py $S/eval_instructions.py $S/latency.py > "$RES/versions_scripts.txt"
source ~/lerobot/.venv/bin/activate; cd ~/lerobot
python -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('google/paligemma-3b-pt-224')" > ~/tok.log 2>&1 \
  || die "accès au tokenizer PaliGemma refusé : accepter la licence, puis « hf auth login »" ~/tok.log

STD=(--env.type=libero --env.task=libero_spatial)
echo "== $(date) : latence SmolVLA"
VLA_LAT_OUT=$R/results/latence/smolvla_public.json python -u $S/latency.py --policy.path=$SMOL --policy.n_action_steps=1 \
  "${STD[@]}" > ~/lat_smol.log 2>&1 || die "latence SmolVLA" ~/lat_smol.log
grep -a LATENCE ~/lat_smol.log
echo "== $(date) : latence pi0 (premier lancement : téléchargement des poids)"
VLA_LAT_OUT=$R/results/latence/pi0.json python -u $S/latency.py "${PI0_ARGS[@]}" --policy.n_action_steps=1 \
  "${STD[@]}" > ~/lat_pi0.log 2>&1 || die "latence pi0" ~/lat_pi0.log
poids ~/lat_pi0.log; grep -a LATENCE ~/lat_pi0.log
deactivate

source ~/lerobot/.venv-plus/bin/activate; cd ~/lerobot
python - <<'PY' || die "sous-ensemble"
import json, os
d = json.load(open(os.path.expanduser("~/vla-bench/configs/spatial_subset.json")))
v = [x for x in d["variants"] if x["category"] != "Sensor Noise"]
json.dump({"task_ids": [x["task_id"] for x in v], "variants": v}, open("/tmp/subset_sans_bruit.json", "w"))
print(len(v), "variantes")
PY
PLUS=(--policy.n_action_steps=10 --env.type=libero_plus --env.task=libero_spatial)
echo "== $(date) : test court pi0, une variante par catégorie, 20 pas"
rm -rf $O/smoke_pi0
VLA_OUT=$O/smoke_pi0 VLA_SUBSET=/tmp/subset_sans_bruit.json VLA_SMOKE=1 VLA_BATCH=6 VLA_VIDEOS=none \
  python -u $S/eval_batched.py "${PI0_ARGS[@]}" "${PLUS[@]}" --eval.max_episode_steps=20 > ~/smoke_pi0.log 2>&1 || die "test court pi0" ~/smoke_pi0.log
poids ~/smoke_pi0.log
[ "$(wc -l < $O/smoke_pi0/episodes.jsonl)" = 6 ] || die "6 épisodes attendus au test court" ~/smoke_pi0.log

echo "== $(date) : pi0 au niveau 1, 150 variantes"
VLA_OUT=$O/level1_pi0_suffix VLA_SUBSET=/tmp/subset_sans_bruit.json VLA_BATCH=8 VLA_VIDEOS=fail \
  python -u $S/eval_batched.py "${PI0_ARGS[@]}" "${PLUS[@]}" > ~/level1_pi0.log 2>&1 || die "pi0 niveau 1" ~/level1_pi0.log
poids ~/level1_pi0.log
cp $O/level1_pi0_suffix/episodes.jsonl "$RES/niveau1_suffixes.jsonl"
deactivate
unset PYTHONPATH LIBERO_CONFIG_PATH   # posées par .venv-plus : sinon la suite tournerait sur LIBERO-Plus

source ~/lerobot/.venv/bin/activate; cd ~/lerobot
python -c "import libero, sys; print(libero.__file__); sys.exit('libero-plus' in str(libero.__file__))" || die "LIBERO standard attendu, LIBERO-Plus trouvé"
echo "== $(date) : pi0 au niveau 0, 30 épisodes"
VLA_OUT=$O/level0_pi0 VLA_ONLY=original VLA_K=3 VLA_BATCH=9 VLA_VIDEOS=none \
  python -u $S/eval_instructions.py "${PI0_ARGS[@]}" --policy.n_action_steps=10 "${STD[@]}" > ~/level0_pi0.log 2>&1 || die "pi0 niveau 0" ~/level0_pi0.log
cp $O/level0_pi0/episodes.jsonl "$RES/niveau0.jsonl"

python - "$R" <<'PY' | tee "$RES/resume.txt"
import collections, json, math, sys
R = sys.argv[1]
def wilson(k, n, z=1.96):
    p = k/n; c = (p + z*z/(2*n)) / (1 + z*z/n); h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return max(0, 100*(c-h)), min(100, 100*(c+h))
print("LATENCE (lot de 1)")
for f in ("smolvla_public", "pi0"):
    d = json.load(open(f"{R}/results/latence/{f}.json"))
    print(f"  {f:<16} inférence p50 {d['inference']['p50_ms']} ms, p95 {d['inference']['p95_ms']} ms ; boucle p50 {d['boucle']['p50_ms']} ms ; "
          f"{d['params_M']} M param. ; actions par chunk pour 20 Hz : {d['actions_par_chunk_pour_20Hz']} ; {d['gpu']}")
# LIBERO-Plus, tableau par suite, ligne pi0, suite Spatial
REF = {"Camera Viewpoints": 17.8, "Robot Initial States": 6.6, "Language Instructions": 58.8,
       "Light Conditions": 89.7, "Background Textures": 90.7, "Objects Layout": 89.1}
rows = [json.loads(l) for l in open(f"{R}/results/pi0_controle/niveau0.jsonl")]
k = sum(r["success"] for r in rows); lo, hi = wilson(k, len(rows))
print(f"\nPI0 niveau 0 : {k}/{len(rows)} = {100*k/len(rows):.0f} % [{lo:.0f}-{hi:.0f}]")
by = collections.defaultdict(list)
for l in open(f"{R}/results/pi0_controle/niveau1_suffixes.jsonl"):
    r = json.loads(l); by[r["category"]].append(r["success"])
print("\nPI0 niveau 1, avec suffixes\n" + f"  {'Catégorie':<24}{'n':>4}{'nous':>7}   IC 95 %   LIBERO-Plus")
for c, ref in REF.items():
    v = by[c]; lo, hi = wilson(sum(v), len(v))
    print(f"  {c:<24}{len(v):>4}{100*sum(v)/len(v):>5.0f} %  [{lo:.0f}-{hi:.0f}]".ljust(52) + f"{ref} %  {'dans l’intervalle' if lo <= ref <= hi else 'HORS intervalle'}")
PY
cd $R && git add results/latence results/pi0_controle scripts/latency.py scripts/run_pi0_latence.sh && git commit -qm "Latence (SmolVLA, pi0) et contrôle de fidélité pi0" \
  && git pull -q --rebase --autostash && git push -q && echo "Poussé sur GitHub" || echo "Push non fait : résultats dans $R/results"
echo "== $(date) : TERMINÉ"