R=~/vla-bench; O=$R/outputs; unset VLA_ONLY VLA_K VLA_LIMIT VLA_SMOKE VLA_SUBSET
K=$(grep -cE '"success": (true|1)' $O/level0_pi05/episodes.jsonl); echo "pi0.5 niveau 0 : $K/30"
[ "$K" -ge 28 ] || { echo "moins de 28/30 : niveau 1 non lancé"; exit 1; }
source ~/lerobot/.venv-plus/bin/activate; cd ~/lerobot; export MUJOCO_GL=egl VLA_CLEAN_INSTR=1
P="--policy.path=lerobot/pi05_libero_finetuned_v044 --policy.dtype=bfloat16 --policy.compile_model=false --policy.n_action_steps=10 --env.type=libero_plus --env.task=libero_spatial"
rm -rf $O/smoke_pi05_plus
VLA_OUT=$O/smoke_pi05_plus VLA_SMOKE=1 VLA_BATCH=7 VLA_VIDEOS=none python -u $R/scripts/eval_batched.py $P --eval.max_episode_steps=20 > ~/smoke_pi05_plus.log 2>&1
[ "$(cat $O/smoke_pi05_plus/episodes.jsonl 2>/dev/null | wc -l)" = 7 ] || { echo "ÉCHEC du test court"; tail -5 ~/smoke_pi05_plus.log; exit 1; }
echo "test court OK, niveau 1 lancé"
VLA_OUT=$O/level1_pi05 VLA_BATCH=8 VLA_VIDEOS=fail python -u $R/scripts/eval_batched.py $P > ~/level1_pi05.log 2>&1 || { echo "ÉCHEC du niveau 1"; tail -5 ~/level1_pi05.log; exit 1; }
mkdir -p $R/results/pi05_controle; cp $O/level0_pi05/episodes.jsonl $R/results/pi05_controle/niveau0.jsonl; cp $O/level1_pi05/episodes.jsonl $R/results/pi05_controle/niveau1.jsonl
python - <<'PY'
import json, os, collections
ref = {"Camera Viewpoints": 78.4, "Robot Initial States": 73.6, "Language Instructions": 80.8, "Light Conditions": 96.2, "Background Textures": 94.1, "Sensor Noise": 89.0, "Objects Layout": 84.5}
d = collections.defaultdict(list)
for l in open(os.path.expanduser("~/vla-bench/results/pi05_controle/niveau1.jsonl")):
    r = json.loads(l); d[r["category"]].append(bool(r["success"]))
for c, x in ref.items(): print(f"{c:<24}{sum(d[c]):>3}/{len(d[c]):<4} publié {x} %")
print("TOTAL", sum(map(sum, d.values())), "/", sum(map(len, d.values())), " attendu environ 85 %")
PY
cd $R && git add results/pi05_controle && git commit -qm "pi0.5 : niveaux 0 et 1" && git pull -q --rebase --autostash && git push -q && echo "POUSSÉ"
