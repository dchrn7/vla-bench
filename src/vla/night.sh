#!/usr/bin/env bash
# Evening runs, after "run.sh all": LIBERO-Plus and latency of our VLA, then two SmolVLA runs still missing.
#   bash src/vla/night.sh
# Runs in the background. Running the same command again resumes where it stopped.
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(realpath "$HERE/../.."); O=$ROOT/outputs; D=$O/vla; LOG=$O/night.log
if [ -z "${BG:-}" ]; then
  flock -n "$O/night.lock" true || { echo "ALREADY RUNNING. Follow: tail -f $LOG"; exit 1; }
  BG=1 nohup bash "$HERE/night.sh" >> "$LOG" 2>&1 < /dev/null &
  echo "STARTED. Follow: tail -f $LOG"; exit 0
fi
exec 9> "$O/night.lock"; flock -n 9 || exit 1
die() { echo "FAILED: $1"; exit 1; }
count() { cat "$1/episodes.jsonl" 2>/dev/null | wc -l; }
ok() { grep -cE '"success": (true|1)' "$1/episodes.jsonl" 2>/dev/null; }
env_std() { unset PYTHONPATH LIBERO_CONFIG_PATH; source ~/lerobot/.venv/bin/activate; cd ~/lerobot || die "lerobot folder"; }
env_plus() { unset PYTHONPATH LIBERO_CONFIG_PATH; source ~/lerobot/.venv-plus/bin/activate; cd ~/lerobot || die "lerobot folder"; }
unset VLA_ONLY VLA_LIMIT VLA_SMOKE VLA_SUBSET VLA_STEPS VLA_EXEC; export MUJOCO_GL=egl VLA_HERE=$HERE VLA_ROOT=$ROOT
PLUS="--env.type=libero_plus --env.task=libero_spatial"; STD="--env.type=libero --env.task=libero_spatial"
echo "== $(date) : start"
for f in "$D/regression.pt" "$D/flow.pt"; do [ -s "$f" ] || die "$f not found"; done

# 1. Short test: one variant per category, 20 steps
env_plus
python -c "import torch, sys; sys.exit(not torch.cuda.is_available())" || die "no GPU: sudo reboot, then run this again"
T=$O/night_test_$(date +%H%M%S)
for m in regression flow; do
  VLA_EXPERT=$D/$m.pt VLA_SCRIPT=eval_batched VLA_OUT=$T/$m VLA_SMOKE=1 VLA_CLEAN_INSTR=1 VLA_BATCH=8 VLA_VIDEOS=none \
    python -u "$HERE/evaluate.py" --policy.type=our_vla $PLUS --eval.max_episode_steps=20 || die "short test $m"
  [ "$(count "$T/$m")" -eq 7 ] || die "short test $m: 7 episodes expected, $(count "$T/$m") found"
done
echo "SHORT TEST OK"

# 2. Latency, one observation at a time (a few minutes)
env_std
latency() {  # mode, Euler steps
  local out=$D/latency_$1_$2; [ -e "$out/latency.json" ] && return; mkdir -p "$out"
  VLA_EXPERT=$D/$1.pt VLA_STEPS=$2 VLA_OUT=$out VLA_LAT_OUT=$out/latency.json python -u - --policy.type=our_vla $STD <<'PY'
import os, sys
sys.path[:0] = [os.environ["VLA_HERE"], os.environ["VLA_ROOT"] + "/scripts"]
import evaluate, latency
evaluate.OurVLAConfig.n_action_steps, evaluate.OurVLAConfig.chunk_size = 1, 50
latency.make_policy = evaluate.make_our_policy
latency.make_pre_post_processors = lambda **kwargs: (evaluate.Untouched(), evaluate.Untouched())
latency.init_logging()
latency.main()
PY
}
latency regression 1 || echo "FAILED: latency regression"
for n in 10 3 1; do latency flow $n || echo "FAILED: latency flow $n"; done

# 3. LIBERO-Plus: the same 175 variants and settings as the other models
env_plus
for m in regression flow; do
  VLA_EXPERT=$D/$m.pt VLA_SCRIPT=eval_batched VLA_OUT=$D/level1_$m VLA_CLEAN_INSTR=1 VLA_BATCH=8 VLA_VIDEOS=fail \
    python -u "$HERE/evaluate.py" --policy.type=our_vla $PLUS || echo "FAILED: level 1 $m"
  echo "RESULT level 1 $m: $(ok "$D/level1_$m")/$(count "$D/level1_$m")"
done

# 4. SmolVLA runs still missing: control without delay (1 step, 2 actions per decision), then 10 demonstrations on LIBERO-Plus
P() { echo "--policy.path=$O/finetune_$1/checkpoints/018000/pretrained_model --policy.n_action_steps=1"; }
env_std
VLA_DELAY=0 VLA_EXEC=2 VLA_ONLY=original VLA_K=10 VLA_BATCH=20 VLA_VIDEOS=fail VLA_OUT=$O/level0_full_pas1_exec2 \
  python -u "$ROOT/scripts/eval_delay.py" $(P full) --policy.num_steps=1 $STD || echo "FAILED: control 1 step, 2 actions"
echo "RESULT control 1 step, 2 actions: $(ok "$O/level0_full_pas1_exec2")/$(count "$O/level0_full_pas1_exec2")"
env_plus
VLA_CLEAN_INSTR=1 VLA_BATCH=8 VLA_VIDEOS=fail VLA_OUT=$O/level1_10 \
  python -u "$ROOT/scripts/eval_batched.py" $(P 10) $PLUS || echo "FAILED: level 1, 10 demonstrations"
echo "RESULT level 1, 10 demonstrations: $(ok "$O/level1_10")/$(count "$O/level1_10")"

# 5. Copies for Git and summary
R=$ROOT/results/vla; mkdir -p "$R" "$ROOT/results/finetune"
for m in regression flow; do for l in 0 1; do cp "$D/level${l}_$m/episodes.jsonl" "$R/${m}_level$l.jsonl"; done; done
for x in regression_1 flow_10 flow_3 flow_1; do cp "$D/latency_$x/latency.json" "$R/latency_$x.json"; done
cp "$O/level1_10/episodes.jsonl" "$ROOT/results/finetune/10_level1.jsonl"
cp "$O/level0_full_pas1_exec2/episodes.jsonl" "$ROOT/results/finetune/full_level0_pas1_exec2.jsonl"
python - <<'PY' | tee "$R/summary.txt"
import collections, json, math, os
O = os.environ["VLA_ROOT"] + "/outputs"
def load(path):
    path = f"{O}/{path}/episodes.jsonl"
    if not os.path.exists(path):
        return {}
    rows = [json.loads(l) for l in open(path) if l.strip()]
    return {str(r["key"] if "key" in r else r["task_id"]): r for r in rows}
def rate(rows):
    n, k, z = len(rows), sum(bool(r["success"]) for r in rows), 1.96
    if not n:
        return "missing"
    c, h, d = k/n + z*z/2/n, z*math.sqrt(k/n*(1-k/n)/n + z*z/4/n/n), 1 + z*z/n
    return f"{k}/{n} = {100*k/n:.0f} % [{100*(c-h)/d:.0f}-{100*(c+h)/d:.0f}]"
def compare(name, a, b):
    both = set(a) & set(b)
    x = sum(bool(a[i]["success"]) and not b[i]["success"] for i in both)
    y = sum(bool(b[i]["success"]) and not a[i]["success"] for i in both)
    p = min(1, 2 * sum(math.comb(x+y, i) for i in range(min(x, y) + 1)) / 2**(x+y)) if x + y else 1
    print(f"  {name}: {x} only first, {y} only second, McNemar p = {p:.2g} ({len(both)} pairs)")
runs = {"regression": "vla/level{}_regression", "flow": "vla/level{}_flow", "my SmolVLA": "level{}_full"}
for level in (0, 1):
    r = {n: load(p.format(level)) for n, p in runs.items()}
    print(f"LEVEL {level}")
    for n, rows in r.items():
        print(f"  {n:<12} {rate(list(rows.values()))}")
    compare("regression vs flow", r["regression"], r["flow"])
    compare("flow vs my SmolVLA", r["flow"], r["my SmolVLA"])
    if level == 1:
        for c in sorted({x["category"] for x in r["flow"].values() if "category" in x}):
            print(f"  {c:<26}" + "".join(f"{n} {sum(bool(x['success']) for x in rows.values() if x.get('category') == c):>2}   " for n, rows in r.items()))
print("LATENCY (median)")
for x in ("regression_1", "flow_10", "flow_3", "flow_1"):
    p = f"{O}/vla/latency_{x}/latency.json"
    print(f"  {x:<13}", f"{json.load(open(p))['inference']['p50_ms']} ms" if os.path.exists(p) else "missing")
print("SMOLVLA")
print("  10 demonstrations, level 1     ", rate(list(load("level1_10").values())))
print("  1 step, 2 actions, no delay    ", rate(list(load("level0_full_pas1_exec2").values())))
PY
echo "== $(date) : NIGHT DONE; free disk $(df -h --output=avail "$O" | tail -1)"