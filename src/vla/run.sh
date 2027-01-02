#!/usr/bin/env bash
# Our VLA: our VLM (SmolVLM2 weights, frozen) + our action expert, in regression and in flow matching.
#   bash src/vla/run.sh test   a few minutes, every stage on very little data
#   bash src/vla/run.sh all    precompute, both trainings, then LIBERO-Spatial (100 episodes each)
# Runs in the background. Running the same command again resumes at the unfinished stages.
MODE=${1:-}; case "$MODE" in test|all) ;; *) sed -n '2,5p' "$0"; exit 1;; esac
HERE=$(cd "$(dirname "$0")" && pwd); O=$(realpath -m "$HERE/../../outputs"); LOG=$O/vla_$MODE.log; mkdir -p "$O"
if [ -z "${BG:-}" ]; then
  BG=1 nohup bash "$HERE/run.sh" "$MODE" >> "$LOG" 2>&1 < /dev/null &
  echo "STARTED. Follow: tail -f $LOG"; exit 0
fi
die() { echo "FAILED: $1"; exit 1; }
echo "== $(date) : $MODE"
EPISODES=$HERE/../../finetune/episodes/full.json   # all the LIBERO-Spatial demonstrations
source ~/lerobot/.venv/bin/activate; cd ~/lerobot || die "lerobot folder not found"
unset PYTHONPATH LIBERO_CONFIG_PATH; export MUJOCO_GL=egl
python "$HERE/tests/check_expert.py" || die "expert.py"
python "$HERE/tests/check_vlm.py" || die "our VLM differs from SmolVLM2"
if [ "$MODE" = test ]; then D=$O/vla_test_$(date +%H%M%S); DATA=$D/vlm; MAX=640; STEPS=200; K=1; B=5; EXTRA="--eval.max_episode_steps=12"
else D=$O/vla; DATA=$D/vlm; MAX=0; STEPS=10000; K=10; B=20; EXTRA=""; fi

[ -e "$DATA/done.json" ] || python -u "$HERE/precompute.py" "$EPISODES" "$DATA" --max $MAX || die "precompute"
for m in regression flow; do
  [ -e "$D/$m.pt" ] || python -u "$HERE/train.py" "$DATA" "$D/$m.pt" --mode $m --steps $STEPS || die "training $m"
done
for m in regression flow; do
  VLA_EXPERT=$D/$m.pt VLA_OUT=$D/level0_$m VLA_ONLY=original VLA_K=$K VLA_BATCH=$B VLA_VIDEOS=fail python -u "$HERE/evaluate.py" \
    --policy.type=our_vla --env.type=libero --env.task=libero_spatial $EXTRA || die "evaluation $m"
  echo "RESULT $m: $(grep -cE '"success": (true|1)' "$D/level0_$m/episodes.jsonl")/$(wc -l < "$D/level0_$m/episodes.jsonl")"
done
echo "== $(date) : $MODE DONE; free disk $(df -h --output=avail "$O" | tail -1)"
