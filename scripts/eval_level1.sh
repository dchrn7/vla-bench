#!/usr/bin/env bash
# Niveau 1 : une politique sur le sous-ensemble stratifié LIBERO-Plus Spatial.
# Usage : bash scripts/eval_level1.sh [policy] [nom] [options lerobot en plus...]
set -euo pipefail
POLICY=${1:-HuggingFaceVLA/smolvla_libero}
NAME=${2:-smolvla_public}
N_PAR=${N_PAR:-4}
IDS=$(python -c "import json,os; print(json.dumps(json.load(open(os.path.expanduser('~/vla-bench/configs/spatial_subset.json')))['task_ids']).replace(' ',''))")
mkdir -p ~/vla-bench/outputs
OUT=~/vla-bench/outputs/level1_${NAME}_$(date +%Y%m%d_%H%M)
lerobot-eval \
  --policy.path="$POLICY" \
  --env.type=libero_plus \
  --env.task=libero_spatial \
  --env.task_ids="$IDS" \
  --env.max_parallel_tasks="$N_PAR" \
  --eval.batch_size=1 \
  --eval.n_episodes=1 \
  --output_dir="$OUT" \
  "${@:3}" 2>&1 | tee "$OUT.log"
