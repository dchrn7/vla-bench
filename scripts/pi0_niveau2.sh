while pgrep -f "[r]un_pi0_latence" > /dev/null; do sleep 30; done
grep -q "TERMINÉ" ~/run_pi0.log || { echo "premier script non terminé, arrêt"; exit 1; }
O=~/vla-bench/outputs; mkdir -p $O/level2_pi0
cp -n $O/level0_pi0/episodes.jsonl $O/level2_pi0/
source ~/lerobot/.venv/bin/activate; cd ~/lerobot; export MUJOCO_GL=egl
VLA_OUT=$O/level2_pi0 VLA_ONLY=empty,other_task,prefix_please,prefix_polite,vision_black VLA_K=3 VLA_BATCH=9 VLA_VIDEOS=fail \
python -u ~/vla-bench/scripts/eval_instructions.py --policy.path=lerobot/pi0_libero_finetuned_v044 --policy.dtype=bfloat16 \
  --policy.compile_model=false --policy.n_action_steps=10 --env.type=libero --env.task=libero_spatial || exit 1
cd ~/vla-bench && cp $O/level2_pi0/episodes.jsonl results/pi0_controle/niveau2.jsonl && git add results/pi0_controle/niveau2.jsonl \
  && git commit -qm "pi0 au niveau 2 : 5 conditions" && git pull -q --rebase --autostash && git push -q && echo "POUSSÉ"
