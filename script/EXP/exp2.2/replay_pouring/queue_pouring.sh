#!/usr/bin/env bash
# Pouring job queue (E0 rerun control, E1 nominal, E2 partner). Skips finished outputs.
set -u
R=$(cd "$(dirname "$0")/../../../.." && pwd); O=$R/outputs/exp2.2/replay_fixed_motion_E0_E4; P=${PYTHON:-python}; I=$R/script/EXP/exp2.1/interaction_process
M=$R/outputs/exp2.1/pouring_unified1792_5seed
cd $R
if [ ! -f $O/E0/pouring_rerun/oracle/episodes.csv ]; then
  $P -u $I/collect_dynamic_pouring.py --panel $O/selfreplay_pouring_seed42_oracle_panel.npz --model-manifest $M/model_seed42.json --output-dir $O/E0/pouring_rerun --num-envs 68 --seed 42 --no-scenes --snapshot-stride 1000 --particle-stride 0 > $O/E0_pouring_rerun.log 2>&1 || echo "FAILED E0 pouring" >> $O/queue_pouring.status
fi
for exp in E1 E2; do for s in 42 43 44 45 46; do for m in blind_all oracle; do
  name=${exp}_pouring_seed${s}_${m}
  [ -f $O/$exp/$name/$m/episodes.csv ] && continue
  $P -u $I/collect_replay.py --task pouring --panel $O/$exp/${name}_panel.npz --replay-spec $O/$exp/${name}_spec.npz --output-dir $O/$exp/$name --model-manifest $M/model_seed${s}.json --model $m --num-envs 512 --seed 42 --no-scenes > $O/$exp/$name.log 2>&1 && echo "done $name $(date +%T)" >> $O/queue_pouring.status || echo "FAILED $name" >> $O/queue_pouring.status
done; done; done
echo "QUEUE COMPLETE $(date +%T)" >> $O/queue_pouring.status
