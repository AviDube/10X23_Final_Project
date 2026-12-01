#!/bin/bash
# PILOT ONLY - Plan B: train B_distance and B_uniform (10k steps each, retry once from last checkpoint), then evaluate.
cd /home/avid/gen_air/iVideoGPT; P=../venv/bin/python; S=pilot/logs/planB.status
for r in B_distance B_uniform; do
  for attempt in 1 2; do
    $P pilot/planB/train_planB.py --run $r >> pilot/logs/train_$r.log 2>&1; rc=$?
    echo "$(date +%T) $r train attempt $attempt rc=$rc" >> $S
    [ -f pilot/runs/$r/ckpt_10000/DONE ] && break
  done
done
while [ ! -f pilot/planB/eval_planB.py ]; do sleep 60; done
$P pilot/planB/eval_planB.py --all >> pilot/logs/eval_planB.log 2>&1; echo "$(date +%T) eval rc=$?" >> $S
$P pilot/planB/fvd_planB.py >> pilot/logs/fvd_planB.log 2>&1; echo "$(date +%T) fvd rc=$?" >> $S
echo ALL_DONE >> $S
