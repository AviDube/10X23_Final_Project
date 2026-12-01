#!/bin/bash
# PILOT ONLY follow-up 2: V1 unnormalised and V2 annealed weighting (lambda/2), each trained 10k steps then evaluated.
cd /home/avid/gen_air/iVideoGPT; P=../venv/bin/python
for v in "unnorm --unnorm" "anneal --anneal_to 10000"; do
  set -- $v; name=weighted_$1_lam0.5; shift
  $P pilot/train_pilot.py --run weighted --lam_scale 0.5 "$@" --steps 10000 --save_at 2500,5000,10000 > pilot/logs/train_$name.log 2>&1
  echo "$name train rc=$?" >> pilot/logs/followup2.status
  for s in 2500 5000 10000; do
    [ -f pilot/runs/$name/ckpt_$s/DONE ] || continue
    extra=--no_gen; [ $s = 10000 ] && extra=
    $P pilot/eval_pilot.py --name ${name}_$s --ckpt pilot/runs/$name/ckpt_$s $extra >> pilot/logs/eval_$name.log 2>&1
    echo "$name eval $s rc=$?" >> pilot/logs/followup2.status
  done
done
echo ALL_DONE >> pilot/logs/followup2.status
