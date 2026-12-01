#!/bin/bash
# 5090 job chain (tmux `chain`), strictly one GPU job at a time:
#  1. wait for local copy 3 (run_local_aug.sh LOCAL_DONE); pull copies 4, 5 from the airstation
#  2. wait for airstation baseline_aug/ckpt_10000; pull it; g_aug on all 6 copies (+ dev weight-quality check)
#  3. A' on the augmented cache, 100k steps (Aprime_aug_lam0.5), one resume on crash
#  4. wait for the airstation baseline to finish; pull its checkpoints + log; dev eval of both arms (eval_full.py)
#  5. gated attention pilot (pilot/gated): profile, GPU checks, 10k training (one resume), eval
# Airstation is only READ from (rsync pulls). Status: runs_full/logs/chain.status
cd /home/avid/gen_air/iVideoGPT
PY=../venv/bin/python; R=avidube@100.79.18.5; RR=gen_air/iVideoGPT; ST=runs_full/logs/chain.status; L=runs_full/logs
s() { echo "$(date '+%m-%d %T') $*" >> $ST; }
s "chain start"
until grep -q LOCAL_DONE $L/local_aug.status 2>/dev/null; do sleep 60; done; s "local copies 0-3 done"
for k in 4 5; do
  until ssh -o ConnectTimeout=20 $R "test -f $RR/runs_full/cache_aug/train_tokens_aug$k.npy"; do sleep 120; done
  rsync -a $R:$RR/runs_full/cache_aug/train_tokens_aug$k.npy $R:$RR/runs_full/cache_aug/aug${k}_meta.json runs_full/cache_aug/ && s "pulled aug$k"
done
until ssh -o ConnectTimeout=20 $R "test -f $RR/runs_full/baseline_aug/ckpt_10000/DONE"; do sleep 120; done
mkdir -p runs_full/baseline_aug; rsync -a $R:$RR/runs_full/baseline_aug/ckpt_10000 runs_full/baseline_aug/ && s "pulled baseline_aug ckpt_10000"
K=6 $PY runs_full/scripts/compute_g_aug.py > $L/compute_g_aug.log 2>&1; s "g_aug rc=$?"
DEC=$($PY -c "import json;m=json.load(open('runs_full/weights_aug/g_own_meta.json'));print(m['weight_quality']['decision'] if 'lambda_own' in m else 'MISSING')")
LAM=$($PY -c "import json;print(json.load(open('runs_full/weights_aug/g_own_meta.json')).get('lambda_own_half',''))")
s "weight-quality decision=$DEC lambda_half=$LAM"
if [ "$DEC" = "g_own" ]; then
  for attempt in 1 2; do
    $PY runs_full/scripts/train_aug.py --name Aprime_aug_lam0.5 --loss aprime --K 6 --micro 32 --weights_dir runs_full/weights_aug --lam $LAM \
        >> $L/train_Aprime_aug_lam0.5.log 2>&1
    rc=$?; s "A' aug train attempt $attempt rc=$rc"; [ $rc -eq 0 ] && break
  done
else
  s "A' aug NOT trained: weights failed the quality check or are missing (fallback needs a decision)"
fi
until ssh -o ConnectTimeout=20 $R "grep -q ALL_DONE $RR/runs_full/logs/airstation.status"; do sleep 300; done
for st in 25000 50000 75000 100000; do rsync -a $R:$RR/runs_full/baseline_aug/ckpt_$st runs_full/baseline_aug/; done
rsync -a $R:$RR/runs_full/baseline_aug/train_log.jsonl $R:$RR/runs_full/logs/train_baseline_aug.log runs_full/baseline_aug/; s "pulled baseline_aug checkpoints"
[ -d runs_full/Aprime_aug_lam0.5 ] && { $PY runs_full/scripts/eval_full.py --run Aprime_aug_lam0.5 >> $L/eval_aug.log 2>&1; s "eval Aprime_aug rc=$?"; }
$PY runs_full/scripts/eval_full.py --run baseline_aug >> $L/eval_aug.log 2>&1; s "eval baseline_aug rc=$?"
s "AUG_ARMS_DONE"
# ---- gated attention pilot (only now: the 5090's A' run is finished)
$PY pilot/gated/train_gated.py --profile > pilot/logs/gated_profile.log 2>&1; s "gated profile rc=$?"
$PY pilot/gated/check_gated.py --device cuda > pilot/logs/gated_checks_gpu.log 2>&1; s "gated GPU checks rc=$?"
OK=$($PY -c "import json;c=json.load(open('pilot/gated/checks.json'));print(all(c[k]['passed'] for k in ('check1_noop','check2_grads','check3_checksum','check4_params')))")
if [ "$OK" = "True" ]; then
  for attempt in 1 2; do
    $PY pilot/gated/train_gated.py >> pilot/logs/train_gated_attn.log 2>&1; rc=$?; s "gated train attempt $attempt rc=$rc"; [ $rc -eq 0 ] && break
  done
  $PY pilot/gated/eval_gated.py > pilot/logs/eval_gated.log 2>&1; s "gated eval rc=$?"
else
  s "gated checks FAILED: not training"
fi
s "CHAIN_DONE"
