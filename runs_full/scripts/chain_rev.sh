#!/bin/bash
# Q4 overnight chain (2026-12-01): wait for both reversed runs, pull rev_free from the airstation (model weights of every
# checkpoint + logs; train_state.pt left there), then on the 5090: eval_rev.py smoke (16 clips) and, only if it passes,
# the full eval. Waits match exact files only; every wait has a heartbeat and a stall exit. Airstation is only read from.
cd /home/avid/gen_air/iVideoGPT
PY=../venv/bin/python; R=avidube@100.79.18.5; RR=gen_air/iVideoGPT; ST=runs_full/logs/rev_chain.status; L=runs_full/logs; HB=$L/rev_chain.heartbeat
s() { echo "$(date '+%m-%d %T') $*" >> $ST; }
hb() { echo "$(date '+%m-%d %T') waiting: $*" > $HB; }
rq() { ssh -o ConnectTimeout=20 -o BatchMode=yes $R "$@"; }
age() { echo $(( $(date +%s) - $(stat -c %Y "$1" 2>/dev/null || echo 0) )); }
s "rev chain start"

# 1. local rev_cond done (or its log silent > 1 h: stop)
until [ -f runs_full/rev_cond/ckpt_100000/DONE ]; do
  hb "rev_cond ckpt_100000"
  [ "$(age runs_full/rev_cond/train_log.jsonl)" -gt 3600 ] && { s "rev_cond log silent > 1 h: STOP"; exit 1; }
  sleep 120; done
s "rev_cond 100k done"

# 2. airstation rev_free done (or its log silent > 1 h: stop)
until rq "test -f $RR/runs_full/rev_free/ckpt_100000/DONE"; do
  hb "rev_free ckpt_100000"
  A=$(rq "echo \$(( \$(date +%s) - \$(stat -c %Y $RR/runs_full/rev_free/train_log.jsonl) ))")
  [ "${A:-0}" -gt 3600 ] 2>/dev/null && { s "rev_free log silent ${A}s: STOP"; exit 1; }
  sleep 120; done
s "rev_free 100k done"
for t in 1 2 3 4 5; do
  rsync -a --include='ckpt_*/' --include='model.safetensors' --include='DONE' --include='train_log.jsonl' --include='loss_check.json' --exclude='*' \
    $R:$RR/runs_full/rev_free/ runs_full/rev_free/ && rsync -a $R:$RR/runs_full/logs/train_rev_free.log runs_full/logs/ && break
  s "rsync try $t failed"; sleep 60; done
[ -f runs_full/rev_free/ckpt_100000/DONE ] && s "pulled rev_free" || { s "pull rev_free FAILED: STOP"; exit 1; }

# 3. evals on the 5090 (only when no other python job is on it)
n=0; while nvidia-smi --query-compute-apps=process_name --format=csv,noheader | grep -q python; do
  hb "GPU free"; n=$((n+1)); [ $n -ge 120 ] && { s "GPU busy 2 h: STOP"; exit 1; }; sleep 60; done
$PY runs_full/scripts/eval_rev.py --smoke 16 > $L/eval_rev_smoke.log 2>&1; rc=$?; s "eval smoke rc=$rc"
[ $rc -eq 0 ] || { s "smoke failed: full eval NOT run (see eval_rev_smoke.log)"; exit 1; }
$PY runs_full/scripts/eval_rev.py --step 100000 > $L/eval_rev.log 2>&1; s "eval full rc=$?"
echo "$(date '+%m-%d %T') finished" > $HB
s "REV_CHAIN_DONE"
