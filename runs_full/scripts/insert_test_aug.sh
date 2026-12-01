#!/bin/bash
# Runs eval_test_aug.py (test set, user-requested 2026-11-18) between the chain's aug-arm dev evals and the gated pilot,
# without restarting chain_5090_v2.sh (A' aug is its child). Method: when the chain logs "eval Aprime_aug rc=" (the
# baseline_aug dev eval is then running), SIGSTOP the chain's bash; its running child continues and finishes. Once the
# chain has no child and the GPU has no python job, run the test eval, then SIGCONT the chain (also on any exit).
# If the pause point is missed, the test eval runs after CHAIN_DONE instead. Status lines go to chain.status.
cd /home/avid/gen_air/iVideoGPT
PY=../venv/bin/python; ST=runs_full/logs/chain.status; L=runs_full/logs
s() { echo "$(date '+%m-%d %T') [test-insert] $*" >> $ST; }
CP=$(pgrep -f -x '/bin/bash runs_full/scripts/chain_5090_v2.sh')
[ -n "$CP" ] || { s "chain_5090_v2.sh not found: abort"; exit 1; }
s "watching chain pid $CP"
STOPPED=0
trap '[ $STOPPED -eq 1 ] && kill -CONT $CP && s "chain resumed"' EXIT
while true; do
  if grep -q 'eval Aprime_aug rc=' $ST && ! grep -q 'AUG_ARMS_DONE' $ST; then kill -STOP $CP && STOPPED=1; s "chain paused after A' aug dev eval"; break; fi
  if grep -q 'AUG_ARMS_DONE' $ST; then s "pause point missed: test eval will run after CHAIN_DONE"
    until grep -q CHAIN_DONE $ST || ! kill -0 $CP 2>/dev/null; do sleep 30; done; break; fi
  kill -0 $CP 2>/dev/null || { s "chain exited before the pause point"; break; }
  sleep 5
done
while [ $STOPPED -eq 1 ] && [ -n "$(ps --ppid $CP -o stat= | grep -v Z)" ]; do sleep 10; done   # baseline_aug dev eval still running (a finished child stays a zombie while the chain is paused)
while nvidia-smi --query-compute-apps=process_name --format=csv,noheader | grep -q python; do sleep 10; done
for c in runs_full/Aprime_aug_lam0.5/ckpt_100000 runs_full/baseline_aug/ckpt_100000 runs_full/Aprime_own_lam0.5/ckpt_100000; do
  [ -f $c/model.safetensors ] || { s "missing $c/model.safetensors: test eval skipped"; exit 1; }; done
s "test eval start"
$PY runs_full/scripts/eval_test_aug.py > $L/eval_test_aug.log 2>&1; s "test eval rc=$?"
