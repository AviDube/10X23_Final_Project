#!/bin/bash
# FULL RUN launcher (runs in tmux session `full`): waits for g_own, dead-code check, 100k A' training (one resume on
# crash), then dev evaluation + summary. Status lines go to runs_full/logs/full.status.
cd /home/avid/gen_air/iVideoGPT
PY=../venv/bin/python
ST=runs_full/logs/full.status
L=runs_full/logs
echo "$(date +%T) launcher start" >> $ST
while ! grep -q lambda_own runs_full/weights/g_own_meta.json 2>/dev/null; do
  if ! pgrep -f "scripts/compute_g_own.py" > /dev/null; then echo "$(date +%T) g_own job not running and no lambda_own: abort" >> $ST; exit 1; fi
  sleep 30
done
echo "$(date +%T) g_own ready" >> $ST
$PY runs_full/scripts/dead_code_rate.py > $L/dead_code_rate.log 2>&1; echo "$(date +%T) dead_code rc=$?" >> $ST
for attempt in 1 2; do
  $PY runs_full/scripts/train_full.py >> $L/train_Aprime_own_lam0.5.log 2>&1
  rc=$?; echo "$(date +%T) train attempt $attempt rc=$rc" >> $ST
  [ $rc -eq 0 ] && break
done
RUN=$(ls -d runs_full/Aprime_* | head -1 | xargs basename)
$PY runs_full/scripts/eval_full.py --run $RUN >> $L/eval_full.log 2>&1; echo "$(date +%T) eval rc=$?" >> $ST
echo ALL_DONE >> $ST
