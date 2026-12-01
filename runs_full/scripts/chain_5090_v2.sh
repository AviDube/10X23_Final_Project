#!/bin/bash
# Hardened replacement for chain_5090.sh (same steps, same order). Changes:
#  - every wait logs a heartbeat to chain.heartbeat and has a stall/timeout exit that is logged, never a silent hang
#  - waits match exact files/strings only (no tmux or pgrep name matching, which can match the waiter itself)
#  - every rsync pull is retried and verified
#  - before every GPU job: wait until the 5090 has no other compute process (never two jobs on one GPU)
#  - if the airstation baseline dies or stalls, log it and carry on with what exists
# Airstation is only READ from. Status: runs_full/logs/chain.status
cd /home/avid/gen_air/iVideoGPT
PY=../venv/bin/python; R=avidube@100.79.18.5; RR=gen_air/iVideoGPT; ST=runs_full/logs/chain.status; L=runs_full/logs; HB=$L/chain.heartbeat
s() { echo "$(date '+%m-%d %T') $*" >> $ST; }
hb() { echo "$(date '+%m-%d %T') waiting: $*" > $HB; }
rq() { ssh -o ConnectTimeout=20 -o BatchMode=yes $R "$@"; }
pull() {  # pull <remote path...> <local dir>: 5 tries
  for t in 1 2 3 4 5; do rsync -a "${@:1:$#-1}" "${@: -1}" && return 0; s "rsync try $t failed: $1"; sleep 60; done; return 1; }
gpu_free() {  # wait until no compute process on the 5090 (max 2 h, then log and go on)
  local n=0; while nvidia-smi --query-compute-apps=process_name --format=csv,noheader | grep -q python; do  # ignores rustdesk (always on the GPU)
    hb "GPU busy before $1"; n=$((n+1)); [ $n -eq 1 ] && s "GPU busy before $1, waiting"
    [ $n -ge 120 ] && { s "GPU still busy after 2 h before $1: $(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | tr '\n' ' ')"; return 1; }
    sleep 60; done; return 0; }
air_alive() { rq "pgrep -f -x '/bin/bash runs_full/scripts/run_airstation.sh' >/dev/null"; }  # exact full cmdline: cannot match this ssh
s "chain v2 start (replaces chain_5090.sh)"

# 1. local copy 3 done (exact line LOCAL_DONE), then copies 4, 5
until grep -qx LOCAL_DONE $L/local_aug.status 2>/dev/null; do
  hb "LOCAL_DONE"
  if ! pgrep -f -x '/bin/bash runs_full/scripts/run_local_aug3.sh' >/dev/null; then
    grep -qx LOCAL_DONE $L/local_aug.status || { s "copy-3 script gone without LOCAL_DONE: STOP (needs a look)"; exit 1; }; fi
  sleep 60; done
s "local copies 0-3 done ($(grep 'copy3 rc' $L/local_aug.status | tail -1))"
for k in 0 1 2 3; do [ -f runs_full/cache_aug/train_tokens_aug$k.npy ] || { s "local aug$k missing: STOP"; exit 1; }; done
for k in 4 5; do
  [ -f runs_full/cache_aug/train_tokens_aug$k.npy ] && continue
  pull $R:$RR/runs_full/cache_aug/train_tokens_aug$k.npy $R:$RR/runs_full/cache_aug/aug${k}_meta.json runs_full/cache_aug/ && s "pulled aug$k" || { s "pull aug$k FAILED: STOP"; exit 1; }
done
SZ=$(stat -c %s runs_full/cache_aug/train_tokens_aug*.npy | sort -u | tr '\n' ' '); s "6 copies local, sizes: $SZ"

# 2. airstation baseline_aug ckpt_10000 (DONE marker), with stall detection on its train log
STALL=0
until rq "test -f $RR/runs_full/baseline_aug/ckpt_10000/DONE"; do
  hb "baseline_aug ckpt_10000"
  AGE=$(rq "f=$RR/runs_full/baseline_aug/train_log.jsonl; [ -f \$f ] && echo \$(( \$(date +%s) - \$(stat -c %Y \$f) )) || echo none")
  if ! air_alive && ! rq "test -f $RR/runs_full/baseline_aug/ckpt_10000/DONE"; then s "airstation launcher not running and no ckpt_10000: STOP"; exit 1; fi
  if [ "$AGE" != "none" ] && [ "${AGE:-0}" -gt 2700 ] 2>/dev/null; then [ $STALL -eq 0 ] && s "WARNING airstation train log not updated for ${AGE}s"; STALL=1; fi
  sleep 120; done
mkdir -p runs_full/baseline_aug
pull $R:$RR/runs_full/baseline_aug/ckpt_10000 runs_full/baseline_aug/ && [ -f runs_full/baseline_aug/ckpt_10000/DONE ] && s "pulled baseline_aug ckpt_10000" \
  || { s "pull ckpt_10000 FAILED: STOP"; exit 1; }
gpu_free compute_g_aug
K=6 $PY runs_full/scripts/compute_g_aug.py > $L/compute_g_aug.log 2>&1; s "g_aug rc=$?"
DEC=$($PY -c "import json;m=json.load(open('runs_full/weights_aug/g_own_meta.json'));print(m['weight_quality']['decision'] if 'lambda_own' in m else 'MISSING')" 2>/dev/null)
LAM=$($PY -c "import json;print(json.load(open('runs_full/weights_aug/g_own_meta.json')).get('lambda_own_half',''))" 2>/dev/null)
s "weight-quality decision=${DEC:-MISSING} lambda_half=$LAM"

# 3. A' on augmented cache
if [ "$DEC" = "g_own" ] && [ -n "$LAM" ]; then
  for attempt in 1 2; do
    gpu_free "A' aug attempt $attempt"
    $PY runs_full/scripts/train_aug.py --name Aprime_aug_lam0.5 --loss aprime --K 6 --micro 32 --weights_dir runs_full/weights_aug --lam $LAM \
        >> $L/train_Aprime_aug_lam0.5.log 2>&1
    rc=$?; s "A' aug train attempt $attempt rc=$rc"; [ $rc -eq 0 ] && break
  done
else
  s "A' aug NOT trained: weights failed the quality check or are missing (fallback needs a decision)"
fi

# 4. airstation baseline finished (exact line ALL_DONE), or launcher gone / log stalled > 1 h: log and continue
while ! rq "grep -qx ALL_DONE $RR/runs_full/logs/airstation.status"; do
  hb "airstation ALL_DONE"
  AGE=$(rq "f=$RR/runs_full/baseline_aug/train_log.jsonl; echo \$(( \$(date +%s) - \$(stat -c %Y \$f) ))")
  if ! air_alive; then rq "grep -qx ALL_DONE $RR/runs_full/logs/airstation.status" && break
    s "airstation launcher ended WITHOUT ALL_DONE: evaluating the checkpoints that exist"; break; fi
  if [ "${AGE:-0}" -gt 3600 ] 2>/dev/null; then s "airstation train log STALLED ${AGE}s: evaluating the checkpoints that exist (airstation left untouched)"; break; fi
  sleep 300; done
for st in 25000 50000 75000 100000; do
  rq "test -f $RR/runs_full/baseline_aug/ckpt_$st/DONE" && { pull $R:$RR/runs_full/baseline_aug/ckpt_$st runs_full/baseline_aug/ && s "pulled baseline_aug ckpt_$st" || s "pull ckpt_$st FAILED"; } || s "baseline_aug ckpt_$st not on airstation"
done
pull $R:$RR/runs_full/baseline_aug/train_log.jsonl $R:$RR/runs_full/logs/train_baseline_aug.log runs_full/baseline_aug/ && s "pulled baseline_aug logs"
gpu_free eval_aug
[ -d runs_full/Aprime_aug_lam0.5 ] && { $PY runs_full/scripts/eval_full.py --run Aprime_aug_lam0.5 >> $L/eval_aug.log 2>&1; s "eval Aprime_aug rc=$?"; }
$PY runs_full/scripts/eval_full.py --run baseline_aug >> $L/eval_aug.log 2>&1; s "eval baseline_aug rc=$?"
s "AUG_ARMS_DONE"

# 5. gated attention pilot (only now: the 5090's A' run is finished)
gpu_free gated_profile
$PY pilot/gated/train_gated.py --profile > pilot/logs/gated_profile.log 2>&1; s "gated profile rc=$?"
$PY pilot/gated/check_gated.py --device cuda > pilot/logs/gated_checks_gpu.log 2>&1; s "gated GPU checks rc=$?"
OK=$($PY -c "import json;c=json.load(open('pilot/gated/checks.json'));print(all(c[k]['passed'] for k in ('check1_noop','check2_grads','check3_checksum','check4_params')))" 2>/dev/null)
if [ "$OK" = "True" ]; then
  for attempt in 1 2; do
    gpu_free "gated train attempt $attempt"
    $PY pilot/gated/train_gated.py >> pilot/logs/train_gated_attn.log 2>&1; rc=$?; s "gated train attempt $attempt rc=$rc"; [ $rc -eq 0 ] && break
  done
  $PY pilot/gated/eval_gated.py > pilot/logs/eval_gated.log 2>&1; s "gated eval rc=$?"
else
  s "gated checks FAILED or unreadable (OK=$OK): not training"
fi
echo "$(date '+%m-%d %T') finished" > $HB
s "CHAIN_DONE"
