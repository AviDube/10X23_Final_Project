#!/bin/bash
# Airstation (2x RTX 5080) launcher, tmux session `aug`: build augmented copies $COPIES0 on GPU 0 and $COPIES1 on GPU 1,
# wait until all K copies exist (the 5090's copies are rsynced in), then the 100k baseline on both GPUs (DDP),
# one resume on crash. Status: runs_full/logs/airstation.status
cd ~/gen_air/iVideoGPT
PY=../venv/bin/python; K=${K:-7}; ST=runs_full/logs/airstation.status; L=runs_full/logs
mkdir -p $L
export BAIR_TRAIN_DIR=$HOME/gen_air/bair_preprocessed/train
echo "$(date +%T) start K=$K copies0=$COPIES0 copies1=$COPIES1" >> $ST
$PY runs_full/scripts/build_aug_cache.py --copies $COPIES0 --device cuda:0 --workers 14 --chunk 30 > $L/build_aug_gpu0.log 2>&1 &
P0=$!
$PY runs_full/scripts/build_aug_cache.py --copies $COPIES1 --device cuda:1 --workers 14 --chunk 30 > $L/build_aug_gpu1.log 2>&1 &
P1=$!
wait $P0; echo "$(date +%T) build gpu0 rc=$?" >> $ST
wait $P1; echo "$(date +%T) build gpu1 rc=$?" >> $ST
for k in $(seq 0 $((K-1))); do
  while [ ! -f runs_full/cache_aug/train_tokens_aug$k.npy ]; do sleep 60; done
done
echo "$(date +%T) all $K copies present" >> $ST
for attempt in 1 2; do
  $PY -m torch.distributed.run --nproc_per_node 2 runs_full/scripts/train_aug.py --name baseline_aug --loss baseline --K $K --micro 16 \
      >> $L/train_baseline_aug.log 2>&1
  rc=$?; echo "$(date +%T) train attempt $attempt rc=$rc" >> $ST
  [ $rc -eq 0 ] && break
done
echo ALL_DONE >> $ST
