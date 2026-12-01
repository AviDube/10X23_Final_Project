#!/bin/bash
# 5090 side: after copies 0-2 (tmux `aug`) finish, build copy 3, pushing every finished copy to the airstation.
cd /home/avid/gen_air/iVideoGPT
R=avidube@100.79.18.5; ST=runs_full/logs/local_aug.status
push() { for k in 0 1 2 3; do f=runs_full/cache_aug/train_tokens_aug$k.npy
  if [ -f $f ] && [ ! -f runs_full/logs/.pushed_$k ]; then rsync -a $f runs_full/cache_aug/aug${k}_meta.json $R:gen_air/iVideoGPT/runs_full/cache_aug/ && touch runs_full/logs/.pushed_$k && echo "$(date +%T) pushed aug$k" >> $ST; fi; done; }
while tmux has-session -t aug 2>/dev/null; do push; sleep 60; done
push
../venv/bin/python runs_full/scripts/build_aug_cache.py --copies 3 --device cuda:0 > runs_full/logs/build_aug_5090_c3.log 2>&1
echo "$(date +%T) copy3 rc=$?" >> $ST
push; echo LOCAL_DONE >> $ST
