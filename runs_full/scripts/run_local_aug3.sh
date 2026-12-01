#!/bin/bash
# Resume of run_local_aug.sh after its wait loop hung (tmux "aug" prefix-matched "augpush"). Builds copy 3, pushes, LOCAL_DONE.
cd /home/avid/gen_air/iVideoGPT
R=avidube@100.79.18.5; ST=runs_full/logs/local_aug.status
push() { for k in 0 1 2 3; do f=runs_full/cache_aug/train_tokens_aug$k.npy
  if [ -f $f ] && [ ! -f runs_full/logs/.pushed_$k ]; then rsync -a $f runs_full/cache_aug/aug${k}_meta.json $R:gen_air/iVideoGPT/runs_full/cache_aug/ && touch runs_full/logs/.pushed_$k && echo "$(date +%T) pushed aug$k" >> $ST; fi; done; }
echo "$(date +%T) copy3 start (wait loop had hung on tmux prefix match)" >> $ST
../venv/bin/python runs_full/scripts/build_aug_cache.py --copies 3 --device cuda:0 > runs_full/logs/build_aug_5090_c3.log 2>&1
echo "$(date +%T) copy3 rc=$?" >> $ST
push; echo LOCAL_DONE >> $ST
