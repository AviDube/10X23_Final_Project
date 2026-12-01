"""Unattended overnight driver for the whole pilot (run inside tmux or nohup).

Usage (from anywhere):  python pilot/run_all.py
Stages (each a subprocess, logged to pilot/logs/<stage>.log; progress in pilot/logs/run_all.log):
  0. wait for pilot/cache/meta.json (build_cache.py), then compute_g.py if g_meta.json is missing
  1. disk check (needs >= 30 GB free)
  2. P0 profiling: 200 steps at batch 64, micro-batch 64 -> 32 -> 16 -> 8 until one fits
  3. time budget: if 3 x steps x step_time > 6 h, all three runs get the same smaller step count
     (multiple of 500), checkpoints at 25 / 50 / 100 %. Written to pilot/results/schedule.json
  4. eval step0 (with generation)
  5. P1 baseline, P2 weighted, P3 shuffled: train (on failure retry once, resuming from the latest
     checkpoint; then move on), then evaluate each checkpoint (generation only at the final one)
  6. analyze_pilot.py
"""
import json
import os
import shutil
import subprocess
import sys
import time

PILOT = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(PILOT)
PY = sys.executable
LOGS = os.path.join(PILOT, 'logs')
os.makedirs(LOGS, exist_ok=True)
os.makedirs(os.path.join(PILOT, 'results'), exist_ok=True)
MAIN = open(os.path.join(LOGS, 'run_all.log'), 'a')
FAIL = []


def log(msg):
    line = f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] {msg}'
    print(line, flush=True); MAIN.write(line + '\n'); MAIN.flush()


def run(stage, args):
    log(f'START {stage}: {" ".join(args)}')
    t0 = time.time()
    with open(os.path.join(LOGS, f'{stage}.log'), 'a') as f:
        rc = subprocess.call([PY] + args, cwd=REPO, stdout=f, stderr=subprocess.STDOUT)
    log(f'END {stage}: rc={rc} in {(time.time() - t0) / 60:.1f} min')
    return rc


# 0. cache and g
while not os.path.exists(os.path.join(PILOT, 'cache', 'meta.json')):
    if subprocess.call(['pgrep', '-f', 'pilot/build_cache.py'], stdout=subprocess.DEVNULL) != 0:
        log('build_cache.py not running and cache incomplete -> running it'); run('build_cache', ['pilot/build_cache.py'])
        if not os.path.exists(os.path.join(PILOT, 'cache', 'meta.json')):
            log('FATAL: cache build failed'); sys.exit(1)
    time.sleep(30)
log('cache ready')
if not os.path.exists(os.path.join(PILOT, 'cache', 'g_meta.json')):
    if run('compute_g', ['pilot/compute_g.py']) != 0:
        log('FATAL: compute_g failed (weighted/shuffled runs impossible)'); FAIL.append('compute_g')

# 1. disk
free_gb = shutil.disk_usage(REPO).free / 1e9
log(f'free disk: {free_gb:.1f} GB')
if free_gb < 30:
    log('FATAL: < 30 GB free'); sys.exit(1)

# 2. P0
prof_path = os.path.join(PILOT, 'runs', 'P0_profile', 'profile.json')
if not os.path.exists(prof_path):
    for mb in (64, 32, 16, 8):
        if run(f'P0_profile_mb{mb}', ['pilot/train_pilot.py', '--run', 'baseline', '--profile', '--steps', '200',
                                      '--micro_batch', str(mb)]) == 0 and os.path.exists(prof_path):
            break
        log(f'P0 micro-batch {mb} failed (OOM?)')
if not os.path.exists(prof_path):
    log('FATAL: P0 failed at every micro-batch'); sys.exit(1)
prof = json.load(open(prof_path))
log(f'P0: {json.dumps(prof)}')

# 3. budget
sched_path = os.path.join(PILOT, 'results', 'schedule.json')
if os.path.exists(sched_path):
    sched = json.load(open(sched_path))
else:
    steps, budget_h = 10000, 6.0
    proj = 3 * steps * prof['step_time'] / 3600
    if proj > budget_h:
        steps = int(budget_h * 3600 / (3 * prof['step_time']) // 500 * 500)
    save_at = [steps // 4, steps // 2, steps]
    sched = dict(steps=steps, save_at=save_at, projected_hours_3x10k=proj,
                 projected_hours_chosen=3 * steps * prof['step_time'] / 3600, reduced=steps != 10000)
    json.dump(sched, open(sched_path, 'w'), indent=1)
log(f'schedule: {json.dumps(sched)}')
steps, save_at = sched['steps'], sched['save_at']

# 4. step0 eval
if not os.path.exists(os.path.join(PILOT, 'results', 'eval', 'step0.json')):
    if run('eval_step0', ['pilot/eval_pilot.py', '--name', 'step0']) != 0:
        FAIL.append('eval_step0')

# 5. runs
for r in ('baseline', 'weighted', 'shuffled'):
    if r != 'baseline' and 'compute_g' in FAIL:
        log(f'skip {r}: no g'); FAIL.append(r); continue
    rd = os.path.join(PILOT, 'runs', r)
    done = os.path.exists(os.path.join(rd, f'ckpt_{steps}', 'DONE'))
    targs = ['pilot/train_pilot.py', '--run', r, '--steps', str(steps), '--save_at', ','.join(map(str, save_at))]
    if not done:
        rc = run(f'train_{r}', targs)
        if rc != 0:
            log(f'{r} crashed (rc={rc}); retrying once from latest checkpoint')
            rc = run(f'train_{r}', targs)
        done = os.path.exists(os.path.join(rd, f'ckpt_{steps}', 'DONE'))
        if not done:
            log(f'{r} FAILED after retry'); FAIL.append(f'train_{r}')
    for s in save_at:
        c = os.path.join(rd, f'ckpt_{s}')
        name = f'{r}_{s}'
        if os.path.exists(os.path.join(c, 'DONE')) and not os.path.exists(os.path.join(PILOT, 'results', 'eval', f'{name}.json')):
            extra = [] if s == steps else ['--no_gen']
            if run(f'eval_{name}', ['pilot/eval_pilot.py', '--name', name, '--ckpt', c] + extra) != 0:
                FAIL.append(f'eval_{name}')

# 6. analysis
run('analyze', ['pilot/analyze_pilot.py'])
log(f'ALL DONE. failures: {FAIL or "none"}')
json.dump(dict(failures=FAIL, finished=time.strftime('%Y-%m-%d %H:%M:%S')),
          open(os.path.join(PILOT, 'results', 'run_all_status.json'), 'w'), indent=1)
