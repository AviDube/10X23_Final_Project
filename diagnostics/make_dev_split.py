"""Create the fixed 5% dev split of BAIR train trajectories (seed 0).

Usage (from iVideoGPT/):  python diagnostics/make_dev_split.py
Writes diagnostics/dev_split.txt (one absolute .npz path per line, sorted).
Refuses to overwrite an existing split file.
"""
import glob
import os
import random

import yaml

from common import DEV_SPLIT

SEED, FRAC = 0, 0.05

if os.path.exists(DEV_SPLIT):
    raise SystemExit(f'{DEV_SPLIT} already exists; not overwriting')
train_dir = yaml.safe_load(open('DATASET.yaml'))['bair_train_dataset']
files = sorted(glob.glob(os.path.join(train_dir, '*.npz')))
assert files, f'no npz files in {train_dir}'
k = round(FRAC * len(files))
dev = sorted(random.Random(SEED).sample(files, k))
with open(DEV_SPLIT, 'w') as f:
    f.write('\n'.join(os.path.abspath(p) for p in dev) + '\n')
print(f'{len(files)} train trajectories -> {k} dev trajectories (seed {SEED}) -> {DEV_SPLIT}')
