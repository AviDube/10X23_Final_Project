"""Pilot step 2.1: token cache for every BAIR training window + dev eval windows.

Usage (from anywhere):  python pilot/build_cache.py
Writes pilot/cache/:
  train_tokens.npy  int16 [W, 511]   tokenizer.tokenize(pixel_values, 1) tokens
  train_labels.npy  int16 [W, 511]   labels as the tokenizer returns them
  train_actions.npy float32 [W, 16, 4]
  train_index.npy   int32 [W, 2]     (trajectory index, start offset); W = n_traj * 15,
                                      row = traj * 15 + offset
  train_files.txt                     trajectory npz paths (BAIR train minus diagnostics/dev_split.txt)
  dev_tokens.npy / dev_labels.npy / dev_actions.npy / dev_files.txt  (dev split, offset 0 only)
  meta.json                           sizes, timings, TF32 flags, versions

Windows follow the official BAIR training path: SimpleRoboticDatasetv2.get_segment
'else' branch (random_selection/random_shuffle/goal_conditioned all False), stepsize
max(round(1 * 1 / 3), 1) = 1, start uniform in [0, 30 - 16] -> 15 offsets, images
episode[start:start + 16] of key 'aux1_image', actions action[start:start + 16].
Deviation: frames are cached UN-augmented (images / 255); the official loader applies
random resized crop + colour jitter on every read, which a fixed cache cannot reproduce.
TF32 is disabled for tokenization.
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'diagnostics'))
from common import REPO, DEV_SPLIT, load_tokenizer, device  # noqa: E402  (chdirs to repo root)
import glob  # noqa: E402
import yaml  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
CACHE = os.path.join(REPO, 'pilot', 'cache')
os.makedirs(CACHE, exist_ok=True)
T, SEG, N_OFF = 30, 16, 15


class Traj(torch.utils.data.Dataset):
    def __init__(self, files, offsets):
        self.files, self.offsets = files, offsets

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        d = np.load(self.files[i])
        img, act = d['aux1_image'], d['action']
        assert img.shape[0] == T and act.shape == (T, 4)
        v = torch.from_numpy(np.stack([img[s:s + SEG] for s in self.offsets])).float().permute(0, 1, 4, 2, 3) / 255
        a = torch.from_numpy(np.stack([act[s:s + SEG] for s in self.offsets])).float()
        return v, a  # [n_off, 16, 3, 64, 64], [n_off, 16, 4]


def build(prefix, files, offsets, traj_per_batch):
    n = len(files) * len(offsets)
    tok = np.lib.format.open_memmap(os.path.join(CACHE, f'{prefix}_tokens.npy'), 'w+', np.int16, (n, 511))
    lab = np.lib.format.open_memmap(os.path.join(CACHE, f'{prefix}_labels.npy'), 'w+', np.int16, (n, 511))
    act = np.lib.format.open_memmap(os.path.join(CACHE, f'{prefix}_actions.npy'), 'w+', np.float32, (n, 16, 4))
    dl = torch.utils.data.DataLoader(Traj(files, offsets), batch_size=traj_per_batch, shuffle=False, num_workers=12)
    row, t0 = 0, time.time()
    with torch.no_grad():
        for bi, (v, a) in enumerate(dl):
            v = v.reshape(-1, *v.shape[2:]).to(device)
            t, l = tokenizer.tokenize(v, 1)
            t, l = t.cpu().numpy(), l.cpu().numpy()
            assert t.max() < 32767 and t.min() >= 0
            assert (l[:, :257] == -100).all() and (l[:, 257:] == t[:, 257:]).all()
            k = len(t)
            tok[row:row + k], lab[row:row + k] = t, l
            act[row:row + k] = a.reshape(-1, 16, 4).numpy()
            row += k
            if bi % 200 == 0:
                el = time.time() - t0
                print(f'{prefix}: {row}/{n} windows, {el:.0f}s elapsed, eta {el / max(row, 1) * (n - row):.0f}s', flush=True)
    assert row == n
    tok.flush(); lab.flush(); act.flush()
    if len(offsets) > 1:
        idx = np.stack(np.meshgrid(np.arange(len(files)), offsets, indexing='ij'), -1).reshape(-1, 2).astype(np.int32)
        np.save(os.path.join(CACHE, f'{prefix}_index.npy'), idx)
    with open(os.path.join(CACHE, f'{prefix}_files.txt'), 'w') as f:
        f.write('\n'.join(files) + '\n')
    return time.time() - t0


tokenizer = load_tokenizer()
train_dir = yaml.safe_load(open('DATASET.yaml'))['bair_train_dataset']
dev = [l.strip() for l in open(DEV_SPLIT) if l.strip()]
dev_set = set(dev)
train = [f for f in sorted(glob.glob(os.path.join(train_dir, '*.npz'))) if os.path.abspath(f) not in dev_set]
print(f'train trajectories (minus dev): {len(train)}; dev: {len(dev)}', flush=True)

meta = dict(n_train_traj=len(train), n_dev_traj=len(dev), offsets_per_traj=N_OFF,
            tf32=dict(matmul=torch.backends.cuda.matmul.allow_tf32, cudnn=torch.backends.cudnn.allow_tf32),
            torch=torch.__version__, tokenizer='pretrained_models/ivideogpt-bair-64-act-cond/tokenizer',
            augmentation='none (deviation: official loader augments on the fly)')
meta['dev_seconds'] = build('dev', dev, [0], 16)
meta['train_seconds'] = build('train', train, list(range(N_OFF)), 1)
meta['n_train_windows'] = len(train) * N_OFF
meta['bytes'] = {f: os.path.getsize(os.path.join(CACHE, f)) for f in sorted(os.listdir(CACHE))}
meta['total_gb'] = sum(meta['bytes'].values()) / 1e9
json.dump(meta, open(os.path.join(CACHE, 'meta.json'), 'w'), indent=1)
print(json.dumps(meta, indent=1))
