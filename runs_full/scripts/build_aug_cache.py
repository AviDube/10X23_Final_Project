"""Augmented token cache: K fixed augmented copies of every training window (official BAIR augmentation).

Usage (from anywhere):  python runs_full/scripts/build_aug_cache.py --copies 0,1 [--device cuda:0] [--limit N]
Windows: identical to pilot/cache (trajectories pilot/cache/train_files.txt, offsets 0..14, row = traj * 15 + offset).
Copy k of window `row`: torch.manual_seed(1_000_003 * (k + 1) + row), then the repo's own
SimpleRoboticDatasetv2.data_augmentation with train_gpt.py's DEFAULT (not --strong_aug) arguments, as the official
BAIR fine-tune uses (no --no_aug): random resized crop scale (0.8, 1.0), ratio (0.9, 1.1), one crop per clip;
brightness / contrast / saturation in [0.9, 1.1], hue in [-0.05, 0.05], random order, same for all 16 frames.
Input exactly as __getitem__: float frames in 0..255, [16, 3, 64, 64]. Tokenized with the official act-cond tokenizer,
TF32 off (as pilot/build_cache.py). Actions are unchanged by augmentation (as in the official loader).
Writes runs_full/cache_aug/train_tokens_aug{k}.npy (int16 [616515, 511]; labels = tokens with the 257 context
positions set to -100, checked) and aug{k}_meta.json.
"""
import argparse
import json
import os
import sys
import time
import types

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'diagnostics'))
from common import REPO, load_tokenizer  # noqa: E402
from ivideogpt.data.simple_dataloader import SimpleRoboticDatasetv2 as SRD  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
CACHE = os.path.join(REPO, 'pilot', 'cache')
OUT = os.path.join(REPO, 'runs_full', 'cache_aug')
AUG = dict(brightness=[0.9, 1.1], contrast=[0.9, 1.1], saturation=[0.9, 1.1], hue=[-0.05, 0.05],
           random_resized_crop_scale=(0.8, 1.0), random_resized_crop_ratio=(0.9, 1.1), image_size=64)
FAKE = types.SimpleNamespace(**AUG, get_crop_params=SRD.get_crop_params, get_jittor_params=SRD.get_jittor_params)


def seed_of(k, row):
    return 1_000_003 * (k + 1) + row


class Win(torch.utils.data.Dataset):
    def __init__(self, files, k, rows):
        self.files, self.k, self.rows = files, k, rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = int(self.rows[i]); t, off = divmod(row, 15)
        img = np.load(self.files[t])['aux1_image'][off:off + 16]
        images = torch.Tensor(np.array(img)).permute(0, 3, 1, 2)        # as SimpleRoboticDatasetv2.__getitem__
        torch.manual_seed(seed_of(self.k, row))
        return SRD.data_augmentation(FAKE, images), row                   # [16, 3, 64, 64] in [0, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--copies', required=True)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--workers', type=int, default=24)
    ap.add_argument('--chunk', type=int, default=60, help='tokenizer sub-batch (30 on 16 GB GPUs)')
    ap.add_argument('--out', default=OUT)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.cuda.set_device(a.device)
    files = [l.strip() for l in open(os.path.join(CACHE, 'train_files.txt')) if l.strip()]
    if os.environ.get('BAIR_TRAIN_DIR'):                                    # same files, another machine's path
        files = [os.path.join(os.environ['BAIR_TRAIN_DIR'], os.path.basename(f)) for f in files]
    N = len(files) * 15
    n = a.limit or N
    tokenizer = load_tokenizer()
    for k in map(int, a.copies.split(',')):
        fn = os.path.join(a.out, f'train_tokens_aug{k}.npy')
        if os.path.exists(fn):
            print(f'{fn} exists; skip', flush=True); continue
        tok = np.lib.format.open_memmap(fn + '.tmp.npy', 'w+', np.int16, (n, 511))
        dl = torch.utils.data.DataLoader(Win(files, k, np.arange(n)), batch_size=240, shuffle=False, num_workers=a.workers,
                                         prefetch_factor=4, persistent_workers=False)
        t0, done = time.time(), 0
        with torch.no_grad():
            for v, rows in dl:
                tl = [tokenizer.tokenize(v[j:j + a.chunk].to(a.device), 1) for j in range(0, len(v), a.chunk)]
                t, l = torch.cat([x[0] for x in tl]), torch.cat([x[1] for x in tl])
                assert (l[:, :257] == -100).all() and (l[:, 257:] == t[:, 257:]).all() and t.max() < 32767
                tok[rows.numpy()] = t.cpu().numpy().astype(np.int16)
                done += len(rows)
                if (done // 240) % 200 == 0:
                    el = time.time() - t0
                    print(f'aug{k}: {done}/{n} windows, {el:.0f}s, eta {el / done * (n - done):.0f}s', flush=True)
        tok.flush(); del tok
        os.replace(fn + '.tmp.npy', fn)
        json.dump(dict(copy=k, n_windows=n, seconds=time.time() - t0, seed_rule='torch.manual_seed(1_000_003 * (k + 1) + row)',
                       aug=AUG, aug_impl='ivideogpt SimpleRoboticDatasetv2.data_augmentation (train_gpt.py default args)',
                       tokenizer='pretrained_models/ivideogpt-bair-64-act-cond/tokenizer', tf32=False, device=a.device,
                       gpu=torch.cuda.get_device_name(a.device), chunk=a.chunk, torch=torch.__version__),
                  open(os.path.join(a.out, f'aug{k}_meta.json'), 'w'), indent=1)
        print(f'aug{k} done in {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
