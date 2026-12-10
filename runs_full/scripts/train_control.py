"""Controls for A' (action-focused loss weighting), 2026-12-02. Same trainer, data, seeds, lambda and normalization as
Aprime_aug_lam0.5 (train_aug.py --loss aprime --K 6 --lam 1.7994786337588942); only the per-token g fed into
w = 1 + lam * max(0, g) is replaced:

  --control position : g = gpos_plus[position] for every window (runs_full/weights_control/gpos_plus.npy = per-position
                       mean of max(0, g_own) over all 6 copies x 616,515 windows). Keeps WHERE A' puts weight on average,
                       removes all per-clip information. Per-position mean weight equals A''s.
  --control shuffled : the batch's own g_own values, randomly permuted across all 64 x 240 dynamics tokens of the batch
                       (torch.Generator seed 2_000_000 + step, as the pilot's shuffled control). Keeps the weight
                       distribution, removes both position and clip information.

Everything else is train_aug.py unchanged (imported; this wrapper patches AugData only). The weighting itself
(clamp, normalization to mean 1 over labelled tokens) stays in train_aug.py.
Usage (repo root):
    python runs_full/scripts/train_control.py --control shuffled --name ctrl_shuffled_lam0.5 --loss aprime --K 6 \
        --weights_dir runs_full/weights_aug --lam 1.7994786337588942 --micro 32
    python -m torch.distributed.run --nproc_per_node 2 runs_full/scripts/train_control.py --control position \
        --name ctrl_position_lam0.5 --loss aprime --K 6 --weights_dir runs_full/weights_control --lam 1.7994786337588942 --micro 16
"""
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'runs_full', 'scripts')); sys.path.insert(0, os.path.join(ROOT, 'pilot'))
import train_aug as TA  # noqa: E402

i = sys.argv.index('--control'); CONTROL = sys.argv[i + 1]; del sys.argv[i:i + 2]
assert CONTROL in ('position', 'shuffled')
SHUFFLE_SEED_BASE = 2_000_000
_orig_init, _orig_batch = TA.AugData.__init__, TA.AugData.batch


def _init(self, K, weights_dir=None):
    if CONTROL == 'position':                       # no per-token g files needed
        _orig_init(self, K, None)
        self.gpos = torch.from_numpy(np.load(os.path.join(weights_dir, 'gpos_plus.npy')).astype(np.float32))
        assert self.gpos.shape == (240,)
        self.g = True                                # truthy: train_aug only checks loss/weights_dir, batch() is patched
    else:
        _orig_init(self, K, weights_dir)


def _batch(self, step):
    if CONTROL == 'position':
        self.g, g_saved = None, self.g
        idx, ks, tok, act, lab, _ = _orig_batch(self, step)
        self.g = g_saved
        return idx, ks, tok, act, lab, self.gpos.expand(len(idx), 240).clone()
    idx, ks, tok, act, lab, g = _orig_batch(self, step)
    gen = torch.Generator().manual_seed(SHUFFLE_SEED_BASE + step)
    g2 = g.flatten()[torch.randperm(g.numel(), generator=gen)].view_as(g)
    if step < 3 and int(os.environ.get('RANK', 0)) == 0:
        print(json.dumps(dict(shuffle_check=dict(step=step, same_multiset=bool(torch.equal(g.flatten().sort().values, g2.flatten().sort().values)),
                                                 frac_unchanged=float((g == g2).float().mean())))), flush=True)
    return idx, ks, tok, act, lab, g2


TA.AugData.__init__, TA.AugData.batch = _init, _batch

if __name__ == '__main__':
    name = sys.argv[sys.argv.index('--name') + 1]
    if int(os.environ.get('RANK', 0)) == 0:
        os.makedirs(os.path.join(TA.FULL, name), exist_ok=True)
        json.dump(dict(control=CONTROL, argv=sys.argv, shuffle_seed_base=SHUFFLE_SEED_BASE, doc=__doc__),
                  open(os.path.join(TA.FULL, name, 'control_meta.json'), 'w'), indent=1)
    TA.main()
