"""Supplement to 4.6: is a dynamics token's decoded effect spatially local to its 4x4 cell?

Usage (from anywhere):  python diagnostics/locality_check.py
50 dev clips (seed 1): swap one random dynamics token for a random code, decode,
and measure the share of |pixel diff| that falls inside the cell's 16x16 box
(1/16 = 0.0625 if the effect were spread uniformly). Writes results/locality_check.json.
"""
import json, os
import numpy as np, torch
from common import RESULTS, CONTEXT, ALL_DYN_POS, load_tokenizer, make_dataset, set_seed, device

set_seed(1)
tok, ds = load_tokenizer(), make_dataset('dev')
rng = np.random.default_rng(1)
share = []
with torch.no_grad():
    for ci in rng.choice(len(ds), 50, replace=False):
        v, _ = ds[int(ci)]
        t, _ = tok.tokenize(v[None].to(device), CONTEXT)
        f, c = int(rng.integers(0, 15)), int(rng.integers(0, 16))
        b = t.repeat(2, 1); b[1, ALL_DYN_POS[f, c]] = int(rng.integers(0, 8192)) + 8192
        d = tok.detokenize(b, CONTEXT).clamp(0, 1)
        diff = (d[1, CONTEXT + f] - d[0, CONTEXT + f]).abs().sum(0).cpu().numpy()
        r, cc = divmod(c, 4)
        share.append(diff[r*16:(r+1)*16, cc*16:(cc+1)*16].sum() / max(diff.sum(), 1e-12))
res = dict(n=50, seed=1, uniform_baseline=1/16, mean_share_inside_cell=float(np.mean(share)),
           median=float(np.median(share)), frac_clips_share_gt_0p5=float(np.mean(np.array(share) > 0.5)))
json.dump(res, open(os.path.join(RESULTS, 'locality_check.json'), 'w'), indent=1)
print(res)
