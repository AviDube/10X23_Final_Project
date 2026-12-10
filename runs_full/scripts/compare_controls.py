"""A' controls vs baseline_aug and A'-aug, dev split (1,000 clips), 2026-12-03.

CE (teacher-forced, eval_full.py outputs): top-20% / rest / all, shuffled-action CE gap.
Generation (saved rollouts, 1 per clip, top-k 100, T 1.0, seed 0): PSNR, SSIM, LPIPS and delta_shuf computed exactly as
eval_ssim_shuf.py (its metrics()); baseline_aug and A'-aug values are read from ssim_shuf/per_clip.npz (after a check
that recomputing baseline_aug from its video reproduces them). FVD from eval_full's *_fvd.json.
All CIs: 95% paired bootstrap over clips, 10,000 resamples, seed 0.
Output: runs_full/results/controls/results.json
"""
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in ('runs_full/scripts', 'pilot', 'pilot/planB', 'diagnostics'):
    sys.path.insert(0, os.path.join(ROOT, p))
from eval_ssim_shuf import metrics, ci, dev  # noqa: E402
from eval_pilot import eval_setup  # noqa: E402

RES = os.path.join(ROOT, 'runs_full', 'results'); EV = os.path.join(RES, 'eval'); OUT = os.path.join(RES, 'controls')
os.makedirs(OUT, exist_ok=True)
RUNS = {'baseline_aug': 'baseline_aug', "A'": 'Aprime_aug_lam0.5',
        'shuffled-gain': 'ctrl_shuffled_lam0.5', 'position-only': 'ctrl_position_lam0.5'}
PC = {'baseline_aug': 'dev|baseline_aug 100k', "A'": "dev|A'-aug 100k"}
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False


def main():
    # CE
    ce = {}
    idx0 = None
    for k, r in RUNS.items():
        z = np.load(os.path.join(EV, f'{r}_100000.npz'))
        idx0 = z['clip_idx'] if idx0 is None else idx0
        assert np.array_equal(z['clip_idx'], idx0)
        ce[k] = {m: z[m] for m in ('loss_top20', 'loss_rest', 'loss_all', 'shuf_gap_all', 'shuf_gap_top20')}
    # generation
    import lpips
    lp = lpips.LPIPS(net='vgg', verbose=False).to(dev).eval()
    files, sub, _, _ = eval_setup()
    assert np.array_equal(sub, idx0)
    real = np.stack([np.load(files[k])['aux1_image'][:16] for k in sub]).transpose(0, 1, 4, 2, 3)
    pc = np.load(os.path.join(RES, 'ssim_shuf', 'per_clip.npz'))
    gen = {}
    for k, r in RUNS.items():
        if k in PC:
            gen[k] = {m: pc[f'{PC[k]}::{m}'] for m in ('psnr_true', 'ssim_true', 'lpips_true', 'psnr_shuf', 'ssim_shuf', 'lpips_shuf')}
        else:
            gen[k] = {}
            for mode in ('true', 'shuf'):
                v = np.load(os.path.join(RES, 'videos', f'{r}_100000_{mode}_uint8.npy'), mmap_mode='r')
                for m, x in metrics(v, real, lp).items():
                    gen[k][f'{m}_{mode}'] = x
        g = gen[k]
        g['dshuf_psnr'] = g['psnr_true'] - g['psnr_shuf']; g['dshuf_ssim'] = g['ssim_true'] - g['ssim_shuf']
        g['dshuf_lpips'] = g['lpips_shuf'] - g['lpips_true']
    # check: recomputing baseline_aug from its saved video reproduces per_clip.npz
    vb = np.load(os.path.join(RES, 'videos', 'baseline_aug_100000_true_uint8.npy'), mmap_mode='r')
    mb = metrics(vb, real, lp)
    check = dict(baseline_recomputed_psnr_max_abs_diff=float(np.abs(mb['psnr'] - gen['baseline_aug']['psnr_true']).max()),
                 baseline_recomputed_ssim_max_abs_diff=float(np.abs(mb['ssim'] - gen['baseline_aug']['ssim_true']).max()))
    print('check', check, flush=True)
    assert check['baseline_recomputed_psnr_max_abs_diff'] < 1e-3 and check['baseline_recomputed_ssim_max_abs_diff'] < 1e-4
    fvd = {k: json.load(open(os.path.join(EV, f'{r}_100000_fvd.json'))) for k, r in RUNS.items()}

    res = dict(label="A' controls, dev split (1,000 clips), 100k steps", checks=check, models={}, paired={})
    for k in RUNS:
        res['models'][k] = {**{m: ci(x) for m, x in ce[k].items()}, **{m: ci(x) for m, x in gen[k].items()},
                            'fvd_true': fvd[k]['fvd_true'], 'fvd_shuf': fvd[k]['fvd_shuf'], 'dshuf_fvd': fvd[k]['fvd_shuf'] - fvd[k]['fvd_true']}
    keys_ce = ('loss_top20', 'loss_rest', 'loss_all', 'shuf_gap_all')
    keys_gen = ('psnr_true', 'ssim_true', 'lpips_true', 'dshuf_psnr', 'dshuf_ssim', 'dshuf_lpips')
    for a, b in (("A'", 'baseline_aug'), ('shuffled-gain', 'baseline_aug'), ('position-only', 'baseline_aug'),
                 ('shuffled-gain', "A'"), ('position-only', "A'")):
        res['paired'][f'{a} - {b}'] = {**{m: ci(ce[a][m] - ce[b][m]) for m in keys_ce}, **{m: ci(gen[a][m] - gen[b][m]) for m in keys_gen}}
    json.dump(res, open(os.path.join(OUT, 'results.json'), 'w'), indent=1)
    np.savez(os.path.join(OUT, 'per_clip.npz'), clip_idx=sub, **{f'{k}::{m}': x for k in RUNS for m, x in {**ce[k], **gen[k]}.items()})
    f = lambda v: f'{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]'  # noqa: E731
    for name, d in res['paired'].items():
        print(name, {m: f(v) for m, v in d.items()}, flush=True)
    for k, d in res['models'].items():
        print(k, {m: round(d[m][0], 4) for m in keys_ce + keys_gen}, 'FVD', round(d['fvd_true'], 2), 'dFVD', round(d['dshuf_fvd'], 2), flush=True)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
