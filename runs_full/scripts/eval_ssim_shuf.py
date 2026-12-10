"""SSIM and delta_shuf for every model whose generated videos were saved (no new generation, no new CE pass).

Requested 2026-12-01: (1) finish the evals: SSIM, plus CE on the action tokens (= the existing top-20% action-gain
tokens, collected here from the earlier eval files); (2) delta_shuf: how much worse generation gets with shuffled
actions, per clip, as a mean with a 95% paired-bootstrap CI.

Videos: the saved uint8 rollouts [n, 16, 3, 64, 64] (1 rollout per clip, top-k 100, T 1.0, seed 0), true and shuffled
actions (fixed derangement, default_rng(0)). Real frames: dev = the 1,000-clip dev subset (eval_setup, seed 0),
test = runs_full/results/test/cache/frames_uint8.npy. Frames 1..15 (frame 0 is the given context frame).
Per clip:
  PSNR  = 10 log10(1 / MSE over frames 1-15), as in eval_full.py
  SSIM  = piqa.SSIM formula as used by ivideogpt/utils/video_metric.py (Gaussian window 11, sigma 1.5, valid
          convolution, C1 = 0.01^2, C2 = 0.03^2, range 1), mean over channels, pixels and frames 1-15
  LPIPS = lpips 0.1.4 VGG, mean over frames 1-15
All three are recomputed from the uint8 videos for every set, so true/shuf and model/model comparisons are like for
like. (Earlier dev PSNR/LPIPS were computed from the float videos before uint8 rounding; the check below shows the
difference.)
delta_shuf: PSNR_true - PSNR_shuf, SSIM_true - SSIM_shuf, LPIPS_shuf - LPIPS_true (positive = the model uses the
actions). FVD_shuf - FVD_true is copied from the existing FVD files (set-level, no CI).
CIs: paired bootstrap over clips, 10,000 resamples, seed 0. Outputs: runs_full/results/ssim_shuf/.
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'diagnostics')); sys.path.insert(0, os.path.join(ROOT, 'pilot'))
from eval_pilot import eval_setup  # noqa: E402

R = os.path.join(ROOT, 'runs_full', 'results'); P = os.path.join(ROOT, 'pilot', 'results')
OUT = os.path.join(R, 'ssim_shuf'); os.makedirs(OUT, exist_ok=True)
dev = torch.device('cuda')

# (split, name shown, video path prefix, earlier per-clip gen npz or None, CE npz or None, FVD json or (json, key prefix))
SETS = [
    ('dev', 'baseline_aug 100k', f'{R}/videos/baseline_aug_100000', f'{R}/eval/baseline_aug_100000_gen.npz', f'{R}/eval/baseline_aug_100000.npz', f'{R}/eval/baseline_aug_100000_fvd.json'),
    ('dev', "A'-aug 100k", f'{R}/videos/Aprime_aug_lam0.5_100000', f'{R}/eval/Aprime_aug_lam0.5_100000_gen.npz', f'{R}/eval/Aprime_aug_lam0.5_100000.npz', f'{R}/eval/Aprime_aug_lam0.5_100000_fvd.json'),
    ('dev', "A'-own (no aug) 100k", f'{R}/videos/Aprime_own_lam0.5_100000', f'{R}/eval/Aprime_own_lam0.5_100000_gen.npz', f'{R}/eval/Aprime_own_lam0.5_100000.npz', f'{R}/eval/Aprime_own_lam0.5_100000_fvd.json'),
    ('dev', 'PILOT baseline 10k', f'{P}/planB/videos/baseline_10000', f'{P}/planB/eval/baseline_10000.npz', f'{P}/planB/eval/baseline_10000.npz', None),
    ('dev', 'PILOT label smoothing, distance 10k', f'{P}/planB/videos/B_distance_10000', f'{P}/planB/eval/B_distance_10000.npz', f'{P}/planB/eval/B_distance_10000.npz', None),
    ('dev', 'PILOT label smoothing, uniform 10k', f'{P}/planB/videos/B_uniform_10000', f'{P}/planB/eval/B_uniform_10000.npz', f'{P}/planB/eval/B_uniform_10000.npz', None),
    ('dev', 'PILOT gated attention 10k', f'{P}/gated/videos/gated_attn_10000', f'{P}/gated/eval/gated_attn_10000_gen.npz', f'{P}/gated/eval/gated_attn_10000.npz', None),
    ('test', 'official act-cond', f'{R}/test_aug/videos/official_act_cond', None, None, (f'{R}/test_aug/i3d_features.npz', 'official_act_cond')),
    ('test', 'baseline_aug 100k', f'{R}/test_aug/videos/baseline_aug_100000', None, None, (f'{R}/test_aug/i3d_features.npz', 'baseline_aug_100000')),
    ('test', "A'-aug 100k", f'{R}/test_aug/videos/Aprime_aug_100000', None, None, (f'{R}/test_aug/i3d_features.npz', 'Aprime_aug_100000')),
    ('test', "A'-own (no aug) 100k", f'{R}/test_aug/videos/Aprime_own_100000', None, None, (f'{R}/test_aug/i3d_features.npz', 'Aprime_own_100000')),
    ('test', 'PILOT baseline 10k', f'{R}/test/videos/pilot_baseline_10000', None, None, (f'{R}/test/i3d_features.npz', 'pilot_baseline_10000')),
]
PAIRS = [('dev', "A'-aug 100k", 'baseline_aug 100k'), ('dev', 'PILOT label smoothing, distance 10k', 'PILOT baseline 10k'),
         ('dev', 'PILOT label smoothing, uniform 10k', 'PILOT baseline 10k'), ('dev', 'PILOT gated attention 10k', 'PILOT baseline 10k'),
         ('test', 'baseline_aug 100k', 'official act-cond'), ('test', "A'-aug 100k", 'baseline_aug 100k')]


def gauss_kernel(size=11, sigma=1.5):
    x = torch.arange(size, dtype=torch.float64) - (size - 1) / 2
    k = torch.exp(-x ** 2 / (2 * sigma ** 2)); return k / k.sum()


K1 = gauss_kernel().float().to(dev)


def ssim_frames(x, y, C1=0.01 ** 2, C2=0.03 ** 2):
    """x, y: [N, 3, H, W] in [0, 1] -> [N] SSIM (piqa formula: separable Gaussian, valid conv, mean over C, H, W)."""
    c = x.shape[1]
    kh, kw = K1.view(1, 1, 1, -1).repeat(c, 1, 1, 1), K1.view(1, 1, -1, 1).repeat(c, 1, 1, 1)
    blur = lambda z: F.conv2d(F.conv2d(z, kh, groups=c), kw, groups=c)  # noqa: E731
    mx, my = blur(x), blur(y)
    sxx, syy, sxy = blur(x * x) - mx ** 2, blur(y * y) - my ** 2, blur(x * y) - mx * my
    cs = (2 * sxy + C2) / (sxx + syy + C2)
    ss = (2 * mx * my + C1) / (mx ** 2 + my ** 2 + C1) * cs
    return ss.mean((-1, -2)).mean(-1)


def ssim_reference_numpy(a, b, C1=0.01 ** 2, C2=0.03 ** 2):
    """Independent check: 2-D Gaussian window via scipy correlate2d, one frame [3, H, W]."""
    from scipy.signal import correlate2d
    k = gauss_kernel().numpy(); w = np.outer(k, k); out = []
    for ch in range(3):
        f = lambda z: correlate2d(z, w, mode='valid')  # noqa: E731
        x, y = a[ch].astype(np.float64), b[ch].astype(np.float64)
        mx, my = f(x), f(y)
        sxx, syy, sxy = f(x * x) - mx ** 2, f(y * y) - my ** 2, f(x * y) - mx * my
        out.append((((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx ** 2 + my ** 2 + C1) * (sxx + syy + C2))).mean())
    return float(np.mean(out))


def ci(x):
    x = np.asarray(x, np.float64)
    b = x[np.random.default_rng(0).integers(0, len(x), size=(10000, len(x)))].mean(1)
    return [float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def metrics(vid_u8, real_u8, lp):
    """vid_u8 [n, 16, 3, H, W] uint8, real_u8 [n, 16, 3, H, W] uint8 -> per-clip psnr, ssim, lpips over frames 1-15."""
    n = len(vid_u8); out = {k: [] for k in ('psnr', 'ssim', 'lpips')}
    for i in range(0, n, 50):
        v = torch.from_numpy(np.ascontiguousarray(vid_u8[i:i + 50, 1:])).to(dev).float() / 255
        r = torch.from_numpy(np.ascontiguousarray(real_u8[i:i + 50, 1:])).to(dev).float() / 255
        b, t = v.shape[:2]; vf, rf = v.flatten(0, 1), r.flatten(0, 1)
        with torch.no_grad():
            mse = ((v - r) ** 2).mean((2, 3, 4)).double()
            out['psnr'].append((10 * torch.log10(1 / mse.mean(1))).cpu())
            out['ssim'].append(ssim_frames(vf, rf).view(b, t).mean(1).double().cpu())
            out['lpips'].append(lp(vf * 2 - 1, rf * 2 - 1).flatten().view(b, t).mean(1).double().cpu())
    return {k: torch.cat(v).numpy() for k, v in out.items()}


def main():
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    import lpips
    lp = lpips.LPIPS(net='vgg', verbose=False).to(dev).eval()
    files, sub, _, _ = eval_setup()
    real = {'dev': np.stack([np.load(files[k])['aux1_image'][:16] for k in sub]).transpose(0, 1, 4, 2, 3),
            'test': np.load(f'{R}/test/cache/frames_uint8.npy').transpose(0, 1, 4, 2, 3)}
    print('real frames', {k: v.shape for k, v in real.items()}, flush=True)

    # check 1: torch SSIM == independent numpy SSIM on 8 dev frames (real vs baseline_aug true rollout)
    v = np.load(f'{R}/videos/baseline_aug_100000_true_uint8.npy', mmap_mode='r')
    pairs = [(c, f) for c in (0, 137, 500, 999) for f in (1, 15)]
    a = np.stack([v[c, f] for c, f in pairs]).astype(np.float64) / 255; b = np.stack([real['dev'][c, f] for c, f in pairs]).astype(np.float64) / 255
    mine = ssim_frames(torch.from_numpy(a).float().to(dev), torch.from_numpy(b).float().to(dev)).cpu().numpy()
    ref = np.array([ssim_reference_numpy(x, y) for x, y in zip(a, b)])
    same = ssim_frames(torch.from_numpy(b).float().to(dev), torch.from_numpy(b).float().to(dev)).cpu().numpy()
    check = dict(ssim_torch_vs_numpy_max_abs_diff=float(np.abs(mine - ref).max()), ssim_identical_frames=float(same.min()))
    print('check SSIM', check, flush=True)
    assert check['ssim_torch_vs_numpy_max_abs_diff'] < 1e-4 and abs(check['ssim_identical_frames'] - 1) < 1e-5

    res, per = {}, {}
    for split, name, vp, gen_npz, ce_npz, fvd in SETS:
        r = {}; pc = {}
        for mode in ('true', 'shuf'):
            vid = np.load(f'{vp}_{mode}_uint8.npy', mmap_mode='r')
            assert vid.shape[0] == real[split].shape[0], (name, vid.shape)
            m = metrics(vid, real[split], lp)
            for k, x in m.items():
                pc[f'{k}_{mode}'] = x
        pc['dshuf_psnr'] = pc['psnr_true'] - pc['psnr_shuf']; pc['dshuf_ssim'] = pc['ssim_true'] - pc['ssim_shuf']
        pc['dshuf_lpips'] = pc['lpips_shuf'] - pc['lpips_true']
        for k in ('psnr_true', 'ssim_true', 'lpips_true', 'psnr_shuf', 'ssim_shuf', 'lpips_shuf', 'dshuf_psnr', 'dshuf_ssim', 'dshuf_lpips'):
            r[k] = ci(pc[k])
        if gen_npz:  # check 2: PSNR/LPIPS from the uint8 videos vs the earlier float values, same clips
            g = np.load(gen_npz)
            r['check_vs_earlier'] = dict(psnr_true_max_abs=float(np.abs(g['psnr_true'] - pc['psnr_true']).max()),
                                         psnr_true_mean_diff=float((pc['psnr_true'] - g['psnr_true']).mean()),
                                         lpips_true_mean_diff=float((pc['lpips_true'] - g['lpips_true']).mean()))
        if ce_npz:  # CE on the action tokens (top 20% by official action gain), rest, all; shuffled-action CE gap
            c = np.load(ce_npz); pre = 'loss' if 'loss_top20' in c.files else 'ce'
            for k in ('top20', 'rest', 'all'):
                r[f'ce_{k}'] = ci(c[f'{pre}_{k}'])
            for k in ('shuf_gap_top20', 'shuf_gap_all'):
                if k in c.files:
                    r[f'ce_{k}'] = ci(c[k])
        if isinstance(fvd, str) and os.path.exists(fvd):
            f = json.load(open(fvd)); r['fvd_true'], r['fvd_shuf'] = f['fvd_true'], f['fvd_shuf']
        elif isinstance(fvd, tuple):
            sys.path.insert(0, os.path.join(ROOT, 'pilot', 'planB'))
            from fvd_planB import fvd_from_feats
            Fz = np.load(fvd[0]); r['fvd_true'] = float(fvd_from_feats(Fz['real'], Fz[f'{fvd[1]}_true']))
            r['fvd_shuf'] = float(fvd_from_feats(Fz['real'], Fz[f'{fvd[1]}_shuf']))
        if 'fvd_true' in r:
            r['dshuf_fvd'] = r['fvd_shuf'] - r['fvd_true']
        r['n_clips'] = int(len(pc['psnr_true'])); r['pilot_only'] = name.startswith('PILOT')
        res[f'{split}|{name}'] = r; per[f'{split}|{name}'] = pc
        print(split, name, json.dumps({k: (round(v[0], 4) if isinstance(v, list) else v) for k, v in r.items()}), flush=True)

    diffs = {}
    for split, a, b in PAIRS:
        pa, pb = per[f'{split}|{a}'], per[f'{split}|{b}']
        diffs[f'{split}|{a} - {b}'] = {k: ci(pa[k] - pb[k]) for k in ('ssim_true', 'dshuf_psnr', 'dshuf_ssim', 'dshuf_lpips')}
    np.savez(os.path.join(OUT, 'per_clip.npz'), **{f'{s}::{k}': v for s, pc in per.items() for k, v in pc.items()})
    json.dump(dict(label='SSIM + delta_shuf from saved videos (2026-12-01). PILOT rows are 10k-step pilots, not method results.',
                   checks=check, ssim='piqa formula: Gaussian 11, sigma 1.5, valid conv, C1=0.01^2, C2=0.03^2, frames 1-15',
                   boot=dict(n=10000, seed=0), results=res, differences=diffs), open(os.path.join(OUT, 'results.json'), 'w'), indent=1)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
