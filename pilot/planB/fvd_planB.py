"""PILOT ONLY - Plan B: FVD on the 1,000 dev clips, using the repo's own FVD code.

Usage (from anywhere):  python pilot/planB/fvd_planB.py [--n_boot 1000]
Inputs: pilot/results/planB/videos/<model>_{true,shuf}_uint8.npy (written by eval_planB.py) and the real dev clips.
Feature extraction exactly as train_gpt.py --use_fvd: full 16-frame videos [B, C, T, H, W] in [0, 255],
I3D torchscript (pretrained_models/i3d/i3d_torchscript.pt, the README's link) with rescale=True, resize=True,
return_features=True; ivideogpt.utils.video_metric.FeatureStats + Evaluator.compute_fvd for the Frechet distance.
Deviation: generated videos were stored as uint8 (rounded), so they are quantised to 1/255 before I3D.
CIs: paired bootstrap over clips (the same resampled clip indices for the real set and every model), seed 0;
n_boot resamples (default 10,000). Point estimates use the repo formula (scipy sqrtm); the bootstrap uses the exact\neigenvalue form of the same trace (fvd_fast), asserted equal to the repo formula on the point estimates.
Writes pilot/results/planB/fvd.json and merges it into pilot/results/planB_results.json.
"""
import argparse
import json
import os
import sys

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '4')  # 32 BLAS threads make each 400x400 eigh ~100x slower on this machine

import numpy as np
import scipy.linalg
import torch

PLANB = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(PLANB))
from eval_pilot import eval_setup  # noqa: E402
from common import REPO, device  # noqa: E402
from ivideogpt.utils.video_metric import FeatureStats  # noqa: E402

RES = os.path.join(REPO, 'pilot', 'results')
VID = os.path.join(RES, 'planB', 'videos')
MODELS = ['baseline_10000', 'B_distance_10000', 'B_uniform_10000']
I3D = os.path.join(REPO, 'pretrained_models', 'i3d', 'i3d_torchscript.pt')
KW = dict(rescale=True, resize=True, return_features=True)


def fvd_from_feats(f_real, f_gen):
    """Identical to Evaluator.compute_fvd, with FeatureStats mean/cov (population covariance)."""
    stats = []
    for f in (f_real, f_gen):
        s = FeatureStats(capture_mean_cov=True); s.append(f); stats.append(s.get_mean_cov())
    (mu_r, sig_r), (mu_g, sig_g) = stats
    m = np.square(mu_g - mu_r).sum()
    s, _ = scipy.linalg.sqrtm(np.dot(sig_g, sig_r), disp=False)
    return float(np.real(m + np.trace(sig_g + sig_r - s * 2)))


def mean_cov(f):
    s = FeatureStats(capture_mean_cov=True); s.append(f); return s.get_mean_cov()


def fvd_fast(mu_r, sig_r, f_gen):
    """Same quantity as fvd_from_feats, for the bootstrap: tr sqrt(Sg Sr) = sum sqrt(eig(Sr^1/2 Sg Sr^1/2))
    (exact for PSD covariances; checked against the repo formula on the point estimates)."""
    mu_g, sig_g = mean_cov(f_gen)
    w, U = np.linalg.eigh(sig_r)
    rs = (U * np.sqrt(np.clip(w, 0, None))) @ U.T
    ev = np.linalg.eigvalsh(rs @ sig_g @ rs)
    return float(np.square(mu_g - mu_r).sum() + np.trace(sig_g) + np.trace(sig_r) - 2 * np.sqrt(np.clip(ev, 0, None)).sum())


@torch.no_grad()
def feats(i3d, vids_uint8, bs=50):  # vids [N, T, C, H, W] uint8
    out = []
    for i in range(0, len(vids_uint8), bs):
        x = torch.from_numpy(np.asarray(vids_uint8[i:i + bs])).to(device).float()               # [b, T, C, H, W], 0..255
        out.append(i3d(x.permute(0, 2, 1, 3, 4).contiguous(), **KW).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_boot', type=int, default=10000)
    a = ap.parse_args()
    files, sub, _, _ = eval_setup()
    real = np.stack([np.load(files[k])['aux1_image'][:16].transpose(0, 3, 1, 2) for k in sub])   # uint8 [1000, 16, 3, 64, 64]
    i3d = torch.jit.load(I3D, map_location=device).eval()
    F = {'real': feats(i3d, real)}
    for m in MODELS:
        for mode in ('true', 'shuf'):
            F[f'{m}_{mode}'] = feats(i3d, np.load(os.path.join(VID, f'{m}_{mode}_uint8.npy'), mmap_mode='r'))
    np.savez(os.path.join(RES, 'planB', 'i3d_features.npz'), **F)
    fvd = {k: fvd_from_feats(F['real'], v) for k, v in F.items() if k != 'real'}
    fvd['real_split_half'] = fvd_from_feats(F['real'][:500], F['real'][500:])   # noise floor reference
    mu_r, sig_r = mean_cov(F['real'])
    fast_check = {k: abs(fvd_fast(mu_r, sig_r, F[k]) - fvd[k]) for k in F if k != 'real'}
    assert max(fast_check.values()) < 1e-3 * max(1.0, min(fvd.values())), fast_check
    rng = np.random.default_rng(0)
    n = len(sub)
    keys = [f'{m}_true' for m in MODELS]
    boot = {k: [] for k in keys}
    for _ in range(a.n_boot):
        idx = rng.integers(0, n, n)
        mu_b, sig_b = mean_cov(F['real'][idx])
        for k in keys:
            boot[k].append(fvd_fast(mu_b, sig_b, F[k][idx]))
    boot = {k: np.array(v) for k, v in boot.items()}
    diffs = {}
    for x, y in (('B_distance', 'baseline'), ('B_distance', 'B_uniform'), ('B_uniform', 'baseline')):
        d = boot[f'{x}_10000_true'] - boot[f'{y}_10000_true']
        lo, hi = np.percentile(d, [2.5, 97.5])
        diffs[f'{x}-{y}'] = dict(point=fvd[f'{x}_10000_true'] - fvd[f'{y}_10000_true'], boot_mean=float(d.mean()),
                                 ci95=[float(lo), float(hi)], excludes_0=bool(lo > 0 or hi < 0))
    out = dict(label='PILOT ONLY', fvd=fvd, fvd_true_boot_ci95={k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
                                                               for k, v in boot.items()},
               differences_true=diffs, fast_vs_repo_formula_absdiff=fast_check, n_clips=n, n_boot=a.n_boot, boot_seed=0, frames=16,
               i3d=dict(path='pretrained_models/i3d/i3d_torchscript.pt', source='README link (dropbox ge9e5ujwgetktms)',
                        sha256='bec6519f66ea534e953026b4ae2c65553c17bf105611c746d904657e5860a5e2', kwargs=KW),
               note='generated videos quantised to uint8 before I3D; real clips are native uint8')
    json.dump(out, open(os.path.join(RES, 'planB', 'fvd.json'), 'w'), indent=1)
    p = os.path.join(RES, 'planB_results.json')
    if os.path.exists(p):
        r = json.load(open(p)); r['fvd'] = out; json.dump(r, open(p, 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
