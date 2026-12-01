"""PILOT ONLY: compare the lambda/2 weighted run with the three main runs and apply the section 5 rule.

Usage (from anywhere):  python pilot/compare_lam.py [--tag weighted_lam0.5]
Reads pilot/results/eval/<tag>_<step>.npz and the main runs' evals; writes pilot/results/lam_compare.json.
Same bootstrap as analyze_pilot.py (10,000 resamples of clips, seed 0, percentile 95% CI).
"""
import argparse
import json
import os

import numpy as np

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
EV = os.path.join(RES, 'eval')
METRICS = ['loss_top20', 'loss_rest', 'loss_all', 'gain_all', 'gain_top20', 'shuf_gap_all', 'shuf_gap_top20',
           'psnr_true', 'lpips_true', 'psnr_shuf', 'lpips_shuf']


def ci(x):
    rng = np.random.default_rng(0)
    b = x[rng.integers(0, len(x), size=(10000, len(x)))].mean(1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    return dict(mean=float(x.mean()), ci95=[float(lo), float(hi)], excludes_0=bool(lo > 0 or hi < 0))


ap = argparse.ArgumentParser()
ap.add_argument('--tag', default='weighted_lam0.5')
ap.add_argument('--step', type=int, default=10000)
a = ap.parse_args()
E = {n: dict(np.load(os.path.join(EV, f'{n}.npz'))) for n in
     (f'{a.tag}_{a.step}', f'baseline_{a.step}', f'weighted_{a.step}', f'shuffled_{a.step}')}
new = E[f'{a.tag}_{a.step}']
out = dict(label='PILOT ONLY - g from the OFFICIAL BAIR checkpoints; never report as method results', tag=a.tag,
           means={n: {m: float(v[m].mean()) for m in METRICS if m in v} for n, v in E.items()},
           checkpoints={s: json.load(open(os.path.join(EV, f'{a.tag}_{s}.json'))) for s in (2500, 5000, 10000)
                        if os.path.exists(os.path.join(EV, f'{a.tag}_{s}.json'))}, differences={})
for ref in ('baseline', 'shuffled', 'weighted'):
    r = E[f'{ref}_{a.step}']
    assert (r['clip_idx'] == new['clip_idx']).all()
    out['differences'][f'{a.tag}-{ref}'] = {m: ci(new[m] - r[m]) for m in METRICS if m in new and m in r}

# section 5 rule, with this run in the "weighted" slot (shuffled control is the lambda=1 shuffled run)
D = out['differences']
dtop, drest, ws = D[f'{a.tag}-baseline']['loss_top20'], D[f'{a.tag}-baseline']['loss_rest'], D[f'{a.tag}-shuffled']['loss_top20']
if not dtop['excludes_0']:
    v = 'No effect'
elif dtop['mean'] > 0:
    v = 'No effect (worse on top-20% tokens)'
elif drest['mean'] > 0.02:
    v = 'Hurts the rest'
elif ws['mean'] < 0 and ws['excludes_0']:
    v = 'Mechanism works'
else:
    v = 'Inconclusive'
out['verdict'] = v
out['verdict_note'] = ('shuffled control was trained at lambda=1 (no lambda/2 shuffled run); '
                       'it is slightly worse than baseline, so comparing against baseline is the stricter test')
json.dump(out, open(os.path.join(RES, 'lam_compare.json' if a.tag == 'weighted_lam0.5' else f'compare_{a.tag}.json'), 'w'), indent=1)
print('verdict:', v)
for k, d in D.items():
    print(k, ' '.join(f"{m}={d[m]['mean']:+.4f}[{d[m]['ci95'][0]:+.4f},{d[m]['ci95'][1]:+.4f}]"
                      for m in ('loss_top20', 'loss_rest', 'loss_all', 'shuf_gap_top20', 'psnr_true', 'lpips_true') if m in d))
