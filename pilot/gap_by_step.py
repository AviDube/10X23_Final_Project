"""PILOT ONLY: top-20% / rest dev CE at each checkpoint and the difference vs baseline (CPU only).

Usage (from anywhere):  python pilot/gap_by_step.py [run ...]
Reads pilot/results/eval/<run>_<step>.npz; writes pilot/results/gap_by_step.json.
Same bootstrap as analyze_pilot.py (10,000 resamples of clips, seed 0, percentile 95% CI).
"""
import json, os, sys
import numpy as np
EV = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'eval')
RUNS = sys.argv[1:] or ['weighted', 'weighted_lam0.5']
def ci(x):
    b = x[np.random.default_rng(0).integers(0, len(x), size=(10000, len(x)))].mean(1)
    return dict(mean=float(x.mean()), ci95=[float(v) for v in np.percentile(b, [2.5, 97.5])])
out = {}
for s in (2500, 5000, 10000):
    B = np.load(os.path.join(EV, f'baseline_{s}.npz'))
    out[s] = {'baseline': {m: float(B[m].mean()) for m in ('loss_top20', 'loss_rest')}}
    for r in RUNS:
        p = os.path.join(EV, f'{r}_{s}.npz')
        if not os.path.exists(p):
            continue
        E = np.load(p); assert (E['clip_idx'] == B['clip_idx']).all()
        out[s][r] = {m: float(E[m].mean()) for m in ('loss_top20', 'loss_rest')}
        out[s][r].update({f'd_{m}': ci(E[m] - B[m]) for m in ('loss_top20', 'loss_rest', 'loss_all')})
json.dump(out, open(os.path.join(os.path.dirname(EV), 'gap_by_step.json'), 'w'), indent=1)
print(f"{'step':>6} {'run':<18} {'top20':>7} {'rest':>7} {'d_top20 [CI]':>26} {'d_rest [CI]':>26} {'d_all':>8}")
for s, d in out.items():
    print(f"{s:>6} {'baseline':<18} {d['baseline']['loss_top20']:7.4f} {d['baseline']['loss_rest']:7.4f}")
    for r in RUNS:
        if r in d:
            v = d[r]; f = lambda k: f"{v[k]['mean']:+.4f} [{v[k]['ci95'][0]:+.4f},{v[k]['ci95'][1]:+.4f}]"
            print(f"{s:>6} {r:<18} {v['loss_top20']:7.4f} {v['loss_rest']:7.4f} {f('d_loss_top20'):>26} {f('d_loss_rest'):>26} {v['d_loss_all']['mean']:+8.4f}")
