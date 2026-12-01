"""A-prime weight source: can a cheaper signal stand in for g = L_free - L_cond?

Usage (from anywhere, CPU only):  python diagnostics/weight_source.py
Reads diagnostics/results/action_gain_tokens.npz (dev split, from action_gain.py)
and writes diagnostics/results/weight_source.json.

Candidates:
  * L_free (action-free model loss): ranked, top 20% taken.
  * changed (token != previous frame's token at the same slot): binary, so it
    selects a fixed set (~70% of tokens) rather than a top 20%. Defined only for
    frames f=1..14, so the proxy and its matched comparisons use that subset.
Overlap = fraction of the selected tokens that are also in the top 20% by g
(chance = 20%). g+ share = share of total g+ = sum max(0, g) carried by the
selected tokens.
"""
import json
import os

import numpy as np
from scipy.stats import spearmanr

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
d = np.load(os.path.join(RES, 'action_gain_tokens.npz'))
TOP = 0.2


def top_mask(x, frac=TOP):
    k = int(round(frac * x.size))
    m = np.zeros(x.size, bool)
    m[np.argsort(-x, kind='stable')[:k]] = True
    return m


def stats(sel, g):
    gp = np.maximum(g, 0)
    top_g = top_mask(g)  # ranking by g == ranking by g+ for the top 20% (top 20% all have g > 0 here)
    return dict(n_selected=int(sel.sum()), frac_selected=float(sel.mean()),
                overlap_with_top20_by_g=float(top_g[sel].mean()),
                g_plus_share=float(gp[sel].sum() / gp.sum()))


def block(L_free, g, changed=None):
    out = {}
    out['n_tokens'] = int(g.size)
    out['spearman_L_free_vs_g'] = float(spearmanr(L_free, g).statistic)
    out['top20_by_g'] = stats(top_mask(g), g)
    out['top20_by_L_free'] = stats(top_mask(L_free), g)
    if changed is not None:
        s = stats(changed, g)
        # size-matched: a random 20%-of-all-tokens subset drawn from the changed set
        # keeps the same per-token rates, so its share scales by 0.2 / frac_changed
        s['g_plus_share_size_matched_to_20pct'] = s['g_plus_share'] * TOP / s['frac_selected']
        s['spearman_changed_vs_g'] = float(spearmanr(changed.astype(float), g).statistic)
        out['changed_vs_prev'] = s
    out['chance_overlap'] = TOP
    return out


g, Lf = d['g'], d['L_free']
assert np.maximum(g, 0).ravel()[top_mask(g.ravel())].min() > 0
res = dict(split='dev', n_clips=int(g.shape[0]), top_fraction=TOP,
           all_frames_0_to_14=block(Lf.ravel(), g.ravel()),
           frames_1_to_14=block(Lf[:, 1:].ravel(), g[:, 1:].ravel(), d['changed_vs_prev'][:, 1:].ravel()))
json.dump(res, open(os.path.join(RES, 'weight_source.json'), 'w'), indent=1)
print(json.dumps(res, indent=1))
