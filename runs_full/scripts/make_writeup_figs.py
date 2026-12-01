"""Figures + numbers for the teammate writeup (runs_full/results/writeup/).

All paired differences are recomputed here the same way from the per-clip eval files: mean over the 1,000 dev clips
(generation: the clips each eval generated), 95% percentile bootstrap, 10,000 resamples, seed 0. Test-set rows are
read from the test_results.json files (same bootstrap). Nothing is retrained or re-evaluated.
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

R = '/home/avid/gen_air/iVideoGPT'
OUT = os.path.join(R, 'runs_full/results/writeup'); os.makedirs(OUT, exist_ok=True)
PE, PB, GE, FE = (os.path.join(R, p) for p in ('pilot/results/eval', 'pilot/results/planB/eval', 'pilot/results/gated/eval', 'runs_full/results/eval'))

# reference palette (dataviz skill, light mode)
SURF, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
BLUE, ORANGE, AQUA, YELLOW = '#2a78d6', '#eb6834', '#1baf7a', '#eda100'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.edgecolor': GRID, 'axes.labelcolor': INK2,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.facecolor': SURF, 'figure.facecolor': SURF,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID,
                     'grid.linewidth': 0.8, 'axes.axisbelow': True, 'text.color': INK})


def load(path):
    z = np.load(path); d = {k: z[k] for k in z.files}
    for a, b in (('ce_top20', 'loss_top20'), ('ce_rest', 'loss_rest'), ('ce_all', 'loss_all')):
        if a in d: d[b] = d[a]
    return d


def ci(x):
    b = x[np.random.default_rng(0).integers(0, len(x), size=(10000, len(x)))].mean(1)
    lo, hi = np.percentile(b, [2.5, 97.5]); return float(x.mean()), float(lo), float(hi)


def diff(a, b, gen_a=None, gen_b=None):
    assert (a['clip_idx'] == b['clip_idx']).all()
    r = {m: ci(a[m] - b[m]) for m in ('loss_top20', 'loss_rest', 'loss_all')}
    ga, gb = (gen_a or a), (gen_b or b)
    if 'psnr_true' in ga and 'psnr_true' in gb:
        assert len(ga['psnr_true']) == len(gb['psnr_true'])
        if 'clip_idx' in ga and gen_a is not None: assert (ga['clip_idx'] == gb['clip_idx']).all()
        r['psnr_true'] = ci(ga['psnr_true'] - gb['psnr_true']); r['n_gen'] = len(ga['psnr_true'])
    return r


pb10 = load(f'{PE}/baseline_10000.npz')
rows = []  # (group, label, diff dict)
for name, lab in (('weighted', 'A′ loss weighting, official g, λ = 2.26'),
                  ('weighted_lam0.5', 'A′, official g, λ/2'),
                  ('weighted_unnorm_lam0.5', 'A′, official g, λ/2, unnormalised'),
                  ('weighted_anneal_lam0.5', 'A′, official g, λ/2 annealed to 0'),
                  ('shuffled', 'Control: shuffled weights, λ = 2.26')):
    rows.append(('pilot', lab, diff(load(f'{PE}/{name}_10000.npz'), pb10)))
rows.append(('pilot', 'A′, own g (our 10k baseline), λ/2', diff(load(f'{FE}/Aprime_own_lam0.5_10000.npz'), pb10)))
bB = load(f'{PB}/baseline_10000.npz')
rows.append(('pilot', 'Label smoothing, distance-aware (Plan B)', diff(load(f'{PB}/B_distance_10000.npz'), bB)))
rows.append(('pilot', 'Label smoothing, uniform', diff(load(f'{PB}/B_uniform_10000.npz'), bB)))
rows.append(('pilot', 'Gated attention', diff(load(f'{GE}/gated_attn_10000.npz'), pb10,
                                              load(f'{GE}/gated_attn_10000_gen.npz'), bB)))
rows.append(('full', 'A′, own g, λ/2, augmented (dev)', diff(load(f'{FE}/Aprime_aug_lam0.5_100000.npz'), load(f'{FE}/baseline_aug_100000.npz'),
                                                         load(f'{FE}/Aprime_aug_lam0.5_100000_gen.npz'), load(f'{FE}/baseline_aug_100000_gen.npz'))))
ta = json.load(open(os.path.join(R, 'runs_full/results/test_aug/test_results.json')))
t = ta['differences']['Aprime_aug_100000-baseline_aug_100000']
rows.append(('full', 'A′, own g, λ/2, augmented (test)', {
    'loss_top20': (t['ce_top20']['mean'], *t['ce_top20']['ci95']), 'loss_rest': (t['ce_rest']['mean'], *t['ce_rest']['ci95']),
    'loss_all': (t['ce_all']['mean'], *t['ce_all']['ci95']), 'psnr_true': (t['psnr_true']['mean'], *t['psnr_true']['ci95']), 'n_gen': 256}))
json.dump([dict(group=g, label=l, **d) for g, l, d in rows], open(f'{OUT}/ablations.json', 'w'), indent=1)

# ---------------- Fig 3: ablation forest plot
panels = [('loss_top20', 'Δ CE, top-20% action tokens\n(lower is better)'), ('loss_rest', 'Δ CE, other 80% of tokens\n(lower is better)'),
          ('loss_all', 'Δ CE, all tokens\n(lower is better)'), ('psnr_true', 'Δ PSNR, true actions (dB)\n(higher is better)')]
n = len(rows); y = np.arange(n)[::-1].astype(float); y[-0:] = y
gap = np.array([0.0 if g == 'pilot' else -0.8 for g, _, _ in rows]); y = y + gap  # visual gap before full-run rows
fig, axes = plt.subplots(1, 4, figsize=(13.5, 0.42 * n + 1.9), sharey=True, gridspec_kw=dict(wspace=0.08))
for ax, (m, title) in zip(axes, panels):
    ax.axvline(0, color=INK2, lw=1.0, zorder=1)
    for yi, (g, lab, d) in zip(y, rows):
        if m not in d: continue
        mu, lo, hi = d[m]; c = BLUE if g == 'full' else '#8a8984'
        ax.plot([lo, hi], [yi, yi], color=c, lw=2, solid_capstyle='round', zorder=2)
        ax.plot(mu, yi, 'o', ms=7, color=c, mec=SURF, mew=1.5, zorder=3)
    ax.set_title(title, fontsize=9.5, color=INK, loc='left'); ax.grid(axis='y', visible=False)
    ax.tick_params(axis='y', length=0)
axes[0].set_yticks(y); axes[0].set_yticklabels([lab for _, lab, _ in rows], fontsize=9.5, color=INK)
for ax in axes: ax.set_ylim(y.min() - 0.7, y.max() + 0.7)
from matplotlib.lines import Line2D  # noqa: E402
fig.legend(handles=[Line2D([], [], color='#8a8984', marker='o', lw=2, label='Pilot: 10k steps, dev, un-augmented cache, vs matched 10k baseline'),
                    Line2D([], [], color=BLUE, marker='o', lw=2, label='Full run: 100k steps, augmented, vs matched augmented baseline')],
           loc='lower left', bbox_to_anchor=(0.0, -0.02), ncol=2, frameon=False, fontsize=9)
fig.suptitle('Every change tried so far, as the difference from its matched baseline (mean and 95% CI)', x=0.0, ha='left', fontsize=11.5, color=INK)
fig.savefig(f'{OUT}/fig3_ablations.png', dpi=170, bbox_inches='tight'); plt.close(fig)

# ---------------- Fig 1: dev CE vs step
fr = json.load(open(os.path.join(R, 'runs_full/results/full_results.json')))['runs']
steps = [25000, 50000, 75000, 100000]
series = [('baseline_aug', 'Baseline, augmented', BLUE), ('Aprime_aug_lam0.5', 'A′, augmented', ORANGE),
          ('Aprime_own_lam0.5', 'A′, no augmentation', AQUA)]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw=dict(wspace=0.28))
for ax, (m, title) in zip(axes, (('loss_all', 'Dev CE, all tokens'), ('loss_top20', 'Dev CE, top-20% action tokens'))):
    for key, lab, c in series:
        st = [10000] + steps if str(10000) in fr[key]['ce'] else steps
        v = [fr[key]['ce'][str(s)][m] for s in st]
        ax.plot(np.array(st) / 1000, v, color=c, lw=2, marker='o', ms=6, mec=SURF, mew=1.5, label=lab)
        if m == 'loss_all':
            ax.annotate(lab, (st[-1] / 1000, v[-1]), xytext=(6, 0), textcoords='offset points', va='center', fontsize=9, color=INK2)
    ax.set_title(title, loc='left', fontsize=10.5); ax.set_xlabel('training step (thousands)'); ax.set_xlim(18, 128 if m == 'loss_all' else 106)
    ax.set_xticks([25, 50, 75, 100])
axes[0].set_ylabel('cross-entropy (nats)')
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=9, loc='upper center', bbox_to_anchor=(0.5, -0.02), ncol=3)
fig.suptitle('Without augmentation dev CE turns up after 25k; with augmentation both arms keep improving to 100k', x=0.07, ha='left', fontsize=11.5)
fig.savefig(f'{OUT}/fig1_dev_curves.png', dpi=170, bbox_inches='tight'); plt.close(fig)

# ---------------- Fig 2: test set vs official checkpoint
t1 = json.load(open(os.path.join(R, 'runs_full/results/test/test_results.json')))
D = {'baseline_aug': ta['differences']['baseline_aug_100000-official_act_cond'],
     'Aprime_aug': ta['differences']['Aprime_aug_100000-official_act_cond'],
     'Aprime_own': t1['differences']['Aprime_own_100000-official_act_cond']}
M = {k: ta['means'][k] for k in ta['means']}
models = [('baseline_aug', 'Baseline, augmented', BLUE), ('Aprime_aug', 'A′, augmented', ORANGE), ('Aprime_own', 'A′, no augmentation', AQUA)]
mets = [('ce_all', 'CE, all tokens (nats)', -1), ('psnr_true', 'PSNR, true actions (dB)', 1), ('lpips_true', 'LPIPS, true actions', -1), ('fvd_true', 'FVD, true actions', -1)]
fig, axes = plt.subplots(1, 4, figsize=(13.5, 2.6), sharey=True, gridspec_kw=dict(wspace=0.1))
for ax, (m, title, better) in zip(axes, mets):
    ax.axvline(0, color=INK2, lw=1.0)
    for yi, (k, lab, c) in zip([2, 1, 0], models):
        d = D[k][m]; mu = d.get('mean', d.get('point')); lo, hi = d['ci95']
        ax.plot([lo, hi], [yi, yi], color=c, lw=2, solid_capstyle='round'); ax.plot(mu, yi, 'o', ms=7, color=c, mec=SURF, mew=1.5)
    ax.set_title(f"{title}\n{'higher' if better > 0 else 'lower'} is better", loc='left', fontsize=9.5)
    ax.grid(axis='y', visible=False); ax.tick_params(axis='y', length=0)
axes[0].set_yticks([2, 1, 0]); axes[0].set_yticklabels([l for _, l, _ in models], fontsize=9.5, color=INK); axes[0].set_ylim(-0.6, 2.6)
fig.suptitle('Test set (256 official BAIR clips): difference from the official action-conditioned checkpoint (0 = same as official)', x=0.0, y=1.13, ha='left', fontsize=11.5)
fig.savefig(f'{OUT}/fig2_test_vs_official.png', dpi=170, bbox_inches='tight'); plt.close(fig)

summary = dict(test_means={k: {m: round(v[m], 4) for m in ('ce_all', 'ce_top20', 'ce_rest', 'psnr_true', 'lpips_true', 'fvd_true')} for k, v in M.items()},
               test_aprime_own=dict((m, round(t1['means']['Aprime_own_100000'][m], 4)) for m in ('ce_all', 'psnr_true', 'lpips_true', 'fvd_true')))
json.dump(summary, open(f'{OUT}/test_summary.json', 'w'), indent=1)
for g, l, d in rows:
    print(f"{g:5s} {l:48s} " + ' '.join(f"{m}={d[m][0]:+.3f}[{d[m][1]:+.3f},{d[m][2]:+.3f}]" for m in ('loss_top20', 'loss_rest', 'loss_all', 'psnr_true') if m in d), d.get('n_gen'))
