"""Pilot sections 4-6: compare runs, apply the decision rule, plot, write pilot_results.json + report draft.

Usage (from anywhere):  python pilot/analyze_pilot.py
Reads pilot/results/eval/*.json|npz, pilot/runs/*/train_log.jsonl, profile.json, cache meta, g_meta.
Writes pilot/results/pilot_results.json, train_curves.png, dev_metrics_vs_step.png and
PILOT_REPORT_AUTO.md (machine-written draft; the curated report is PILOT_REPORT.md).
Bootstrap: 10,000 resamples of clips, seed 0, percentile 95% CI on mean per-clip differences.
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'diagnostics'))
from common import REPO  # noqa: E402

PILOT = os.path.join(REPO, 'pilot')
RES = os.path.join(PILOT, 'results')
EV = os.path.join(RES, 'eval')
RUNS = ['baseline', 'weighted', 'shuffled']
METRICS = ['loss_top20', 'loss_rest', 'loss_all', 'gain_all', 'gain_top20', 'shuf_gap_all', 'shuf_gap_top20',
           'psnr_true', 'lpips_true', 'psnr_shuf', 'lpips_shuf']
N_BOOT = 10000


def jl(path):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


def load_eval(name):
    p = os.path.join(EV, f'{name}.npz')
    return dict(np.load(p)) if os.path.exists(p) else None


def ci(x):
    rng = np.random.default_rng(0)
    b = x[rng.integers(0, len(x), size=(N_BOOT, len(x)))].mean(1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    return dict(mean=float(x.mean()), ci95=[float(lo), float(hi)], excludes_0=bool(lo > 0 or hi < 0))


out = dict(label='PILOT ONLY - feasibility check; weights g come from the OFFICIAL BAIR checkpoints; '
                 'never report these numbers as the method\'s results')
for f, key in ((os.path.join(PILOT, 'cache', 'meta.json'), 'cache'), (os.path.join(PILOT, 'cache', 'g_meta.json'), 'g'),
               (os.path.join(PILOT, 'runs', 'P0_profile', 'profile.json'), 'profile'),
               (os.path.join(PILOT, 'results', 'schedule.json'), 'schedule')):
    if os.path.exists(f):
        out[key] = json.load(open(f))
final = out.get('schedule', {}).get('steps', 10000)
ckpts = out.get('schedule', {}).get('save_at', [2500, 5000, 10000])

# training logs, first-batch identity, loss checks
out['runs'] = {}
first = {}
for r in RUNS:
    recs = jl(os.path.join(PILOT, 'runs', r, 'train_log.jsonl'))
    meta = [x['meta'] for x in recs if 'meta' in x]
    fb = [x['first_batches'] for x in recs if 'first_batches' in x and x['first_batches']['step'] < 3]
    first[r] = [(x['step'], x['checksum'], x['window_idx_head']) for x in fb[:3]]
    lc = [x['loss_check'] for x in recs if 'loss_check' in x]
    steps = [x for x in recs if 'step' in x and 'train_objective' in x]
    out['runs'][r] = dict(meta=meta[0] if meta else None, n_starts=len(meta), resumed_from=[m['start_step'] for m in meta[1:]],
                          loss_check=lc[0] if lc else None, last_step=steps[-1]['step'] if steps else 0,
                          first_batches=first[r])
fb_ok = [first[r] for r in RUNS if first[r]]
out['identical_first_batches_across_runs'] = bool(len(fb_ok) == 3 and all(f == fb_ok[0] for f in fb_ok))

# evaluations
out['eval'] = {}
for p in sorted(glob.glob(os.path.join(EV, '*.json'))):
    out['eval'][os.path.basename(p)[:-5]] = json.load(open(p))
E = {r: load_eval(f'{r}_{final}') for r in RUNS}
E['step0'] = load_eval('step0')
out['differences'] = {}
for a, b in (('weighted', 'baseline'), ('weighted', 'shuffled'), ('shuffled', 'baseline'),
             ('baseline', 'step0'), ('weighted', 'step0')):
    if E[a] is None or E[b] is None:
        continue
    assert (E[a]['clip_idx'] == E[b]['clip_idx']).all()
    out['differences'][f'{a}-{b}'] = {m: ci(E[a][m] - E[b][m]) for m in METRICS if m in E[a] and m in E[b]}

# decision rule (section 5)
verdict, reasons = 'INCOMPLETE (missing evaluations)', []
D = out['differences']
if 'weighted-baseline' in D and 'weighted-shuffled' in D and 'shuffled-baseline' in D:
    dtop, drest = D['weighted-baseline']['loss_top20'], D['weighted-baseline']['loss_rest']
    ws, sb = D['weighted-shuffled']['loss_top20'], D['shuffled-baseline']['loss_top20']
    sig_better = dtop['mean'] < 0 and dtop['excludes_0']
    w_beats_s = ws['mean'] < 0 and ws['excludes_0']
    reweighting = (not ws['excludes_0']) and sb['mean'] < 0 and sb['excludes_0'] and sig_better
    if not dtop['excludes_0']:
        verdict = 'No effect'; reasons.append('CI of delta_top includes 0 -> recommend switching the extension to Plan B')
    elif dtop['mean'] > 0:
        verdict = 'No effect (weighted is worse on top-20% tokens)'; reasons.append('delta_top > 0 with CI excluding 0 -> Plan B')
    elif drest['mean'] > 0.02:
        verdict = 'Hurts the rest'; reasons.append('delta_rest > +0.02 nats -> try a smaller lambda, e.g. lambda/2')
    elif w_beats_s:
        verdict = 'Mechanism works'
    elif reweighting:
        verdict = 'Reweighting effect'; reasons.append('shuffled ~ weighted and both beat baseline: the gain is not from targeting')
    else:
        verdict = 'Inconclusive'; reasons.append('delta_top < 0 but weighted does not beat shuffled (CI includes 0), and shuffled does not clearly beat baseline')
    if reweighting and verdict != 'Reweighting effect':
        reasons.append('FLAG: shuffled ~ weighted and both beat baseline (reweighting effect)')
    out['decision'] = dict(delta_top=dtop, delta_rest=drest, weighted_minus_shuffled_top=ws, shuffled_minus_baseline_top=sb,
                           delta_rest_threshold=0.02)
out['verdict'] = verdict
out['verdict_notes'] = reasons
json.dump(out, open(os.path.join(RES, 'pilot_results.json'), 'w'), indent=1)

# ---------------------------------------------------------------- plots
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
COL = dict(baseline='#2a78d6', weighted='#eb6834', shuffled='#1baf7a')


def style(ax, title, xl, yl):
    ax.set_facecolor(SURF); ax.set_title(title, loc='left', fontsize=10, color=INK)
    ax.set_xlabel(xl, color=INK2, fontsize=8); ax.set_ylabel(yl, color=INK2, fontsize=8)
    ax.grid(axis='y', color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(colors=INK2, labelsize=7)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(GRID)


fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), dpi=150, facecolor=SURF)
for r in RUNS:
    recs = [x for x in jl(os.path.join(PILOT, 'runs', r, 'train_log.jsonl')) if 'train_objective' in x]
    if not recs:
        continue
    st = np.array([x['step'] for x in recs])
    axs[0].plot(st, [x['train_objective'] for x in recs], color=COL[r], lw=1.5, label=r)
    axs[1].plot(st, [x['train_ce_dyn'] for x in recs], color=COL[r], lw=1.5, label=r)
style(axs[0], 'Training objective (as optimised)', 'step', 'loss (nats)')
style(axs[1], 'Unweighted CE on dynamics tokens (train batches)', 'step', 'CE (nats)')
for ax in axs:
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2)
fig.text(0.01, 0.01, 'PILOT ONLY. 50-step averages. Weighted/shuffled objectives are weighted means, not comparable to baseline in level.',
         fontsize=6.5, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(os.path.join(RES, 'train_curves.png'), facecolor=SURF); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), dpi=150, facecolor=SURF)
for j, met in enumerate(['loss_top20', 'loss_rest']):
    for r in RUNS:
        xs, ys = [], []
        for s in [0] + list(ckpts):
            e = out['eval'].get('step0' if s == 0 else f'{r}_{s}')
            if e:
                xs.append(s); ys.append(e[met])
        if xs:
            axs[j].plot(xs, ys, color=COL[r], lw=2, marker='o', ms=4, label=r)
    style(axs[j], f'Dev {"top-20% action tokens" if j == 0 else "other 80% dynamics tokens"}: CE', 'checkpoint step', 'CE (nats)')
    axs[j].legend(frameon=False, fontsize=8, labelcolor=INK2)
fig.text(0.01, 0.01, 'PILOT ONLY. 1,000 dev clips, teacher forcing. Step 0 = OXE act-free init with zero action layer.',
         fontsize=6.5, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(os.path.join(RES, 'dev_metrics_vs_step.png'), facecolor=SURF); plt.close(fig)

# ---------------------------------------------------------------- auto report draft
L = ['# PILOT_REPORT_AUTO (machine-written draft; PILOT ONLY, never report as method results)', '',
     f'**Verdict: {verdict}.** ' + ' '.join(reasons), '']
if 'profile' in out:
    p = out['profile']
    L.append(f"Profiling: micro-batch {p['micro_batch']} x accum {p['grad_accum']}, {p['tokens_per_s']:.0f} tokens/s, "
             f"{p['step_time']:.3f} s/step, peak {p['peak_mem_allocated_gb']:.1f} GB allocated, "
             f"full 100k-step run ~{p['hours_full_100k_run']:.1f} h.")
if 'g' in out:
    L.append(f"lambda = {out['g']['lambda']:.4f} (mean g+ = {out['g']['mean_g_plus']:.4f}).")
L += ['', '| model | ' + ' | '.join(METRICS) + ' |', '|' + '---|' * (len(METRICS) + 1)]
for name in ['step0'] + [f'{r}_{final}' for r in RUNS]:
    e = out['eval'].get(name)
    if e:
        L.append(f'| {name} | ' + ' | '.join(f"{e[m]:.4f}" if m in e else '-' for m in METRICS) + ' |')
L += ['', '| difference | ' + ' | '.join(METRICS[:7]) + ' |', '|' + '---|' * 8]
for k, v in out['differences'].items():
    L.append(f'| {k} | ' + ' | '.join(f"{v[m]['mean']:+.4f} [{v[m]['ci95'][0]:+.4f}, {v[m]['ci95'][1]:+.4f}]" if m in v else '-'
                                      for m in METRICS[:7]) + ' |')
open(os.path.join(RES, 'PILOT_REPORT_AUTO.md'), 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
