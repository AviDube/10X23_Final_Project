"""Step 4.5 (required): where actions matter, teacher forcing on the dev split.

Usage (from iVideoGPT/):  python diagnostics/action_gain.py
Per future dynamics token: L_cond (act-cond model, real actions), L_free (act-free
model), g = L_free - L_cond. Writes diagnostics/results/action_gain_tokens.npz,
action_gain_heatmap.png, action_gain_summary.json (incl. sanity check 6) and
action_gain_concentration.json (addendum item 1: share of total g+ = max(0, g)
carried by the top 20% of tokens).
"""
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from common import (RESULTS, CONTEXT, ALL_DYN_POS, dyn_grid, load_tokenizer, load_cond_model,
                    load_free_model, make_dataset, set_seed, device)

set_seed(0)
tok, cond, free = load_tokenizer(), load_cond_model(), load_free_model()
ds = make_dataset('dev')
dl = torch.utils.data.DataLoader(ds, batch_size=32, shuffle=False, num_workers=8)
tgt_pos = torch.from_numpy(ALL_DYN_POS.ravel()).to(device)  # 240 target positions


def per_token_ce(logits, tokens):
    # HF causal-LM convention: logits[:, t-1] predicts tokens[:, t]
    lg = logits[:, :-1].float()
    ce = F.cross_entropy(lg.transpose(1, 2), tokens[:, 1:], reduction='none')  # [B, 510]
    return ce


Lc, Lf, GT = [], [], []
loss_check = dict(builtin=[], ours_all_labeled=[], ours_dyn_only=[], sep_mean=[])
with torch.no_grad():
    for video, action in tqdm(dl, desc='teacher forcing'):
        video, action = video.to(device), action.to(device)
        tokens, labels = tok.tokenize(video, CONTEXT)
        oc = cond(input_ids=tokens, labels=labels, action=action)
        of = free(input_ids=tokens, labels=labels)
        ce_c, ce_f = per_token_ce(oc.logits, tokens), per_token_ce(of.logits, tokens)
        lab = labels[:, 1:] != -100
        lc = ce_c[:, tgt_pos - 1].reshape(-1, 15, 16)
        lf = ce_f[:, tgt_pos - 1].reshape(-1, 15, 16)
        Lc.append(lc.cpu().numpy()); Lf.append(lf.cpu().numpy()); GT.append(dyn_grid(tokens.cpu().numpy()))
        sep_mask = lab.clone(); sep_mask[:, tgt_pos - 1] = False
        n = len(video)
        loss_check['builtin'] += [oc.loss.item()] * n
        loss_check['ours_all_labeled'] += [(ce_c[lab].sum() / lab.sum()).item()] * n
        loss_check['ours_dyn_only'] += [lc.mean().item()] * n
        loss_check['sep_mean'] += [ce_c[sep_mask].mean().item()] * n

L_cond, L_free, gt_dyn = np.concatenate(Lc), np.concatenate(Lf), np.concatenate(GT)  # [C, 15, 16]
g = L_free - L_cond
changed = np.zeros_like(gt_dyn, dtype=bool)
changed[:, 1:] = gt_dyn[:, 1:] != gt_dyn[:, :-1]   # vs previous frame; frame 0 has no comparable predecessor
valid_cmp = np.zeros_like(changed); valid_cmp[:, 1:] = True
np.savez_compressed(os.path.join(RESULTS, 'action_gain_tokens.npz'), L_cond=L_cond, L_free=L_free, g=g,
                    gt_dyn_tokens=gt_dyn, changed_vs_prev=changed, has_prev_frame=valid_cmp,
                    filenames=np.array(ds.filenames))

# sanity check 6
lc_b = np.array(loss_check['builtin'])
summary = dict(
    n_clips=int(g.shape[0]), n_tokens=int(g.size),
    mean_L_cond=float(L_cond.mean()), mean_L_free=float(L_free.mean()), mean_g=float(g.mean()),
    mean_g_changed=float(g[changed].mean()), mean_g_same=float(g[valid_cmp & ~changed].mean()),
    n_changed=int(changed.sum()), n_same=int((valid_cmp & ~changed).sum()),
    mean_g_frame0=float(g[:, 0].mean()),
    heatmap_mean_g=g.mean(0).tolist(),
    loss_check=dict(
        builtin_outputs_loss=float(lc_b.mean()),
        mean_L_cond_dyn_tokens=float(np.mean(loss_check['ours_dyn_only'])),
        our_ce_over_all_labeled_positions=float(np.mean(loss_check['ours_all_labeled'])),
        mean_ce_on_separator_targets=float(np.mean(loss_check['sep_mean'])),
        note='builtin loss averages 254 labeled targets per clip: 240 dynamics tokens + 14 separators '
             '(positions 273..494; the first separator at 256 is labeled -100). Separators are deterministic, '
             'so their CE is ~0 and builtin ~= dyn_mean * 240/254.'),
)
lcheck = summary['loss_check']
lcheck['passed'] = bool(abs(lcheck['our_ce_over_all_labeled_positions'] - lcheck['builtin_outputs_loss']) < 1e-3)
json.dump(summary, open(os.path.join(RESULTS, 'action_gain_summary.json'), 'w'), indent=1)

# addendum item 1: concentration of g+
gp = np.maximum(g, 0).ravel()
srt = np.sort(gp)[::-1]
k = int(round(0.2 * srt.size))
share = float(srt[:k].sum() / srt.sum())
conc = dict(split='dev', n_tokens=int(srt.size), top_fraction=0.2, top_k_tokens=k,
            total_g_plus=float(srt.sum()), share_of_g_plus_in_top20pct=share,
            frac_tokens_with_g_positive=float((g > 0).mean()),
            threshold=0.5, plan_A_prime='go' if share >= 0.5 else 'no-go',
            share_top20pct_frames_1_to_14_only=None)
gp1 = np.sort(np.maximum(g[:, 1:], 0).ravel())[::-1]
conc['share_top20pct_frames_1_to_14_only'] = float(gp1[:int(round(0.2 * gp1.size))].sum() / gp1.sum())
top_mask = np.zeros(gp.size, bool); top_mask[np.argsort(-gp)[:k]] = True
conc['frac_of_top20pct_tokens_that_changed_vs_prev'] = float(changed.ravel()[top_mask & valid_cmp.ravel()].mean())
conc['frac_of_all_tokens_that_changed_vs_prev'] = float(changed[valid_cmp].mean())
json.dump(conc, open(os.path.join(RESULTS, 'action_gain_concentration.json'), 'w'), indent=1)
print(json.dumps({k: v for k, v in summary.items() if k != 'heatmap_mean_g'}, indent=1))
print(json.dumps(conc, indent=1))

# heatmap
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

INK, INK2, SURF = '#0b0b0b', '#52514e', '#fcfcfb'
cmap = LinearSegmentedColormap.from_list('div', ['#2a78d6', '#e4e3df', '#eb6834'])
H = g.mean(0)
v = max(abs(H.min()), abs(H.max()), 1e-6)
fig, ax = plt.subplots(figsize=(7.5, 5), dpi=150, facecolor=SURF)
im = ax.imshow(H, cmap=cmap, norm=TwoSlopeNorm(0, -v, v), aspect='auto')
ax.set_xticks(range(16)); ax.set_xticklabels([f'{i // 4},{i % 4}' for i in range(16)], fontsize=6, color=INK2)
ax.set_yticks(range(15)); ax.set_yticklabels(range(15), fontsize=7, color=INK2)
ax.set_xlabel('4x4 grid cell (row,col)', color=INK2); ax.set_ylabel('Future frame f', color=INK2)
ax.set_title(f'Mean action gain g = L_free - L_cond (nats), BAIR dev ({g.shape[0]} clips)',
             loc='left', fontsize=10, color=INK)
for s in ax.spines.values():
    s.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.03)
cb.ax.tick_params(labelsize=7, colors=INK2); cb.outline.set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(RESULTS, 'action_gain_heatmap.png'), facecolor=SURF)
