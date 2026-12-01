"""Pilot step 2.2: PILOT-ONLY weights g = L_free - L_cond from the two OFFICIAL BAIR checkpoints.

Usage (from anywhere):  python pilot/compute_g.py
Needs pilot/cache/ from build_cache.py. Writes pilot/cache/:
  train_g_pilot_official.npy  float16 [W, 240]  g per future dynamics token (frame-major, 15 x 16)
  dev_L_free.npy              float32 [2163, 240] official act-free CE on the dev cache (eval metric 4)
  g_meta.json                 lambda = 1 / mean(max(0, g)), timing, bf16-vs-fp32 check
These weights come from the official act-cond checkpoint and are for the pilot ONLY;
the real experiment must use g from the team's own early checkpoint.

Teacher-forced per-token CE, logits shifted by one (logits[:, t-1] predicts tokens[:, t]),
same targets as the built-in loss. Training windows use bf16 autocast for speed (fp32 would
take ~2.5 h); a 512-window dev sample is scored both ways and the agreement is recorded.
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'diagnostics'))
from common import REPO, ALL_DYN_POS, load_cond_model, load_free_model, device  # noqa: E402

CACHE = os.path.join(REPO, 'pilot', 'cache')
TGT = torch.from_numpy(ALL_DYN_POS.ravel() - 1).to(device)  # logit index predicting each dyn token
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
cond, free = load_cond_model(), load_free_model()


def dyn_ce(model, tokens, actions=None):
    out = model(input_ids=tokens, action=actions) if actions is not None else model(input_ids=tokens)
    lg = out.logits[:, TGT].float()                                   # [B, 240, V]
    return F.cross_entropy(lg.transpose(1, 2), tokens[:, TGT + 1], reduction='none')  # [B, 240]


@torch.no_grad()
def score(tokens_np, actions_np, bs, bf16, which=('free', 'cond')):
    n = len(tokens_np)
    res = {k: np.zeros((n, 240), np.float32) for k in which}
    t0 = time.time()
    for i in range(0, n, bs):
        tk = torch.from_numpy(tokens_np[i:i + bs].astype(np.int64)).to(device)
        ac = torch.from_numpy(np.asarray(actions_np[i:i + bs])).to(device)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=bf16):
            if 'free' in which:
                res['free'][i:i + bs] = dyn_ce(free, tk).cpu().numpy()
            if 'cond' in which:
                res['cond'][i:i + bs] = dyn_ce(cond, tk, ac).cpu().numpy()
        if (i // bs) % 500 == 0:
            el = time.time() - t0
            print(f'{i + len(tk)}/{n} windows, {el:.0f}s, eta {el / (i + len(tk)) * (n - i - len(tk)):.0f}s', flush=True)
    return res, time.time() - t0


meta = {}
dev_tok, dev_act = np.load(os.path.join(CACHE, 'dev_tokens.npy')), np.load(os.path.join(CACHE, 'dev_actions.npy'))

# dev: fp32 (for eval metric 4), and bf16-vs-fp32 agreement on 512 windows
dev32, meta['dev_fp32_seconds'] = score(dev_tok, dev_act, 64, bf16=False)
np.save(os.path.join(CACHE, 'dev_L_free.npy'), dev32['free'])
dev16, _ = score(dev_tok[:512], dev_act[:512], 64, bf16=True)
g32, g16 = dev32['free'][:512] - dev32['cond'][:512], dev16['free'] - dev16['cond']
meta['bf16_vs_fp32_on_512_dev_windows'] = dict(
    pearson_g=float(np.corrcoef(g32.ravel(), g16.ravel())[0, 1]),
    mean_abs_diff_g=float(np.abs(g32 - g16).mean()), mean_g_fp32=float(g32.mean()), mean_g_bf16=float(g16.mean()),
    top20_overlap=float(np.isin(np.argsort(-g16.ravel())[:int(0.2 * g16.size)],
                                np.argsort(-g32.ravel())[:int(0.2 * g32.size)]).mean()))
# agreement of the TF32-off dev cache with the diagnostic's dev tokens
diag = np.load(os.path.join(REPO, 'diagnostics', 'results', 'action_gain_tokens.npz'))
meta['dev_cache_vs_diagnostic_token_agreement'] = float(
    (dev_tok[:, ALL_DYN_POS.ravel()].reshape(-1, 15, 16) == diag['gt_dyn_tokens']).mean())
meta['dev_g_fp32_vs_diagnostic_g_pearson'] = float(np.corrcoef(
    (dev32['free'] - dev32['cond']).ravel(), diag['g'].reshape(len(dev_tok), -1).ravel())[0, 1])
print(json.dumps(meta, indent=1), flush=True)
if '--dev_only' in sys.argv:  # test mode: dev_L_free.npy + checks only, no g_meta.json
    sys.exit(0)

# training windows: bf16
tr_tok = np.load(os.path.join(CACHE, 'train_tokens.npy'), mmap_mode='r')
tr_act = np.load(os.path.join(CACHE, 'train_actions.npy'), mmap_mode='r')
gout = np.lib.format.open_memmap(os.path.join(CACHE, 'train_g_pilot_official.npy'), 'w+', np.float16, (len(tr_tok), 240))
CH = 64 * 200
t0 = time.time()
gp_sum, n_tok = 0.0, 0
for i in range(0, len(tr_tok), CH):
    r, _ = score(tr_tok[i:i + CH], tr_act[i:i + CH], 128, bf16=True)
    g = r['free'] - r['cond']
    gout[i:i + len(g)] = g.astype(np.float16)
    gp_sum += float(np.maximum(g, 0).astype(np.float64).sum()); n_tok += g.size
    print(f'[g] {i + len(g)}/{len(tr_tok)} windows, {time.time() - t0:.0f}s', flush=True)
gout.flush()
g16_all = np.load(os.path.join(CACHE, 'train_g_pilot_official.npy'), mmap_mode='r')
meta.update(train_seconds=time.time() - t0, n_train_windows=int(len(tr_tok)), n_train_tokens=int(n_tok),
            mean_g_plus_fp32=gp_sum / n_tok, autocast='bf16 (training windows)',
            label='PILOT ONLY: g from official BAIR act-free and act-cond checkpoints')
# lambda from the stored float16 values (what training actually uses)
gp16, g_sum = 0.0, 0.0
for i in range(0, len(g16_all), 100000):
    c = np.asarray(g16_all[i:i + 100000], np.float64)
    gp16 += float(np.maximum(c, 0).sum()); g_sum += float(c.sum())
meta['mean_g_plus'] = gp16 / n_tok
meta['lambda'] = 1.0 / meta['mean_g_plus']
meta['mean_g'] = g_sum / n_tok
json.dump(meta, open(os.path.join(CACHE, 'g_meta.json'), 'w'), indent=1)
print(json.dumps(meta, indent=1))
