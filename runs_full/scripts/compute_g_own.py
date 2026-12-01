"""Full A' run, step 1: own weights g_own = L_free - L_own (NOT pilot weights; no official act-cond model).

Usage (from anywhere):  python runs_full/scripts/compute_g_own.py [--dev_only]
  L_free: official BAIR action-FREE checkpoint (diagnostics/common.load_free_model).
  L_own : our own baseline at 10% of the schedule, pilot/runs/baseline/ckpt_10000 (true actions).
Teacher-forced per-token CE on the 240 future dynamics tokens, bf16 autocast, logits shifted by one
(identical to pilot/compute_g.py except the second model). TF32 off.
Writes runs_full/weights/:
  g_own.npy          float16 [616515, 240]  training windows
  L_free_train.npy   float16 [616515, 240]  (fallback: action-free-only weights)
  dev_g_own.npy, dev_L_free_bf16.npy, dev_L_own.npy  float32 [2163, 240] (dev cache, same windows as the diagnostic)
  g_own_meta.json    lambda_own = 1/mean(max(0, g_own)), lambda_own/2, timings, weight-quality check, decision.
Weight-quality check uses the diagnostic's OFFICIAL dev g (diagnostics/results/action_gain_tokens.npz) only as a
measuring stick, exactly as diagnostics/weight_source.py (global top 20% over all 2163 x 240 dev tokens).
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'diagnostics')); sys.path.insert(0, os.path.join(ROOT, 'pilot'))
from common import REPO, ALL_DYN_POS, load_free_model, device  # noqa: E402
from train_pilot import build_model  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

CACHE = os.path.join(REPO, 'pilot', 'cache')
W = os.path.join(REPO, 'runs_full', 'weights')
OWN_CKPT = os.path.join(REPO, 'pilot', 'runs', 'baseline', 'ckpt_10000')
TGT = torch.from_numpy(ALL_DYN_POS.ravel() - 1).to(device)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
os.makedirs(W, exist_ok=True)

free = load_free_model()
own = build_model()
own.load_state_dict(load_file(os.path.join(OWN_CKPT, 'model.safetensors')), strict=True)
own.eval()


def dyn_ce(model, tokens, actions=None):
    out = model(input_ids=tokens, action=actions) if actions is not None else model(input_ids=tokens)
    lg = out.logits[:, TGT].float()
    return F.cross_entropy(lg.transpose(1, 2), tokens[:, TGT + 1], reduction='none')


@torch.no_grad()
def score(tok_np, act_np, bs=128):
    n = len(tok_np)
    rf, ro = np.zeros((n, 240), np.float32), np.zeros((n, 240), np.float32)
    for i in range(0, n, bs):
        tk = torch.from_numpy(np.asarray(tok_np[i:i + bs]).astype(np.int64)).to(device)
        ac = torch.from_numpy(np.asarray(act_np[i:i + bs])).to(device)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            rf[i:i + bs] = dyn_ce(free, tk).cpu().numpy()
            ro[i:i + bs] = dyn_ce(own, tk, ac).cpu().numpy()
    return rf, ro


def top_mask(x, frac=0.2):
    m = np.zeros(x.size, bool); m[np.argsort(-x, kind='stable')[:int(round(frac * x.size))]] = True; return m


def quality(score_vec, g_off):
    gp = np.maximum(g_off, 0); sel = top_mask(score_vec); tg = top_mask(g_off)
    return dict(g_plus_share_top20=float(gp[sel].sum() / gp.sum()), top20_overlap=float(tg[sel].mean()),
                spearman=float(spearmanr(score_vec, g_off).statistic))


meta = dict(label='FULL RUN (not pilot): g_own from official ACTION-FREE + own baseline ckpt_10000; no official act-cond model',
            own_ckpt='pilot/runs/baseline/ckpt_10000', free_ckpt='pretrained_models/ivideogpt-bair-64-act-free',
            autocast='bf16', tf32=False, torch=torch.__version__)
# ---- dev weight-quality check
t0 = time.time()
dev_tok, dev_act = np.load(os.path.join(CACHE, 'dev_tokens.npy')), np.load(os.path.join(CACHE, 'dev_actions.npy'))
dLf, dLo = score(dev_tok, dev_act, 64)
dg = dLf - dLo
np.save(os.path.join(W, 'dev_L_free_bf16.npy'), dLf); np.save(os.path.join(W, 'dev_L_own.npy'), dLo); np.save(os.path.join(W, 'dev_g_own.npy'), dg)
diag = np.load(os.path.join(REPO, 'diagnostics', 'results', 'action_gain_tokens.npz'))
assert [str(f) for f in diag['filenames']] == [l.strip() for l in open(os.path.join(CACHE, 'dev_files.txt')) if l.strip()]
g_off = diag['g'].reshape(len(dev_tok), 240).ravel()
wq = dict(g_own=quality(dg.ravel(), g_off), L_free_bf16=quality(dLf.ravel(), g_off),
          reference=dict(official_g_best_case=0.7220810055732727, action_free_only=0.4548957943916321),
          dev_windows=int(len(dev_tok)), n_tokens=int(g_off.size),
          dev_mean_g_own=float(dg.mean()), dev_mean_g_own_plus=float(np.maximum(dg, 0).mean()),
          note='dev cache tokens agree with the diagnostic tokens on 99.69% of dynamics tokens (pilot g_meta)',
          seconds=time.time() - t0)
wq['decision'] = 'g_own' if wq['g_own']['g_plus_share_top20'] > 0.4548957943916321 else 'L_free (action-free-only fallback)'
meta['weight_quality'] = wq
print(json.dumps(wq, indent=1), flush=True)
json.dump(meta, open(os.path.join(W, 'g_own_meta.json'), 'w'), indent=1)
if '--dev_only' in sys.argv:
    sys.exit(0)

# ---- training windows
tr_tok = np.load(os.path.join(CACHE, 'train_tokens.npy'), mmap_mode='r')
tr_act = np.load(os.path.join(CACHE, 'train_actions.npy'), mmap_mode='r')
N = len(tr_tok)
go = np.lib.format.open_memmap(os.path.join(W, 'g_own.npy.tmp'), 'w+', np.float16, (N, 240))
lf = np.lib.format.open_memmap(os.path.join(W, 'L_free_train.npy.tmp'), 'w+', np.float16, (N, 240))
CH = 64 * 200
t0 = time.time()
for i in range(0, N, CH):
    rf, ro = score(tr_tok[i:i + CH], tr_act[i:i + CH])
    go[i:i + len(rf)] = (rf - ro).astype(np.float16); lf[i:i + len(rf)] = rf.astype(np.float16)
    el = time.time() - t0
    print(f'[g_own] {i + len(rf)}/{N} windows, {el:.0f}s, eta {el / (i + len(rf)) * (N - i - len(rf)):.0f}s', flush=True)
go.flush(); lf.flush(); del go, lf
os.replace(os.path.join(W, 'g_own.npy.tmp'), os.path.join(W, 'g_own.npy'))
os.replace(os.path.join(W, 'L_free_train.npy.tmp'), os.path.join(W, 'L_free_train.npy'))
meta['train_seconds'] = time.time() - t0
meta['n_train_windows'] = int(N)
for key, fn in (('g_own', 'g_own.npy'), ('L_free', 'L_free_train.npy')):
    a = np.load(os.path.join(W, fn), mmap_mode='r')
    gp, gs, nn = 0.0, 0.0, 0
    for i in range(0, N, 100000):
        c = np.asarray(a[i:i + 100000], np.float64); gp += float(np.maximum(c, 0).sum()); gs += float(c.sum()); nn += c.size
        assert np.isfinite(c).all()
    meta[f'{key}_train'] = dict(mean=gs / nn, mean_plus=gp / nn, lambda_=nn / gp, lambda_half=0.5 * nn / gp, n_tokens=nn)
meta['lambda_own'] = meta['g_own_train']['lambda_']
meta['lambda_own_half'] = meta['g_own_train']['lambda_half']
json.dump(meta, open(os.path.join(W, 'g_own_meta.json'), 'w'), indent=1)
print(json.dumps(meta, indent=1))
