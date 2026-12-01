"""TEST-SET comparison, run at the user's explicit request (2026-11-18). Nothing is tuned on these numbers.

Usage (from anywhere):  python runs_full/scripts/eval_test.py [--n N]   (N < 256 only for a smoke test, output to scratch)
Clips: the 256 official BAIR test clips, official EvalDataset order (diagnostics/common.make_dataset('test')), start 0,
16 frames, real actions. Tokenized here exactly like pilot/build_cache.py (official act-cond tokenizer, TF32 off).
Models: official BAIR act-cond checkpoint; runs_full Aprime_own_lam0.5 at 100k and at 25k (its dev-CE minimum);
pilot baseline at 10k (reference).
Metrics (same as the dev evals): teacher-forced fp32 CE on the 240 dynamics tokens, top-20% = per clip the 48 tokens with
the largest OFFICIAL g = L_free - L_cond on this test clip (evaluation only), rest, all; action gain vs the official
act-free model; shuffled-action gap (fixed derangement, default_rng(0)). Generation: 1 rollout per clip, top-k 100, T 1.0,
seed 0 reset per model and mode, batches of 128; PSNR (clip MSE), frame-mean PSNR, per-frame PSNR, LPIPS (pip VGG);
FVD with the repo I3D path + formula (16 frames, uint8 videos). Paired bootstrap CIs: 10,000 clip resamples, seed 0
(FVD: same resampled indices for real and both models).
Writes runs_full/results/test_aug/{videos/,test_results.json} (copy of eval_test.py with the augmented arms; reuses test/cache).
"""
import argparse
import json
import os
import sys

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '4')
import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in ('diagnostics', 'pilot', os.path.join('pilot', 'planB')):
    sys.path.insert(0, os.path.join(ROOT, p))
from common import (REPO, ALL_DYN_POS, PROMPT_LEN, GEN_KWARGS, load_tokenizer, load_cond_model, load_free_model,  # noqa: E402
                    make_dataset, set_seed, device)
from train_pilot import build_model  # noqa: E402
from fvd_planB import fvd_from_feats, fvd_fast, mean_cov, feats, I3D, KW  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
TGT = torch.from_numpy(ALL_DYN_POS.ravel() - 1).to(device)
MODELS = {'official_act_cond': None,
          'Aprime_aug_100000': 'runs_full/Aprime_aug_lam0.5/ckpt_100000',
          'baseline_aug_100000': 'runs_full/baseline_aug/ckpt_100000',
          'Aprime_own_100000': 'runs_full/Aprime_own_lam0.5/ckpt_100000'}
PAIRS = [('Aprime_aug_100000', 'baseline_aug_100000'), ('Aprime_aug_100000', 'official_act_cond'),
         ('baseline_aug_100000', 'official_act_cond'), ('Aprime_aug_100000', 'Aprime_own_100000')]
GEN_BS = 128

ap = argparse.ArgumentParser()
ap.add_argument('--n', type=int, default=0)
a = ap.parse_args()
OUT = os.path.join(REPO, 'runs_full', 'results', 'test_aug') if not a.n else os.environ['TEST_SMOKE_DIR']
CA, VID = os.path.join(REPO, 'runs_full', 'results', 'test', 'cache') if not a.n else os.path.join(OUT, 'cache'), os.path.join(OUT, 'videos')  # reuse the test cache built 2026-11-18 10:22
os.makedirs(CA, exist_ok=True); os.makedirs(VID, exist_ok=True)

# ---- test cache
ds = make_dataset('test')
files = list(ds.filenames)[:a.n or None]
n = len(files)
if not os.path.exists(os.path.join(CA, 'tokens.npy')):
    tokenizer = load_tokenizer()
    toks, acts, frames = [], [], []
    with torch.no_grad():
        for i in range(0, n, 32):
            ds_ = [np.load(f) for f in files[i:i + 32]]
            img = np.stack([d['aux1_image'][:16] for d in ds_]); act = np.stack([d['action'][:16] for d in ds_]).astype(np.float32)
            v = torch.from_numpy(img).float().permute(0, 1, 4, 2, 3).to(device) / 255
            t, l = tokenizer.tokenize(v, 1)
            assert (l[:, :257] == -100).all()
            toks.append(t.cpu().numpy().astype(np.int64)); acts.append(act); frames.append(img)
    np.save(os.path.join(CA, 'tokens.npy'), np.concatenate(toks)); np.save(os.path.join(CA, 'actions.npy'), np.concatenate(acts))
    np.save(os.path.join(CA, 'frames_uint8.npy'), np.concatenate(frames))
    open(os.path.join(CA, 'files.txt'), 'w').write('\n'.join(files) + '\n')
    del tokenizer
tok = torch.from_numpy(np.load(os.path.join(CA, 'tokens.npy'))).to(device)
act = torch.from_numpy(np.load(os.path.join(CA, 'actions.npy'))).to(device)
frames = np.load(os.path.join(CA, 'frames_uint8.npy'))                                   # [n, 16, 64, 64, 3]
rng = np.random.default_rng(0)
while True:
    perm = rng.permutation(n)
    if not (perm == np.arange(n)).any():
        break


@torch.no_grad()
def dyn_ce(model, actions, bs=32):
    out = []
    for i in range(0, n, bs):
        o = model(input_ids=tok[i:i + bs], action=actions[i:i + bs]) if actions is not None else model(input_ids=tok[i:i + bs])
        out.append(F.cross_entropy(o.logits[:, TGT].float().transpose(1, 2), tok[i:i + bs, TGT + 1], reduction='none').cpu())
    return torch.cat(out).numpy()


# ---- official g on test (evaluation only)
free = load_free_model()
L_free = dyn_ce(free, None)
del free
cond = load_cond_model()
L_cond_official = dyn_ce(cond, act)
g = L_free - L_cond_official
top = np.zeros_like(g, dtype=bool)
np.put_along_axis(top, np.argsort(-g, axis=1)[:, :48], True, axis=1)

import lpips  # noqa: E402
lp = lpips.LPIPS(net='vgg', verbose=False).to(device).eval()
tokenizer = load_tokenizer()
real = torch.from_numpy(frames).float().permute(0, 1, 4, 2, 3).to(device) / 255
per, summ = {}, {}
for name, ck in MODELS.items():
    if name == 'official_act_cond':
        model = cond
    else:
        model = build_model(); model.load_state_dict(load_file(os.path.join(REPO, ck, 'model.safetensors')), strict=True); model.eval()
    ce_t, ce_s = dyn_ce(model, act), dyn_ce(model, act[perm])
    m = lambda x, mask: (x * mask).sum(1) / mask.sum(1)  # noqa: E731
    p = dict(ce_top20=m(ce_t, top), ce_rest=m(ce_t, ~top), ce_all=ce_t.mean(1), gain_top20=m(L_free - ce_t, top),
             gain_all=(L_free - ce_t).mean(1), shuf_gap_all=(ce_s - ce_t).mean(1), shuf_gap_top20=m(ce_s - ce_t, top))
    for mode, aa in (('true', act), ('shuf', act[perm])):
        set_seed(0)
        vids = []
        with torch.no_grad():
            for i in range(0, n, GEN_BS):
                gen = model.generate(tok[i:i + GEN_BS, :PROMPT_LEN], **GEN_KWARGS, pad_token_id=50256, action=aa[i:i + GEN_BS])
                vids.append(torch.cat([tokenizer.detokenize(gen[j:j + 32], 1).clamp(0, 1) for j in range(0, len(gen), 32)]))
            v = torch.cat(vids)
            mse_f = ((v[:, 1:] - real[:, 1:]) ** 2).mean((2, 3, 4)).double().cpu().numpy()
            lps = torch.stack([lp(v[:, t] * 2 - 1, real[:, t] * 2 - 1).flatten() for t in range(1, 16)], 1).mean(1).cpu().numpy()
        p[f'psnr_{mode}'] = 10 * np.log10(1 / mse_f.mean(1))
        p[f'psnr_framemean_{mode}'] = (10 * np.log10(1 / np.maximum(mse_f, 1e-8))).mean(1)
        p[f'lpips_{mode}'] = lps
        if mode == 'true':
            p['psnr_per_frame_true'] = 10 * np.log10(1 / np.maximum(mse_f, 1e-8))
        np.save(os.path.join(VID, f'{name}_{mode}_uint8.npy'), (v * 255).round().byte().cpu().numpy())
    per[name] = p
    summ[name] = {k: (v.mean(0).tolist() if k == 'psnr_per_frame_true' else float(v.mean())) for k, v in p.items()}
    print(name, json.dumps({k: round(v, 4) for k, v in summ[name].items() if isinstance(v, float)}), flush=True)
    if name != 'official_act_cond':
        del model
    torch.cuda.empty_cache()

# ---- FVD
i3d = torch.jit.load(os.path.join(REPO, I3D), map_location=device).eval()
FT = {'real': feats(i3d, frames.transpose(0, 1, 4, 2, 3))}
for name in MODELS:
    for mode in ('true', 'shuf'):
        FT[f'{name}_{mode}'] = feats(i3d, np.load(os.path.join(VID, f'{name}_{mode}_uint8.npy'), mmap_mode='r'))
np.savez(os.path.join(OUT, 'i3d_features.npz'), **FT)
for name in MODELS:
    summ[name]['fvd_true'] = fvd_from_feats(FT['real'], FT[f'{name}_true'])
    summ[name]['fvd_shuf'] = fvd_from_feats(FT['real'], FT[f'{name}_shuf'])


def ci(x):
    b = x[np.random.default_rng(0).integers(0, len(x), size=(10000, len(x)))].mean(1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    return dict(mean=float(x.mean()), ci95=[float(lo), float(hi)], excludes_0=bool(lo > 0 or hi < 0))


diffs = {}
for x, y in PAIRS:
    d = {k: ci(per[x][k] - per[y][k]) for k in per[x] if k != 'psnr_per_frame_true'}
    r = np.random.default_rng(0); bd = []
    for _ in range(10000 if not a.n else 50):
        idx = r.integers(0, n, n); mu, sig = mean_cov(FT['real'][idx])
        bd.append(fvd_fast(mu, sig, FT[f'{x}_true'][idx]) - fvd_fast(mu, sig, FT[f'{y}_true'][idx]))
    bd = np.array(bd); lo, hi = np.percentile(bd, [2.5, 97.5])
    d['fvd_true'] = dict(point=summ[x]['fvd_true'] - summ[y]['fvd_true'], ci95=[float(lo), float(hi)], excludes_0=bool(lo > 0 or hi < 0))
    diffs[f'{x}-{y}'] = d
res = dict(label='TEST SET (256 official BAIR test clips), augmented arms, run at the user explicit request 2026-11-18 (second test run); no tuning on these numbers',
           n_clips=n, rollouts=1, gen_seed=0, sampling=GEN_KWARGS, lpips_impl='pip lpips 0.1.4 vgg', boot=dict(n=10000, seed=0),
           top20='per clip, 48 tokens with the largest official g on this clip (evaluation only)',
           caveats=['official checkpoint: fresh augmentation on all BAIR train clips; *_aug: 6 fixed augmented copies of 95% of train; Aprime_own: un-augmented',
                    'FVD on 256 clips with 400-dim I3D features: covariance rank <= 255, absolute values noisy; compare paired differences'],
           official_L_cond_mean=float(L_cond_official.mean()), official_L_free_mean=float(L_free.mean()),
           means=summ, differences=diffs, models=MODELS)
json.dump(res, open(os.path.join(OUT, 'test_results.json'), 'w'), indent=1)
for k, d in diffs.items():
    print(k, ' '.join(f"{m}={d[m]['mean' if 'mean' in d[m] else 'point']:+.4f}[{d[m]['ci95'][0]:+.4f},{d[m]['ci95'][1]:+.4f}]"
                      for m in ('ce_all', 'ce_top20', 'psnr_true', 'lpips_true', 'fvd_true')), flush=True)
