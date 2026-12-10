"""Q4 evaluation: does the action-gain heat map depend on the decoding order?  (dev split only)

Models: runs_full/rev_cond (action-conditioned, reversed order) and runs_full/rev_free (action-free, reversed order),
both from train_rev.py; references: the official pair (diagnostics/results/action_gain_tokens.npz: official act-free
and act-cond, raster order) and our raster-order baseline_aug 100k (with the official act-free model).

1. Teacher-forced per-token CE on all 2,163 dev clips (fp32, TF32 off). A reversed model reads tokens[:, REV]; the loss
   of the token that sits at raster position q is the loss at sequence position REV[q] (target index REV[q] - 1).
   g_rev = L_free_rev - L_cond_rev per raster position [clip, frame 0..14, cell 0..15 of the 4x4 grid].
2. Heat maps: mean g by spatial cell (4x4) and by frame; mean g by DECODING index within a frame (raster: index = cell;
   reversed: index = 15 - cell). If g follows the decoding index, the order matters; if it stays on the same cells,
   it is a property of the content. Also: correlation of the 240-position mean maps, per-clip overlap of the top-20%
   (48) tokens with the official g, and the share of total g+ carried by the top 20%.
3. rev_cond on the 1,000-clip eval subset (eval_setup): CE top-20% / rest / all (top-20% = official g, as before) and
   the shuffled-action CE gap, paired against baseline_aug 100k.
4. rev_cond generation on the same 1,000 clips, true and shuffled actions (1 rollout, top-k 100, T 1.0, seed 0):
   generated sequences are put back in raster order (seq[:, REV]) before detokenising. PSNR, SSIM, LPIPS, delta_shuf
   (as eval_ssim_shuf.py) paired against baseline_aug 100k, and FVD (I3D, as eval_full.py).
Outputs: runs_full/results/rev/. Usage: python runs_full/scripts/eval_rev.py [--step 100000] [--smoke 16]
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in ('runs_full/scripts', 'pilot', 'pilot/planB', 'diagnostics'):
    sys.path.insert(0, os.path.join(ROOT, p))
from train_rev import REV, build_free  # noqa: E402
from train_pilot import build_model  # noqa: E402
from eval_pilot import eval_setup  # noqa: E402
from common import ALL_DYN_POS, PROMPT_LEN, GEN_KWARGS, load_tokenizer, set_seed  # noqa: E402
from eval_ssim_shuf import metrics, ci  # noqa: E402
from fvd_planB import fvd_from_feats, feats, I3D  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

FULL = os.path.join(ROOT, 'runs_full'); RES = os.path.join(FULL, 'results')
dev = torch.device('cuda')
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
REV_T = torch.from_numpy(REV).to(dev)
TGT_RASTER = torch.from_numpy(ALL_DYN_POS.ravel() - 1).to(dev)            # target index of raster position q (raster model)
TGT_REV = torch.from_numpy(REV[ALL_DYN_POS.ravel()] - 1).to(dev)          # target index of raster position q (reversed model)


def per_token_ce(model, tok, act, tgt_idx, reverse, bs=50):
    """[n, 240] CE in raster cell order. tok: raster-order [n, 511] int64 on GPU."""
    out = []
    for i in range(0, len(tok), bs):
        t = tok[i:i + bs][:, REV_T] if reverse else tok[i:i + bs]
        with torch.no_grad():
            kw = dict(action=act[i:i + bs]) if act is not None else {}
            lg = model(input_ids=t, **kw).logits[:, tgt_idx].float()
        out.append(F.cross_entropy(lg.transpose(1, 2), t[:, tgt_idx + 1], reduction='none').cpu())
    return torch.cat(out).numpy()


def load(kind, path):
    m = build_model() if kind == 'cond' else build_free()
    m.load_state_dict(load_file(os.path.join(path, 'model.safetensors')), strict=True)
    return m.eval()


def gmaps(g):
    """g [n, 15, 16] -> summary dict."""
    m = g.mean(0)
    return dict(mean=float(g.mean()), by_cell=m.mean(0).tolist(), by_frame=m.mean(1).tolist(), map_240=m.ravel().tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--step', type=int, default=100000)
    ap.add_argument('--smoke', type=int, default=0, help='N clips only, outputs to results/rev_smoke')
    a = ap.parse_args()
    out = os.path.join(RES, 'rev_smoke' if a.smoke else 'rev'); os.makedirs(out, exist_ok=True)
    tok_all = torch.from_numpy(np.load(os.path.join(ROOT, 'pilot', 'cache', 'dev_tokens.npy')).astype(np.int64)).to(dev)
    act_all = torch.from_numpy(np.load(os.path.join(ROOT, 'pilot', 'cache', 'dev_actions.npy'))).to(dev)
    diag = np.load(os.path.join(ROOT, 'diagnostics', 'results', 'action_gain_tokens.npz'))
    files, sub, perm, top = eval_setup()
    n_all = a.smoke or len(tok_all)
    if a.smoke:  # first N dev clips (top-20% rows are then only approximate: smoke tests the code path, not the numbers)
        sub, perm, top = np.arange(a.smoke), np.roll(np.arange(a.smoke), 1), top[:a.smoke]
    tok_all, act_all = tok_all[:n_all], act_all[:n_all]
    # Official pair recomputed on the SAME cached tokens as every other model here (the diagnostic npz was tokenised
    # with TF32 on: ~0.3% of dynamics tokens and some context tokens differ, which moves single-token CE by nats).
    # Check: official act-free CE must reproduce pilot/cache/dev_L_free.npy (compute_g.py, same cache, fp32, TF32 off).
    from common import load_cond_model, load_free_model
    L = {}
    off = load_cond_model(); L['official_cond'] = per_token_ce(off, tok_all, act_all, TGT_RASTER, False); del off
    offf = load_free_model(); L['official_free'] = per_token_ce(offf, tok_all, None, TGT_RASTER, False); del offf
    torch.cuda.empty_cache()
    ref_free = np.load(os.path.join(ROOT, 'pilot', 'cache', 'dev_L_free.npy'))[:n_all]
    g_diag = diag['g'][:n_all].reshape(n_all, 240)
    chk = dict(official_free_vs_dev_L_free_max_abs_diff=float(np.abs(L['official_free'] - ref_free).max()),
               official_g_cache_vs_diagnostic_corr_per_token=float(np.corrcoef((L['official_free'] - L['official_cond']).ravel(), g_diag.ravel())[0, 1]),
               official_g_cache_vs_diagnostic_mean=[float((L['official_free'] - L['official_cond']).mean()), float(g_diag.mean())])
    print('check', chk, flush=True)
    if chk['official_free_vs_dev_L_free_max_abs_diff'] > 1e-3:
        raise SystemExit(f'FATAL: per-token CE path does not reproduce dev_L_free.npy: {chk}')

    rc = load('cond', os.path.join(FULL, 'rev_cond', f'ckpt_{a.step}'))
    L['rev_cond'] = per_token_ce(rc, tok_all, act_all, TGT_REV, True)
    L['rev_cond_shuf'] = per_token_ce(rc, tok_all[torch.from_numpy(sub).to(dev)], act_all[torch.from_numpy(sub[perm]).to(dev)], TGT_REV, True)
    rf = load('free', os.path.join(FULL, 'rev_free', f'ckpt_{a.step}'))
    L['rev_free'] = per_token_ce(rf, tok_all, None, TGT_REV, True)
    del rf; torch.cuda.empty_cache()
    ba = load('cond', os.path.join(FULL, 'baseline_aug', 'ckpt_100000'))
    L['baseline_aug'] = per_token_ce(ba, tok_all, act_all, TGT_RASTER, False)
    del ba; torch.cuda.empty_cache()

    n = n_all
    G = {'official (raster)': (L['official_free'] - L['official_cond']).reshape(n, 15, 16),
         'baseline_aug + official free (raster)': (L['official_free'] - L['baseline_aug']).reshape(n, 15, 16),
         'reversed pair': (L['rev_free'] - L['rev_cond']).reshape(n, 15, 16)}
    res = dict(label=f'Q4 reversed decoding order, step {a.step}, dev split ({n} clips)', checks=chk, maps={k: gmaps(v) for k, v in G.items()})
    off_map = G['official (raster)'].mean(0).ravel()
    for k, g in G.items():
        m = g.mean(0)
        dec = m.mean(0) if 'reversed' not in k else m.mean(0)[::-1]                # by decoding index 0..15
        flat = g.reshape(n, 240); topk = np.argsort(-flat, 1)[:, :48]; offk = np.argsort(-G['official (raster)'].reshape(n, 240), 1)[:, :48]
        ov = np.array([len(np.intersect1d(x, y)) / 48 for x, y in zip(topk, offk)])
        gp = np.clip(flat, 0, None); share = np.take_along_axis(gp, topk, 1).sum(1) / np.maximum(gp.sum(1), 1e-9)
        res['maps'][k].update(by_decode_index=dec.tolist(), corr_with_official_240=float(np.corrcoef(m.ravel(), off_map)[0, 1]),
                              corr_with_official_by_cell=float(np.corrcoef(m.mean(0), G['official (raster)'].mean(0).mean(0))[0, 1]),
                              top20_overlap_with_official=ci(ov), top20_share_of_gplus=ci(share))
    # 3. CE on the eval subset, paired vs baseline_aug
    rcs, bas = L['rev_cond'][sub], L['baseline_aug'][sub]
    ce = {}
    for nm, x in (('rev_cond', rcs), ('baseline_aug', bas)):
        ce[nm] = dict(top20=ci(x[top].reshape(len(x), -1).mean(1)), rest=ci(x[~top].reshape(len(x), -1).mean(1)), all=ci(x.mean(1)))
    ce['rev_cond']['shuf_gap_all'] = ci((L['rev_cond_shuf'] - rcs).mean(1))
    ce['rev_cond - baseline_aug'] = dict(top20=ci(rcs[top].reshape(len(rcs), -1).mean(1) - bas[top].reshape(len(bas), -1).mean(1)),
                                         rest=ci(rcs[~top].reshape(len(rcs), -1).mean(1) - bas[~top].reshape(len(bas), -1).mean(1)),
                                         all=ci(rcs.mean(1) - bas.mean(1)))
    res['ce_eval_subset'] = ce
    print(json.dumps({k: v.get('all') for k, v in ce.items()}), flush=True)

    # 4. generation (reversed order -> raster before detokenising)
    tokz = load_tokenizer(); import lpips
    lp = lpips.LPIPS(net='vgg', verbose=False).to(dev).eval()
    tok = tok_all[torch.from_numpy(sub).to(dev)]; act = act_all[torch.from_numpy(sub).to(dev)]
    real = np.stack([np.load(files[k])['aux1_image'][:16] for k in sub]).transpose(0, 1, 4, 2, 3)
    per = {}; vids = {}
    for mode, aa in (('true', act), ('shuf', act[torch.from_numpy(perm).to(dev)])):
        set_seed(0); outs = []
        for i in range(0, len(tok), 100):
            with torch.no_grad():
                g = rc.generate(tok[i:i + 100, :PROMPT_LEN][:, REV_T[:PROMPT_LEN]], **GEN_KWARGS, pad_token_id=50256, action=aa[i:i + 100])
                assert g.shape[1] == 511
                g = g[:, REV_T]
                v = torch.cat([tokz.detokenize(g[j:j + 20], 1).clamp(0, 1) for j in range(0, len(g), 20)])
            outs.append((v * 255).round().byte().cpu())
        vids[mode] = torch.cat(outs).numpy()
        for k, x in metrics(vids[mode], real, lp).items():
            per[f'{k}_{mode}'] = x
        np.save(os.path.join(out, f'rev_cond_{a.step}_{mode}_uint8.npy'), vids[mode])
    per['dshuf_psnr'] = per['psnr_true'] - per['psnr_shuf']; per['dshuf_ssim'] = per['ssim_true'] - per['ssim_shuf']
    per['dshuf_lpips'] = per['lpips_shuf'] - per['lpips_true']
    gen = {k: ci(v) for k, v in per.items()}
    if not a.smoke:
        b = np.load(os.path.join(RES, 'ssim_shuf', 'per_clip.npz'))
        pre = 'dev|baseline_aug 100k::'
        gen['rev_cond - baseline_aug'] = {k: ci(per[k] - b[pre + k]) for k in ('psnr_true', 'ssim_true', 'lpips_true', 'dshuf_psnr', 'dshuf_ssim', 'dshuf_lpips')}
        i3d = torch.jit.load(os.path.join(ROOT, I3D), map_location=dev).eval()
        Fr = np.load(os.path.join(RES, 'i3d_features.npz'))['real']
        for mode in ('true', 'shuf'):
            gen[f'fvd_{mode}'] = float(fvd_from_feats(Fr, feats(i3d, vids[mode])))
        gen['dshuf_fvd'] = gen['fvd_shuf'] - gen['fvd_true']
    res['generation'] = gen
    np.savez(os.path.join(out, f'per_token_{a.step}.npz'), **{k: v for k, v in L.items()}, clip_idx=sub, **{f'gen_{k}': v for k, v in per.items()})
    json.dump(res, open(os.path.join(out, f'rev_results_{a.step}.json'), 'w'), indent=1)
    print(json.dumps({k: (v[0] if isinstance(v, list) else v) for k, v in gen.items() if not isinstance(v, dict)}), flush=True)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
