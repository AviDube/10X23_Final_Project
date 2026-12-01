"""PILOT ONLY - Plan B evaluation on the dev split (never the test set).

Usage (from anywhere):
    python pilot/planB/eval_planB.py --all                       # baseline_10000, B_distance_10000, B_uniform_10000, then compare
    python pilot/planB/eval_planB.py --name X --ckpt DIR [--n_eval N]   # one model (N < 1000 only for smoke tests)
    python pilot/planB/eval_planB.py --compare                   # bootstrap differences, verdict, plot, planB_results.json
Clips / shuffle: eval_pilot.eval_setup() (1,000 dev clips, default_rng(0); fixed derangement, default_rng(0)).
Per model (pilot/results/planB/eval/<name>.{npz,json}):
  1. generation, ALL 1,000 clips, 1 rollout, top-k 100, T 1.0, seed 0 reset before the true- and the shuffled-action
     pass (batches of 100): PSNR (from the clip MSE over frames 1..15, as in the earlier pilots), PSNR as the mean of
     per-frame PSNRs (repo style), per-frame PSNR [15], LPIPS (pip lpips 0.1.4 VGG, mean over frames 1..15).
     True-action videos are saved as uint8 (pilot/results/planB/videos/) so FVD can be computed later.
  2. near-miss accuracy (teacher forcing, true actions): argmax over the dynamics codes; exact, and exact-or-within the
     code's 10 nearest neighbours (neighbors.pt). Also the fraction of full-vocab argmaxes that are not dynamics codes.
  3. codebook error: squared L2 (and L2) between argmax code and true code embeddings, raw dynamics codebook.
  4. hard-target CE on top-20% / rest / all dynamics tokens (reference only; eval_pilot.dyn_ce, fp32).
"""
import argparse
import json
import os
import sys

import imageio
import numpy as np
import torch

PLANB = os.path.dirname(os.path.abspath(__file__))
PILOT_DIR = os.path.dirname(PLANB)
sys.path.insert(0, PILOT_DIR)
from eval_pilot import eval_setup, dyn_ce, TGT, CACHE  # noqa: E402  (also sets TF32 off)
from train_pilot import build_model, device  # noqa: E402
from common import REPO, PROMPT_LEN, GEN_KWARGS, load_tokenizer, set_seed, to_gif_frames  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

RES = os.path.join(PILOT_DIR, 'results')
OUT = os.path.join(RES, 'planB', 'eval')
VID = os.path.join(RES, 'planB', 'videos')
GIFS = os.path.join(RES, 'gifs', 'planB')
MODELS = {'baseline_10000': 'pilot/runs/baseline/ckpt_10000', 'B_distance_10000': 'pilot/runs/B_distance/ckpt_10000',
          'B_uniform_10000': 'pilot/runs/B_uniform/ckpt_10000'}
NB = torch.load(os.path.join(PLANB, 'neighbors.pt'))
GEN_BS = 100


@torch.no_grad()
def teacher_forced(model, tok, act, bs=50):
    """argmax predictions at the 240 dynamics positions: over dynamics codes, and over the full vocab."""
    am_dyn, am_full = [], []
    for i in range(0, len(tok), bs):
        lg = model(input_ids=tok[i:i + bs], action=act[i:i + bs]).logits[:, TGT].float()      # [b, 240, V]
        am_dyn.append(lg[..., 8192:16384].argmax(-1).cpu()); am_full.append(lg.argmax(-1).cpu())
    return torch.cat(am_dyn).numpy(), torch.cat(am_full).numpy()


def eval_model(name, ckpt, n_eval=None):
    os.makedirs(OUT, exist_ok=True); os.makedirs(VID, exist_ok=True); os.makedirs(GIFS, exist_ok=True)
    files, sub, perm, top = eval_setup()
    if n_eval:
        sub, top = sub[:n_eval], top[:n_eval]
        perm = np.roll(np.arange(n_eval), 1)
    n = len(sub)
    model = build_model()
    model.load_state_dict(load_file(os.path.join(REPO, ckpt, 'model.safetensors')), strict=True)
    model.eval()
    tok = torch.from_numpy(np.load(os.path.join(CACHE, 'dev_tokens.npy'))[sub].astype(np.int64)).to(device)
    act = torch.from_numpy(np.load(os.path.join(CACHE, 'dev_actions.npy'))[sub]).to(device)
    per = {}

    # 4. hard-target CE (reference)
    ce = dyn_ce(model, tok, act)
    m = lambda x, mask: (x * mask).sum(1) / mask.sum(1)  # noqa: E731
    per.update(ce_top20=m(ce, top), ce_rest=m(ce, ~top), ce_all=ce.mean(1))
    # 2-3. near-miss accuracy and codebook error
    am_dyn, am_full = teacher_forced(model, tok, act)
    true_c = tok[:, TGT + 1].cpu().numpy() - 8192                                             # [n, 240]
    nbr10 = NB['nbr'][:, :10].numpy()
    exact = am_dyn == true_c
    within10 = exact | (nbr10[true_c] == am_dyn[..., None]).any(-1)
    E = load_tokenizer().dynamics_quantize.embedding.weight.detach().double().cpu().numpy()
    d2 = ((E[am_dyn] - E[true_c]) ** 2).sum(-1)
    per.update(acc_exact=exact.mean(1), acc_within10=within10.mean(1), code_err_sqL2=d2.mean(1),
               code_err_L2=np.sqrt(d2).mean(1), frac_argmax_not_dyn=((am_full < 8192) | (am_full >= 16384)).mean(1))

    # 1. generation
    tokenizer = load_tokenizer()
    import lpips
    lp = lpips.LPIPS(net='vgg', verbose=False).to(device).eval()
    vids = {}
    for mode, a in (('true', act), ('shuf', act[perm])):
        set_seed(0)
        mse_f, lps_f, outs = [], [], []
        for i in range(0, n, GEN_BS):
            with torch.no_grad():
                gen = model.generate(tok[i:i + GEN_BS, :PROMPT_LEN], **GEN_KWARGS, pad_token_id=50256, action=a[i:i + GEN_BS])
                v = torch.cat([tokenizer.detokenize(gen[j:j + 20], 1).clamp(0, 1) for j in range(0, len(gen), 20)])
                real = torch.stack([torch.from_numpy(np.load(files[k])['aux1_image'][:16]).float().permute(0, 3, 1, 2) / 255
                                    for k in sub[i:i + GEN_BS]]).to(device)
                mse_f.append(((v[:, 1:] - real[:, 1:]) ** 2).mean((2, 3, 4)).cpu())                  # [b, 15]
                lps_f.append(torch.stack([lp(v[:, t] * 2 - 1, real[:, t] * 2 - 1).flatten() for t in range(1, 16)], 1).cpu())
            outs.append((v * 255).round().byte().cpu())
            if mode == 'true' and i == 0:
                vids['real'] = (real[:3] * 255).round().byte().cpu()
        mse_f, lps_f = torch.cat(mse_f).double().numpy(), torch.cat(lps_f).numpy()
        vids[mode] = torch.cat(outs)
        per[f'psnr_{mode}'] = 10 * np.log10(1 / mse_f.mean(1))
        per[f'psnr_framemean_{mode}'] = (10 * np.log10(1 / np.maximum(mse_f, 1e-8))).mean(1)
        per[f'lpips_{mode}'] = lps_f.mean(1)
        if mode == 'true':
            per['psnr_per_frame_true'] = 10 * np.log10(1 / np.maximum(mse_f, 1e-8))                # [n, 15]
    if not n_eval:
        np.save(os.path.join(VID, f'{name}_true_uint8.npy'), vids['true'].numpy())              # [1000, 16, 3, 64, 64]
        np.save(os.path.join(VID, f'{name}_shuf_uint8.npy'), vids['shuf'].numpy())
    for k in range(3):
        fr = [np.concatenate([a, b, c], 1) for a, b, c in zip(
            to_gif_frames(vids['real'][k].float() / 255), to_gif_frames(vids['true'][k].float() / 255),
            to_gif_frames(vids['shuf'][k].float() / 255))]
        imageio.mimsave(os.path.join(GIFS, f'{name}_clip{k}.gif'), fr, fps=4, loop=0)

    res = {k: (v.mean(0).tolist() if v.ndim == 2 and k == 'psnr_per_frame_true' else float(v.mean())) for k, v in per.items()}
    res.update(label='PILOT ONLY', name=name, ckpt=ckpt, n_eval=n, n_gen=n, gen_seed=0, gen_batch=GEN_BS,
               lpips_impl='pip lpips 0.1.4 vgg', eval_subset_seed=0, shuffle_perm_seed=0, smoke_test=bool(n_eval))
    np.savez(os.path.join(OUT, f'{name}{"_smoke" if n_eval else ""}.npz'), clip_idx=sub, **per)
    json.dump(res, open(os.path.join(OUT, f'{name}{"_smoke" if n_eval else ""}.json'), 'w'), indent=1)
    print(json.dumps(res), flush=True)


def ci(x):
    b = x[np.random.default_rng(0).integers(0, len(x), size=(10000, len(x)))].mean(1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    return dict(mean=float(x.mean()), ci95=[float(lo), float(hi)], excludes_0=bool(lo > 0 or hi < 0))


def compare():
    E = {n: dict(np.load(os.path.join(OUT, f'{n}.npz'))) for n in MODELS}
    mets = ['psnr_true', 'lpips_true', 'psnr_framemean_true', 'psnr_shuf', 'lpips_shuf', 'acc_exact', 'acc_within10',
            'code_err_sqL2', 'code_err_L2', 'ce_top20', 'ce_rest', 'ce_all', 'frac_argmax_not_dyn']
    out = dict(label='PILOT ONLY - Plan B feasibility check on the dev split; never report as final results',
               neighbors=json.load(open(os.path.join(PLANB, 'neighbors.json'))),
               eps0_check={r: json.load(open(os.path.join(REPO, 'pilot', 'runs', r, 'eps0_check.json'))) for r in ('B_distance', 'B_uniform')},
               means={n: json.load(open(os.path.join(OUT, f'{n}.json'))) for n in MODELS}, differences={},
               fvd='skipped: I3D weights (pretrained_models/i3d/i3d_torchscript.pt) not available locally; videos saved for later')
    pairs = (('B_distance_10000', 'baseline_10000'), ('B_distance_10000', 'B_uniform_10000'), ('B_uniform_10000', 'baseline_10000'))
    for a, b in pairs:
        assert (E[a]['clip_idx'] == E[b]['clip_idx']).all()
        d = {k: ci(E[a][k] - E[b][k]) for k in mets}
        d['psnr_per_frame_true'] = [ci(E[a]['psnr_per_frame_true'][:, t] - E[b]['psnr_per_frame_true'][:, t]) for t in range(15)]
        out['differences'][f'{a[:-6]}-{b[:-6]}'] = d
    D = out['differences']
    better = lambda d, k: d[k]['excludes_0'] and (d[k]['mean'] > 0 if k.startswith('psnr') else d[k]['mean'] < 0)  # noqa: E731
    worse = lambda d, k: d[k]['excludes_0'] and (d[k]['mean'] < 0 if k.startswith('psnr') else d[k]['mean'] > 0)  # noqa: E731
    db, du, ub = D['B_distance-baseline'], D['B_distance-B_uniform'], D['B_uniform-baseline']
    works = any(better(db, k) and better(du, k) and not worse(db, o) and not worse(du, o)
                for k, o in (('psnr_true', 'lpips_true'), ('lpips_true', 'psnr_true')))
    if works:
        v = 'B works'
    elif worse(db, 'psnr_true') or worse(db, 'lpips_true'):
        v = 'B hurts'
    elif (better(db, 'psnr_true') or better(db, 'lpips_true')) and (better(ub, 'psnr_true') or better(ub, 'lpips_true')):
        v = "Smoothing helps, geometry doesn't"
    elif not any(better(x, k) for x in (db, ub) for k in ('psnr_true', 'lpips_true')):
        v = 'B no effect'
    else:
        v = 'Inconclusive (outside the four section-6 outcomes)'
    out['verdict'] = v
    out['expected_direction_B_distance_vs_baseline'] = dict(
        acc_within10_up=bool(db['acc_within10']['mean'] > 0 and db['acc_within10']['excludes_0']),
        code_err_down=bool(db['code_err_sqL2']['mean'] < 0 and db['code_err_sqL2']['excludes_0']))
    json.dump(out, open(os.path.join(RES, 'planB_results.json'), 'w'), indent=1)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
    COL = {'baseline_10000': '#2a78d6', 'B_distance_10000': '#eb6834', 'B_uniform_10000': '#1baf7a'}
    fig, ax = plt.subplots(figsize=(6.5, 3.6), dpi=150, facecolor=SURF)
    ax.set_facecolor(SURF)
    for n in MODELS:
        ax.plot(range(1, 16), E[n]['psnr_per_frame_true'].mean(0), color=COL[n], lw=2, marker='o', ms=3.5, label=n.replace('_10000', ''))
    ax.set_title('Per-frame PSNR, true actions (1,000 dev clips)', loc='left', fontsize=10, color=INK)
    ax.set_xlabel('predicted frame', color=INK2, fontsize=8); ax.set_ylabel('PSNR (dB)', color=INK2, fontsize=8)
    ax.grid(axis='y', color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(colors=INK2, labelsize=7)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(GRID)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2)
    fig.text(0.01, 0.01, 'PILOT ONLY. 10k-step checkpoints, 1 rollout per clip, top-k 100, T 1.0, seed 0.', fontsize=6.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(os.path.join(RES, 'planB_per_frame_psnr.png'), facecolor=SURF); plt.close(fig)
    print('verdict:', v)
    for k, d in D.items():
        print(k, ' '.join(f"{m}={d[m]['mean']:+.4f}[{d[m]['ci95'][0]:+.4f},{d[m]['ci95'][1]:+.4f}]" for m in mets[:9]))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--all', action='store_true'); ap.add_argument('--compare', action='store_true')
    ap.add_argument('--name'); ap.add_argument('--ckpt'); ap.add_argument('--n_eval', type=int, default=None)
    a = ap.parse_args()
    if a.all:
        for n, c in MODELS.items():
            if not os.path.exists(os.path.join(OUT, f'{n}.json')):
                eval_model(n, c)
        compare()
    elif a.compare:
        compare()
    else:
        eval_model(a.name, a.ckpt, a.n_eval)
